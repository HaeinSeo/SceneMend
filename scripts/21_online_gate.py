from __future__ import annotations
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scenemend.constants import KEEP,REFINE,REPLACE
from scenemend.corruption.benchmark import (load_scene,make_sample,sample_seed,seven_scenes_specs,run_stream,evaluate_sample)
from scenemend.models.memory.update import SceneUpdater
from scenemend.utils.config import load_config

FEATURES=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,22]

def features(mem,ev,plan):
    # All quantities exist at inference; the final two columns describe the proposal.
    return torch.cat([ev.feat_mem[:,FEATURES],
        (plan.action_mem==REFINE).float()[:,None],(plan.action_mem==REPLACE).float()[:,None]],dim=1)

class Gate(torch.nn.Module):
    def __init__(self,n):
        super().__init__(); self.f=torch.nn.Sequential(torch.nn.Linear(n,48),torch.nn.ReLU(),torch.nn.Linear(48,24),torch.nn.ReLU(),torch.nn.Linear(24,1))
    def forward(self,x): return self.f(x).squeeze(-1)

class PlanHook:
    def __init__(self,mode,model=None,mean=None,std=None,threshold=.5):
        self.mode=mode; self.model=model; self.mean=mean; self.std=std; self.threshold=threshold; self.records=[]; self.total=0; self.rejected=0
    @torch.no_grad()
    def gate_plan(self,mem,ev,plan,frame):
        mask=((plan.action_mem==REFINE)|(plan.action_mem==REPLACE)) & mem.stable
        ix=torch.nonzero(mask,as_tuple=False)[:,0]
        if not len(ix): return {}
        X=features(mem,ev,plan)[ix]
        self.total+=int(ix.numel())
        if self.mode=='collect':
            # Pointwise proxy: REPLACE is useful when benchmark marks this point
            # erroneous; REFINE must improve correspondence by at least 5 mm.
            # This is not a full-scene counterfactual and cannot label all real changes.
            cam=frame['T_wc'][:3,3]
            xyz_new=cam+(mem.xyz-cam)*(plan.z_new/ev.z_m.clamp(min=.05))[:,None]
            before=(mem.xyz-mem.gt_xyz).norm(dim=1)
            after=(xyz_new-mem.gt_xyz).norm(dim=1)
            y=torch.where(plan.action_mem==REPLACE,mem.gt_error,mem.gt_error & ((before-after)>.005))
            self.records.append((X.cpu().numpy(),y[ix].float().cpu().numpy()))
        else:
            score=torch.sigmoid(self.model((X-self.mean)/self.std)).reshape(-1)
            reject=ix[score<self.threshold]; self.rejected+=int(reject.numel())
            plan.action_mem[reject]=KEEP
        return {}


def make_cases(cfg,names,nmap,nrev,device,seed,kindlist,split):
    specs=seven_scenes_specs(cfg.data_root,names,nmap,nrev)
    if len(specs)!=len(names): raise RuntimeError('Missing required dataset scenes')
    for spec in specs:
        scene=load_scene(cfg,spec,device,cache=False)
        for kind in kindlist:
            for severity in [1,2,3]:
                s=make_sample(cfg,scene,kind,severity,sample_seed(spec.name,kind,severity,seed,'online_gate_v1'))
                yield scene,s,kind,severity

def run(cfg,case,device,hook=None,method='scenemend'):
    scene,sample,kind,severity=case
    updater=SceneUpdater(cfg,method,photo=hook)
    final,info=run_stream(cfg,scene,sample,updater,device)
    return evaluate_sample(cfg,scene,sample,final),info

def summarize(rows):
    result={}
    for name in sorted({r['method'] for r in rows}):
        entry={}
        for k in ['RSR','URR','PE','fscore@0.05','chamfer','time_per_frame_ms']:
            vals=np.array([r[k] for r in rows if r['method']==name and k in r and r[k] is not None],float); vals=vals[np.isfinite(vals)]
            entry[k]=float(vals.mean()) if len(vals) else None; entry[k+'_n']=len(vals)
        result[name]=entry
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--seed',type=int,default=21); p.add_argument('--n-map',type=int,default=30); p.add_argument('--n-rev',type=int,default=15); p.add_argument('--epochs',type=int,default=15)
    a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False); torch.manual_seed(a.seed); np.random.seed(a.seed)
    cfg=load_config('debug'); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); start=time.time()
    splits={'train':['chess','fire','heads'],'val':['office'],'test':['pumpkin','redkitchen','stairs']}
    types=['drift','incorrect_depth','missing','stale','spurious','object_move','occlusion']
    print('collect training trajectories',flush=True); chunks=[]
    for case in make_cases(cfg,splits['train'],a.n_map,a.n_rev,dev,a.seed,types,'train'):
        hook=PlanHook('collect'); run(cfg,case,dev,hook); chunks.extend(hook.records)
        print('train',case[0].spec.name,case[2],case[3],hook.total,flush=True)
    if not chunks: raise RuntimeError('No proposed actions available for training')
    x=np.concatenate([z[0] for z in chunks]); y=np.concatenate([z[1] for z in chunks]); mean=x.mean(0); std=x.std(0).clip(min=.01)
    model=Gate(x.shape[1]).to(dev); opt=torch.optim.Adam(model.parameters(),lr=.001); rng=np.random.default_rng(a.seed)
    pos=np.flatnonzero(y>0); neg=np.flatnonzero(y==0)
    if not len(pos) or not len(neg): raise RuntimeError('Training labels have only one class')
    train_hist=[]
    for epoch in range(a.epochs):
        model.train(); ls=[]
        for _ in range(30):
            ix=np.concatenate([rng.choice(pos,1024),rng.choice(neg,1024)])
            xx=torch.tensor((x[ix]-mean)/std,device=dev,dtype=torch.float32); yy=torch.tensor(y[ix],device=dev,dtype=torch.float32)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(model(xx),yy); opt.zero_grad(); loss.backward(); opt.step(); ls.append(float(loss.detach()))
        train_hist.append(float(np.mean(ls))); print('epoch',epoch+1,'loss',train_hist[-1],flush=True)
    model.eval(); m=torch.tensor(mean,device=dev); s=torch.tensor(std,device=dev)
    # Select threshold using complete validation trajectories, not test labels.
    val_cases=list(make_cases(cfg,splits['val'],a.n_map,a.n_rev,dev,a.seed,types,'val')); valrows=[]
    for threshold in [0.,.35,.5,.65,.8]:
        for case in val_cases:
            hook=PlanHook('apply',model,m,s,threshold); metrics,info=run(cfg,case,dev,hook)
            valrows.append(dict(threshold=threshold,**metrics))
        vals=[r for r in valrows if r['threshold']==threshold]
        rs=np.array([r['RSR'] for r in vals],float); us=np.array([r['URR'] for r in vals],float)
        print('validation',threshold,'RSR',float(np.nanmean(rs)),'URR',float(np.nanmean(us)),flush=True)
    # Explicit metric objective, fixed before test: reward RSR, penalize URR twice.
    choices=[]
    for threshold in [0.,.35,.5,.65,.8]:
        vals=[r for r in valrows if r['threshold']==threshold]
        utility=float(np.nanmean([r['RSR'] for r in vals])-2*np.nanmean([r['URR'] for r in vals]))
        choices.append((utility,threshold))
    chosen=max(choices)[1]; print('chosen validation threshold',chosen,flush=True)
    torch.save(dict(state_dict=model.state_dict(),mean=mean,std=std,threshold=chosen,args=vars(a),splits=splits),out/'checkpoint.pt')
    rows=[]; peak=0
    for case in make_cases(cfg,splits['test'],a.n_map,a.n_rev,dev,a.seed,types,'test'):
        for name in ['no_update','existing_scenemend','learned_gate']:
            hook=PlanHook('apply',model,m,s,chosen) if name=='learned_gate' else None
            metrics,info=run(cfg,case,dev,hook,'no_update' if name=='no_update' else 'scenemend')
            peak=max(peak,info.get('peak_vram_mb',0))
            rows.append(dict(scene=case[0].spec.name,kind=case[2],severity=case[3],method=name,
                proposed=hook.total if hook else None,rejected=hook.rejected if hook else None,**metrics,**info))
        print('test',case[0].spec.name,case[2],case[3],flush=True)
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with (out/'per_scenario.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    summary=summarize(rows); report=dict(args=vars(a),splits=splits,chosen_threshold=chosen,validation_utility=choices,training_examples=len(y),positive_labels=int(y.sum()),peak_vram_mb=peak,elapsed_s=time.time()-start,summary=summary)
    (out/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,3,figsize=(11,4)); methods=['no_update','existing_scenemend','learned_gate']
    for ax,key,label in zip(axes,['RSR','URR','fscore@0.05'],['Repair success ↑','Unnecessary revision ↓','F@5cm ↑']):
        ax.bar(methods,[summary[m][key] for m in methods],color=['#888','#58a47a','#3c79bb']); ax.set_ylabel(label); ax.tick_params(axis='x',rotation=25)
    fig.suptitle('Same online SceneMend actions; learned gate may reject stable-point edits'); fig.tight_layout()
    for ext in ['png','svg']: fig.savefig(out/f'comparison.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for method,color in [('existing_scenemend','#58a47a'),('learned_gate','#3c79bb')]:
        for kind in types:
            arows=[r for r in rows if r['method']==method and r['kind']==kind and np.isfinite(r['RSR'])]
            if arows: ax.scatter(np.mean([r['URR'] for r in arows]),np.mean([r['RSR'] for r in arows]),label=f'{method}: {kind}',color=color,marker='o' if method=='existing_scenemend' else 'x')
    ax.set(xlabel='URR ↓',ylabel='RSR ↑',title='Per corruption (no-error cases omitted)'); ax.legend(fontsize=6,ncol=2); ax.grid(alpha=.2); fig.tight_layout()
    for ext in ['png','svg']: fig.savefig(out/f'tradeoff.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig); print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__': main()
