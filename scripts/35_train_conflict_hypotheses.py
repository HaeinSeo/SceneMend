"""Real-scene two-hypothesis evidence pilot. Offline, research-only."""
import argparse,csv,json,time,importlib.util,dataclasses
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scenemend.geometry.camera import project
from scenemend.models.diagnosis.conflict_hypotheses import ConflictHypotheses
from scenemend.corruption.benchmark import seven_scenes_specs,load_scene,make_sample,sample_seed,stream_frames,run_stream,evaluate_sample
from scenemend.models.memory.update import SceneUpdater
from scenemend.utils.config import load_config
spec=importlib.util.spec_from_file_location('bounded',Path(__file__).with_name('19_bounded_abstention.py')); bounded=importlib.util.module_from_spec(spec); spec.loader.exec_module(bounded)

@torch.no_grad()
def evidence(r,dev):
    pts=torch.tensor(np.stack([r['xyz'],r['candidate']],1),device=dev); n=pts.shape[0]; views=[]
    for t,frame in stream_frames(r['scene'],r['sample'],dev):
        T= torch.linalg.inv(frame['T_wc']); K=frame['K']; depth=frame['depth']; h,w=depth.shape
        u,v,z=project(pts.reshape(-1,3),T,K); ui=u.round().long(); vi=v.round().long()
        valid=(z>.05)&(ui>=0)&(ui<w)&(vi>=0)&(vi<h); d=depth[vi.clamp(0,h-1),ui.clamp(0,w-1)]; valid &= d>0
        diff=(d-z).clamp(-.3,.3).reshape(n,2); valid=valid.reshape(n,2)
        # Positive signed residual is free-space contradiction; negative residual may be occlusion.
        f=torch.stack([diff/.3,valid.float(),(diff < -.03).float()*valid,(diff.abs()<.03).float()*valid],-1)
        views.append(f)
    return torch.stack(views,dim=1).cpu().numpy()

class Score(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.conflict=ConflictHypotheses(context_dim=2)
    def forward(self,x):
        residual=x[...,0]*.3; validity=x[...,1]>0
        context=torch.stack([validity.float().mean(-1),x[...,2].mean(-1)],dim=-1)
        logits=self.conflict(residual,validity,context)['logits']
        return logits[:,1]-torch.logsumexp(logits[:,[0,2]],dim=-1)

def score(net,x,dev):
    with torch.no_grad(): return net(torch.tensor(x,device=dev)).cpu().numpy()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--seed',type=int,default=51); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); torch.manual_seed(a.seed); np.random.seed(a.seed); cfg=load_config('debug'); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); start=time.time()
    if dev.type=='cuda': torch.cuda.reset_peak_memory_stats()
    splits={'train':['chess','fire','heads'],'val':['office'],'test':['pumpkin','redkitchen','stairs']}; data={}
    for split,names in splits.items():
        data[split]=[]
        for sp in seven_scenes_specs(cfg.data_root,names,12,6):
            scene=load_scene(cfg,sp,dev,cache=False)
            for kind in ['drift','incorrect_depth','occlusion']:
                for severity in [2,3]:
                    sample=make_sample(cfg,scene,kind,severity,sample_seed(sp.name,kind,severity,a.seed,'two_hypothesis'))
                    candidate_scene=dataclasses.replace(scene,revisit=scene.revisit[:3],views=scene.views[:3]); r=bounded.gather(cfg,candidate_scene,sample,dev,.12); r['scene']=dataclasses.replace(scene,revisit=scene.revisit[3:],views=scene.views[3:]); r['ev']=evidence(r,dev); r['scene']=scene; r.update(scene_name=sp.name,kind=kind,severity=severity); data[split].append(r)
                    print(split,sp.name,kind,severity,flush=True)
    def cat(ds,k): return np.concatenate([r[k] for r in data[ds]])
    x=cat('train','ev'); gain=cat('train','gain'); eligible=cat('train','eligible'); ix=np.flatnonzero(eligible & (np.abs(gain)>.005)); y=gain[ix]>.005
    pos=ix[y]; neg=ix[~y]
    if not len(pos) or not len(neg): raise RuntimeError('missing target classes')
    model=Score().to(dev); opt=torch.optim.Adam(model.parameters(),lr=.002); rng=np.random.default_rng(a.seed)
    for epoch in range(20):
        for _ in range(25):
            ids=np.concatenate([rng.choice(pos,256),rng.choice(neg,256)]); xx=torch.tensor(x[ids],device=dev); yy=torch.tensor((gain[ids]>.005).astype('float32'),device=dev)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(model(xx),yy); opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); vx=cat('val','ev'); vg=cat('val','gain'); ve=cat('val','eligible'); verr=cat('val','error'); vxyz=cat('val','xyz'); vc=cat('val','candidate')
    vs=score(model,vx,dev); vres=cat('val','x')[:,0]; disp=np.linalg.norm(vc-vxyz,axis=1)
    thresholds={k:bounded.select_threshold(s,vg,ve,verr,disp) for k,s in [('learned',vs),('residual',vres)]}
    torch.save(dict(model=model.state_dict(),thresholds=thresholds,args=vars(a),splits=splits),out/'checkpoint.pt')
    rows=[]; peak=torch.cuda.max_memory_allocated() if dev.type=='cuda' else 0
    for r in data['test']:
        s=score(model,r['ev'],dev); selections={'no_update':np.zeros(len(s),bool),'learned':r['eligible']&(s>=thresholds['learned']),'residual':r['eligible']&(r['x'][:,0]>=thresholds['residual'])}
        for method,sel in selections.items():
            mem=r['sample'].memory.clone(); mem.xyz=torch.tensor(np.where(sel[:,None],r['candidate'],r['xyz']),device=dev); metrics=evaluate_sample(cfg,r['scene'],r['sample'],mem)
            rows.append(dict(scene=r['scene_name'],kind=r['kind'],severity=r['severity'],method=method,coverage=float(sel.mean()),**metrics))
        final,info=run_stream(cfg,r['scene'],r['sample'],SceneUpdater(cfg,'scenemend'),dev); peak=max(peak,torch.cuda.max_memory_allocated() if dev.type=='cuda' else 0)
        rows.append(dict(scene=r['scene_name'],kind=r['kind'],severity=r['severity'],method='scenemend',coverage=None,**evaluate_sample(cfg,r['scene'],r['sample'],final)))
        print('eval',r['scene_name'],r['kind'],r['severity'],flush=True)
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with (out/'scenarios.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    summary={}
    for method in ['no_update','residual','learned','scenemend']:
        summary[method]={}
        for k in ['RSR','URR','fscore@0.05','chamfer','coverage']:
            vals=np.asarray([r[k] for r in rows if r['method']==method and r.get(k) is not None],float); vals=vals[np.isfinite(vals)]; summary[method][k]=float(vals.mean()) if len(vals) else None
    result=dict(args=vars(a),splits=splits,thresholds=thresholds,summary=summary,peak_vram_mb=peak/2**20,elapsed_s=time.time()-start,
                limitations='ConflictHypotheses module trained on synthetic pointwise benefit. Offline fixed proposal; first three frames propose, later three score; no insertion/deletion or uncertainty calibration.')
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,3,figsize=(10,4)); methods=list(summary)
    for ax,k in zip(axes,['RSR','URR','fscore@0.05']): ax.bar(methods,[summary[m][k] for m in methods]); ax.set_ylabel(k); ax.tick_params(axis='x',rotation=20)
    fig.suptitle('Two-hypothesis pilot; SceneMend supports additional actions'); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=200); fig.savefig(out/'comparison.svg'); plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
