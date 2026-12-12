from __future__ import annotations
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scenemend.corruption.benchmark import (seven_scenes_specs, load_scene, make_sample, sample_seed,
    stream_frames, run_stream, evaluate_sample)
from scenemend.models.diagnosis.evidence import compute_evidence
from scenemend.models.memory.point_memory import prepare_observation
from scenemend.models.memory.update import SceneUpdater
from scenemend.utils.config import load_config

@torch.no_grad()
def gather(cfg, scene, sample, device, max_step, min_views=2):
    if min_views < 1:
        raise ValueError('min_views must be positive')
    mem=sample.memory; features=[]; proposals=[]; masks=[]; seen=[]; occ=[]
    for t, frame in stream_frames(scene, sample, device):
        obs=prepare_observation(frame,cfg.diagnosis,float(t+1)); ev=compute_evidence(mem,obs,cfg,float(t+1))
        valid=ev.in_view & obs['valid'].reshape(-1)[ev.pix] & (ev.z_m>0.05)
        usable=valid & ~ev.occluded
        cam=obs['T_wc'][:3,3]
        displacement=(mem.xyz-cam)*(ev.z_target/ev.z_m.clamp(min=.05)-1)[:,None]
        # Limit *each* ray proposal; occluded observations do not propose updates.
        norm=displacement.norm(dim=1,keepdim=True).clamp(min=1e-8)
        displacement=displacement * (max_step/norm).clamp(max=1)
        proposals.append(torch.where(usable[:,None],displacement,torch.full_like(displacement,float('nan'))))
        features.append(ev.feat_mem[:,[0,2,3,4,6,7,9,10,11,12,22]])
        masks.append(usable); seen.append(valid); occ.append(valid & ev.occluded)
    mask=torch.stack(masks); f=torch.stack(features); n=mask.sum(0); den=n.clamp(min=1).float()
    mean=(f*mask[...,None]).sum(0)/den[:,None]
    var=(((f-mean[None])**2)*mask[...,None]).sum(0)/den[:,None]
    d=torch.nanmedian(torch.stack(proposals),dim=0).values.nan_to_num()
    d=d*(max_step/d.norm(dim=1,keepdim=True).clamp(min=1e-8)).clamp(max=1)
    # Legacy default: two non-occluded views. Held-out scoring experiments may
    # propose from one view; they must verify using separate observations.
    eligible=n>=min_views
    d=torch.where(eligible[:,None],d,torch.zeros_like(d)); proposed=mem.xyz+d
    x=torch.cat([mean,var.sqrt(),(n.float()/len(masks))[:,None],
       (torch.stack(occ).float().mean(0))[:,None],d.norm(dim=1)[:,None]],dim=1)
    before=(mem.xyz-mem.gt_xyz).norm(dim=1); after=(proposed-mem.gt_xyz).norm(dim=1)
    return dict(x=x.cpu().numpy(), gain=(before-after).cpu().numpy(), eligible=eligible.cpu().numpy(),
        error=mem.gt_error.cpu().numpy(), xyz=mem.xyz.cpu().numpy(), candidate=proposed.cpu().numpy(),
        gt=mem.gt_xyz.cpu().numpy(), occ=torch.stack(occ).sum(0).cpu().numpy(),
        sample=sample, scene=scene)

class Net(torch.nn.Module):
    def __init__(self,n):
        super().__init__(); self.f=torch.nn.Sequential(torch.nn.Linear(n,64),torch.nn.ReLU(),torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Linear(32,1))
    def forward(self,x): return self.f(x).squeeze(-1)

def concat(records,key): return np.concatenate([r[key] for r in records])
def select_threshold(score, gain, eligible, error, displacement, max_urr=.01):
    """Select validation objective across finite cutoffs plus explicit abstain-all."""
    vals=score[eligible]; thresholds=np.unique(np.quantile(vals,np.linspace(0,1,101))) if len(vals) else []
    best=(0.,float('inf'))
    for threshold in thresholds:
        select=eligible & (score>=threshold)
        urr=np.mean(select[~error] & (displacement[~error]>.02)) if (~error).any() else 0.
        objective=float(np.sum(gain[select])/len(gain))
        if urr<=max_urr and objective>best[0]: best=(objective,float(threshold))
    return best[1]

def score_model(model,x,mean,std,device):
    with torch.no_grad(): return model(torch.as_tensor((x-mean)/std,dtype=torch.float32,device=device)).cpu().numpy()

def savefig(out,name):
    plt.savefig(out/(name+'.png'),dpi=200,bbox_inches='tight'); plt.savefig(out/(name+'.svg'),bbox_inches='tight'); plt.close()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--seed',type=int,default=17)
    ap.add_argument('--n-map',type=int,default=12); ap.add_argument('--n-rev',type=int,default=6)
    ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--max-step',type=float,default=.12)
    args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(args.seed); np.random.seed(args.seed); cfg=load_config('debug'); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type=='cuda': torch.cuda.reset_peak_memory_stats()
    start=time.time(); splits={'train':['chess','fire','heads'],'val':['office'],'test':['pumpkin','redkitchen','stairs']}
    data={}; kinds=['drift','incorrect_depth','occlusion']
    for split,names in splits.items():
        data[split]=[]; specs=seven_scenes_specs(cfg.data_root,names,args.n_map,args.n_rev)
        if len(specs)!=len(names): raise RuntimeError('Required 7-Scenes missing')
        for spec in specs:
            scene=load_scene(cfg,spec,dev,cache=False)
            for kind in kinds:
                for severity in [1,2,3]:
                    sample=make_sample(cfg,scene,kind,severity,sample_seed(spec.name,kind,severity,args.seed,'bounded_v1'))
                    record=gather(cfg,scene,sample,dev,args.max_step); record.update(scene_name=spec.name,kind=kind,severity=severity)
                    data[split].append(record)
                    print(f'{split} {spec.name} {kind} s{severity}: eligible {record["eligible"].sum()} / {len(record["eligible"])}',flush=True)
    train=data['train']; x=concat(train,'x'); y=concat(train,'gain'); elig=concat(train,'eligible')
    mean=x[elig].mean(0); std=x[elig].std(0).clip(min=.01)
    good=np.flatnonzero(elig & (y>.005)); other=np.flatnonzero(elig & (y<=.005))
    if not len(good) or not len(other): raise RuntimeError('No positive or negative training examples')
    rng=np.random.default_rng(args.seed); model=Net(x.shape[1]).to(dev); opt=torch.optim.Adam(model.parameters(),lr=.001)
    vx=concat(data['val'],'x'); vy=concat(data['val'],'gain'); ve=concat(data['val'],'eligible')
    tx=torch.as_tensor((vx[ve]-mean)/std,dtype=torch.float32,device=dev); ty=torch.as_tensor(vy[ve],dtype=torch.float32,device=dev)
    history=[]; best=float('inf'); state=None
    for epoch in range(args.epochs):
        model.train(); losses=[]
        for _ in range(35):
            idx=np.concatenate([rng.choice(good,1024),rng.choice(other,3072)])
            bx=torch.as_tensor((x[idx]-mean)/std,dtype=torch.float32,device=dev); by=torch.as_tensor(y[idx],dtype=torch.float32,device=dev)
            loss=torch.nn.functional.smooth_l1_loss(model(bx),by,beta=.01); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad(): val=float(torch.nn.functional.smooth_l1_loss(model(tx),ty,beta=.01))
        history.append((epoch+1,float(np.mean(losses)),val))
        if val<best: best=val; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(f'epoch {epoch+1} train {np.mean(losses):.5f} val {val:.5f}',flush=True)
    model.load_state_dict(state); model.eval()
    valrec=data['val']; val_err=concat(valrec,'error'); val_disp=np.linalg.norm(concat(valrec,'candidate')-concat(valrec,'xyz'),axis=1)
    vlearn=score_model(model,vx,mean,std,dev); vres=vx[:,0]; vconf=vx[:,8]
    thresholds={}
    for name,score in [('learned',vlearn),('residual',vres),('confidence',vconf)]:
        thresholds[name]=select_threshold(score,vy,ve,val_err,val_disp)
    torch.save({'state_dict':state,'mean':mean,'std':std,'thresholds':thresholds,'args':vars(args),'splits':splits},out/'checkpoint.pt')
    rows=[]; qualitative=None; ranking=[]
    peak_bytes=torch.cuda.max_memory_allocated() if dev.type=='cuda' else 0
    for r in data['test']:
        x=r['x']; scores={'learned':score_model(model,x,mean,std,dev),'residual':x[:,0],'confidence':x[:,8]}
        ranking.append((scores['learned'],scores['residual'],r['gain'],r['eligible']))
        predictions={'no_update':np.zeros(len(x),bool)}
        predictions.update({name:r['eligible'] & (score>=thresholds[name]) for name,score in scores.items()})
        for method,choose in predictions.items():
            final=r['sample'].memory.clone(); final.xyz=torch.as_tensor(np.where(choose[:,None],r['candidate'],r['xyz']),device=dev)
            metrics=evaluate_sample(cfg,r['scene'],r['sample'],final)
            row=dict(scene=r['scene_name'],kind=r['kind'],severity=r['severity'],method=method,coverage=float(choose.mean()),
                     eligible=float(r['eligible'].mean()),gain_mm=float(r['gain'][choose].mean()*1000) if choose.any() else None,
                     total_gain_mm=float(r['gain'][choose].sum()/len(choose)*1000), **metrics)
            rows.append(row)
        # Existing streaming baselines see identical mapping and observation frames;
        # their action spaces include insert/delete unlike point-only candidate.
        for method in ['threshold','scenemend']:
            final,info=run_stream(cfg,r['scene'],r['sample'],SceneUpdater(cfg,method),dev)
            if dev.type=='cuda': peak_bytes=max(peak_bytes,torch.cuda.max_memory_allocated())
            metrics=evaluate_sample(cfg,r['scene'],r['sample'],final)
            rows.append(dict(scene=r['scene_name'],kind=r['kind'],severity=r['severity'],method='existing_'+method,
                             coverage=None,eligible=None,gain_mm=None,total_gain_mm=None,**metrics))
        if qualitative is None and r['kind']=='incorrect_depth' and r['severity']==3:
            qualitative=(r,predictions)
        print('evaluated',r['scene_name'],r['kind'],r['severity'],flush=True)
    fields=sorted(set().union(*(row.keys() for row in rows)))
    with (out/'per_scenario.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    def avg(method,key):
        z=np.array([float(row[key]) for row in rows if row['method']==method and row.get(key) is not None],float); z=z[np.isfinite(z)]
        return float(z.mean()) if len(z) else None
    methods=['no_update','residual','confidence','learned','existing_threshold','existing_scenemend']
    summary={m:{k:avg(m,k) for k in ['coverage','total_gain_mm','chamfer','fscore@0.05','RSR','URR','PE']} for m in methods}
    # Scene-weighted scenario summaries; RSR excludes undefined no-error scenarios.
    xx=np.arange(len(methods)); fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,key,label in zip(axes,['RSR','URR','chamfer'],['RSR ↑','URR ↓','Chamfer (m) ↓']):
        vals=[summary[m][key] if summary[m][key] is not None else np.nan for m in methods]
        ax.bar(xx,vals,color=['#999','#e99547','#b7a449','#3974b9','#b36d92','#61a57d']); ax.set_xticks(xx,methods,rotation=50,ha='right'); ax.set_ylabel(label)
    fig.suptitle('Scenario-averaged full-scene metrics; action spaces differ'); fig.tight_layout(); savefig(out,'full_scene_metrics')
    fig,ax=plt.subplots(figsize=(7,4)); ax.plot(*np.array(history)[:,[0,1]].T,label='train oversampled'); ax.plot(*np.array(history)[:,[0,2]].T,label='validation'); ax.set(xlabel='Epoch',ylabel='Smooth L1 (m)'); ax.legend(); fig.tight_layout(); savefig(out,'training')
    # Risk-coverage is exploratory: ranks pooled eligible points, not a fixed deployment threshold.
    rg=np.concatenate([z[2][z[3]] for z in ranking]); fractions=np.linspace(.01,1.,100)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for j,name in enumerate(['learned','residual']):
        ss=np.concatenate([z[j][z[3]] for z in ranking]); order=np.argsort(-ss,kind='stable')
        idx=np.maximum(1,np.ceil(fractions*len(rg)).astype(int))-1
        axes[0].plot(fractions,np.cumsum(rg[order])[idx]/(idx+1)*1000,label=name)
        axes[1].plot(fractions,np.cumsum(rg[order]<-.005)[idx]/(idx+1),label=name)
    axes[0].axhline(0,color='grey',lw=.7); axes[0].set(xlabel='Fraction of eligible points revised',ylabel='Mean gain (mm)')
    axes[1].set(xlabel='Fraction of eligible points revised',ylabel='Fraction with >5mm loss'); axes[0].legend(); axes[1].legend(); fig.tight_layout(); savefig(out,'risk_coverage')
    # Per-scene means preserve the sign and prevent bad baselines from hiding detail.
    fig,ax=plt.subplots(figsize=(8,4)); categories=kinds; xp=np.arange(len(categories))
    for j,m in enumerate(['no_update','residual','confidence','learned']):
        vals=[]
        for k in categories:
            q=[z['total_gain_mm'] for z in rows if z['method']==m and z['kind']==k and z['total_gain_mm'] is not None]; vals.append(np.mean(q))
        ax.bar(xp+(j-1.5)*.19,vals,.19,label=m)
    ax.axhline(0,color='k',lw=.7); ax.set_xticks(xp,categories); ax.set_ylabel('Mean gain over all points (mm)'); ax.legend(); fig.tight_layout(); savefig(out,'gain_by_corruption')
    if qualitative:
        r,choices=qualitative; xyz=r['xyz']; gt=r['gt']; error=r['error']; choose=choices['learned']; changed=np.where(choose[:,None],r['candidate'],xyz)
        idx=np.flatnonzero(error); center=xyz[idx].mean(0) if len(idx) else np.mean(xyz,axis=0)
        dist=np.linalg.norm(xyz-center,axis=1); pick=np.flatnonzero(dist < np.quantile(dist,.18)); pick=pick[::max(1,len(pick)//6000)]
        vals=[np.linalg.norm(p-gt,axis=1)*1000 for p in [xyz,changed,gt]]; vmax=max(20,min(150,float(np.percentile(vals[0][pick],99))))
        fig,axes=plt.subplots(1,3,figsize=(12,4))
        for ax,title,pts,v in zip(axes,['Before','Learned gate','Original fused points'],[xyz,changed,gt],vals):
            im=ax.scatter(pts[pick,0],pts[pick,2],c=v[pick],vmin=0,vmax=vmax,cmap='magma',s=3); ax.set_aspect('equal'); ax.set_title(title); ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
        fig.colorbar(im,ax=axes,label='Distance to corresponding original point (mm)',shrink=.75); fig.suptitle(f"{r['scene_name']}: incorrect depth s3; same local crop"); savefig(out,'qualitative_local')
    result={'args':vars(args),'splits':splits,'device':str(dev),'elapsed_s':time.time()-start,
            'peak_vram_mb':max(peak_bytes,torch.cuda.max_memory_allocated())/2**20 if dev.type=='cuda' else 0,'thresholds':thresholds,'summary':summary,
            'note':'Validation-tuned point correspondence experiment; no guarantee under distribution shift. Existing methods have different action spaces.'}
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()

