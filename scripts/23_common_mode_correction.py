from __future__ import annotations
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scenemend.corruption.benchmark import (seven_scenes_specs,load_scene,make_sample,sample_seed,stream_frames,evaluate_sample)
from scenemend.models.diagnosis.evidence import compute_evidence
from scenemend.models.memory.point_memory import prepare_observation
from scenemend.models.memory.update import SceneUpdater,finalize_memory
from scenemend.utils.config import load_config
from scenemend.constants import REPLACE

@torch.no_grad()
def frame_evidence(mem,frame,cfg,t):
    obs=prepare_observation(frame,cfg.diagnosis,float(t)); ev=compute_evidence(mem,obs,cfg,float(t))
    d=obs['depth'].reshape(-1)[ev.pix]; valid=ev.in_view & obs['valid'].reshape(-1)[ev.pix] & mem.stable
    r=(d-ev.z_m)[valid]
    if r.numel()<100: return float('nan'),0,0.,0.
    # signed common shift: mean scene residual would be dominated by outliers.
    shift=r.median(); spread=(r-shift).abs().median()
    local=(r.abs()>.05).float().mean(); occluded=(r<-.05).float().mean()
    return float(shift),int(r.numel()),float(local),float(occluded)

def corrupt_frame(frame,t,mode):
    out=dict(frame); active=(t%4 in (1,2)) and mode!='clean'
    if active and mode=='depth_bias':
        depth=frame['depth']; out['depth']=torch.where(depth>0,depth+.12,depth)
    elif active and mode=='pose_bias':
        pose=frame['T_wc'].clone(); pose[:3,3]+=pose[:3,2]*.12; out['T_wc']=pose
    return out,active

@torch.no_grad()
def run(cfg,scene,sample,device,mode,threshold=None,strategy="skip"):
    mem=sample.memory.clone(); updater=SceneUpdater(cfg,'scenemend'); rows=[]; t0=time.perf_counter()
    for t,frame in stream_frames(scene,sample,device):
        frame,active=corrupt_frame(frame,t,mode); shift,n,conflict,occ=frame_evidence(mem,frame,cfg,t+1)
        reject=threshold is not None and (not np.isfinite(shift) or abs(shift)>threshold)
        rows.append(dict(frame=t,active=active,rejected=bool(reject),shift=shift,n=n,conflict=conflict,occluded=occ))
        if reject and strategy == 'correct' and np.isfinite(shift):
            frame = dict(frame); depth = frame['depth']; frame['depth'] = torch.where(depth > 0, (depth - shift).clamp(min=.001), depth)
            updater.step(mem,frame,float(t+1))
        elif not reject:
            updater.step(mem,frame,float(t+1))
        if sample.occluder is not None and t>=sample.occluder['t_start'] and len(mem):
            shell=((mem.xyz-sample.occluder['center']).norm(dim=-1)-sample.occluder['radius']).abs()<2.5*cfg.memory.voxel_size
            mem.gt_error |= shell; mem.gt_action[shell]=REPLACE
    final=finalize_memory(mem); metrics=evaluate_sample(cfg,scene,sample,final)
    metrics['elapsed_s']=time.perf_counter()-t0
    return metrics,rows

def finite_mean(values):
    z=np.asarray(values,dtype=float); z=z[np.isfinite(z)]; return float(z.mean()) if len(z) else None

def cases(cfg, names, device, seed, nmap, nrev):
    specs=seven_scenes_specs(cfg.data_root,names,nmap,nrev)
    if len(specs)!=len(names): raise RuntimeError('7-Scenes unavailable')
    for spec in specs:
        scene=load_scene(cfg,spec,device,cache=False)
        for ctype in ['drift','incorrect_depth','occlusion']:
            for severity in [2,3]:
                sample=make_sample(cfg,scene,ctype,severity,sample_seed(spec.name,ctype,severity,seed,'common_mode_v1'))
                yield scene,sample,ctype,severity

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--seed',type=int,default=37)
    p.add_argument('--n-map',type=int,default=20); p.add_argument('--n-rev',type=int,default=12); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); torch.manual_seed(a.seed); np.random.seed(a.seed)
    cfg=load_config('debug'); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); t0=time.time()
    if dev.type=='cuda': torch.cuda.reset_peak_memory_stats()
    modes=['clean','depth_bias','pose_bias']; val=list(cases(cfg,['office'],dev,a.seed,a.n_map,a.n_rev)); validation=[]
    # Train-free threshold selection on independent validation scenes and frames.
    # Event labels are available ONLY for threshold selection and assessment.
    for scene,sample,ctype,severity in val:
        for mode in modes:
            _,timeline=run(cfg,scene,sample,dev,mode,None)
            for z in timeline: validation.append(dict(mode=mode,**z))
        print('val',ctype,severity,flush=True)
    candidates=[.03,.05,.07,.09,.11,.15,.20]
    options=[]
    for th in candidates:
        tp=sum(z['active'] and np.isfinite(z['shift']) and abs(z['shift'])>th for z in validation)
        fn=sum(z['active'] and not (np.isfinite(z['shift']) and abs(z['shift'])>th) for z in validation)
        fp=sum(not z['active'] and (not np.isfinite(z['shift']) or abs(z['shift'])>th) for z in validation)
        f1=2*tp/max(2*tp+fp+fn,1); options.append((f1,-fp,th))
    threshold=max(options)[2]; print('chosen threshold',threshold,'validation F1',max(options)[0],flush=True)
    rows=[]; frames=[]
    for scene,sample,ctype,severity in cases(cfg,['pumpkin','redkitchen','stairs'],dev,a.seed,a.n_map,a.n_rev):
        for mode in modes:
            for method in ['scenemend','common_mode_guard','common_mode_correction']:
                metrics,timeline=run(cfg,scene,sample,dev,mode,None if method=='scenemend' else threshold, 'correct' if method=='common_mode_correction' else 'skip')
                rows.append(dict(scene=scene.spec.name,kind=ctype,severity=severity,observation=mode,method=method,**metrics))
                for z in timeline: frames.append(dict(scene=scene.spec.name,kind=ctype,severity=severity,observation=mode,method=method,**z))
        print('test',scene.spec.name,ctype,severity,flush=True)
    for name,records in [('per_scenario.csv',rows),('per_frame.csv',frames)]:
        fields=sorted(set().union(*(r.keys() for r in records)))
        with (out/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(records)
    summary={}
    for mode in modes:
        summary[mode]={}
        for method in ['scenemend','common_mode_guard','common_mode_correction']:
            rr=[r for r in rows if r['method']==method and r['observation']==mode]
            summary[mode][method]={k:finite_mean([r[k] for r in rr]) for k in ['RSR','URR','PE','fscore@0.05','chamfer','elapsed_s']}
    guard=[z for z in frames if z['method']=='common_mode_guard']
    tp=sum(z['active'] and z['rejected'] for z in guard); fp=sum(not z['active'] and z['rejected'] for z in guard)
    fn=sum(z['active'] and not z['rejected'] for z in guard); tn=sum(not z['active'] and not z['rejected'] for z in guard)
    result=dict(args=vars(a),threshold=threshold,validation_options=options,summary=summary,frame_confusion=dict(tp=tp,fp=fp,fn=fn,tn=tn),
        elapsed_s=time.time()-t0,peak_vram_mb=(torch.cuda.max_memory_allocated()/2**20 if dev.type=='cuda' else 0),
        caveats='Static-majority assumption; induced global biases only, not learned causal diagnosis; test frames within trajectories are dependent.')
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,3,figsize=(11,4)); ix=np.arange(len(modes))
    for ax,key,label in zip(axes,['RSR','URR','fscore@0.05'],['RSR ↑','URR ↓','F@5cm ↑']):
        for j,m in enumerate(['scenemend','common_mode_guard','common_mode_correction']):
            ax.bar(ix+(j-1)*.25,[summary[k][m][key] or 0 for k in modes],.25,label=m)
        ax.set_xticks(ix,modes,rotation=20); ax.set_ylabel(label)
    axes[0].legend(fontsize=8); fig.suptitle('Same scene, same frame corruptions, paired methods'); fig.tight_layout()
    for ext in ['png','svg']: fig.savefig(out/f'metrics.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5)); mat=np.array([[tn,fp],[fn,tp]])
    im=ax.imshow(mat,cmap='Blues'); ax.set_xticks([0,1],['accept','abstain']); ax.set_yticks([0,1],['clean frame','biased frame']); ax.set_xlabel('Decision'); ax.set_ylabel('Injected condition')
    for i in range(2):
        for j in range(2): ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>mat.max()/2 else 'black')
    fig.colorbar(im,ax=ax); fig.tight_layout()
    for ext in ['png','svg']: fig.savefig(out/f'frame_confusion.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    sample=[z for z in frames if z['scene']=='7scenes_pumpkin' and z['kind']=='incorrect_depth' and z['severity']==3 and z['observation']=='depth_bias' and z['method']=='common_mode_guard']
    if sample:
        fig,ax=plt.subplots(figsize=(9,4)); tt=[z['frame'] for z in sample]; shift=[z['shift'] for z in sample]
        ax.plot(tt,shift,'o-',label='median signed residual'); ax.axhline(threshold,color='r',ls='--',label='validation threshold'); ax.axhline(-threshold,color='r',ls='--')
        for z in sample:
            if z['active']: ax.axvspan(z['frame']-.45,z['frame']+.45,color='orange',alpha=.15)
        ax.set(xlabel='Frame',ylabel='Median depth residual (m)',title='Orange = injected depth bias'); ax.legend(); fig.tight_layout()
        for ext in ['png','svg']: fig.savefig(out/f'evidence_timeline.{ext}',dpi=200,bbox_inches='tight')
        plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
