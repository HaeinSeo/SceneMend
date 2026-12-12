"""Frame-level conflict classifier pilot, isolated from the core project."""
import argparse, importlib.util, json, csv, time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score
from scenemend.utils.config import load_config

spec=importlib.util.spec_from_file_location('cm',Path(__file__).with_name('23_common_mode_correction.py'))
cm=importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)

class Classifier(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.net=torch.nn.Sequential(torch.nn.Linear(4,32),torch.nn.Tanh(),torch.nn.Linear(32,4))
    def forward(self,x): return self.net(x)

@torch.no_grad()
def sequence(cfg,scene,sample,dev,mode,model=None,mean=None,std=None):
    mem=sample.memory.clone(); updater=cm.SceneUpdater(cfg,'scenemend'); examples=[]
    for t,frame in cm.stream_frames(scene,sample,dev):
        frame,active=cm.corrupt_frame(frame,t,mode)
        shift,n,local,occ=cm.frame_evidence(mem,frame,cfg,t+1)
        if not np.isfinite(shift): shift=0.
        x=np.array([shift,local,occ,np.log1p(n)/12],dtype=np.float32)
        # Labels describe controlled interventions, not identifiable pixel causes.
        is_occ=sample.occluder is not None and sample.occluder['t_start'] <= t < sample.occluder['t_end']
        label=1 if active else (2 if is_occ else (0 if sample.meta['type']=='occlusion' else 3))
        pred=int(model(torch.tensor((x-mean)/std,device=dev)).argmax().item()) if model is not None else -1
        examples.append((x,label,pred))
        if pred != 1: updater.step(mem,frame,float(t+1))
        if sample.occluder is not None and t>=sample.occluder['t_start'] and len(mem):
            shell=((mem.xyz-sample.occluder['center']).norm(dim=-1)-sample.occluder['radius']).abs()<2.5*cfg.memory.voxel_size
            mem.gt_error |= shell; mem.gt_action[shell]=cm.REPLACE
    return cm.evaluate_sample(cfg,scene,sample,cm.finalize_memory(mem)),examples

def loadcases(cfg,names,dev,seed,nmap,nrev):
    return list(cm.cases(cfg,names,dev,seed,nmap,nrev))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--seed',type=int,default=42); p.add_argument('--n-map',type=int,default=12); p.add_argument('--n-rev',type=int,default=8); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); torch.manual_seed(a.seed); np.random.seed(a.seed)
    cfg=load_config('debug'); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); start=time.time()
    if dev.type=='cuda': torch.cuda.reset_peak_memory_stats()
    splits={'train':['chess','fire','heads'],'validation':['office'],'test':['pumpkin','redkitchen','stairs']}; data={}; cases={}
    for split in splits:
        cases[split]=loadcases(cfg,splits[split],dev,a.seed,a.n_map,a.n_rev); data[split]=[]
        for scene,sample,kind,severity in cases[split]:
            for mode in ['clean','depth_bias','pose_bias']:
                _,e=sequence(cfg,scene,sample,dev,mode); data[split]+=e
            print('collect',split,scene.spec.name,kind,severity,flush=True)
    x=np.stack([z[0] for z in data['train']]); y=np.array([z[1] for z in data['train']]); mean=x.mean(0); std=x.std(0).clip(min=.001)
    vx=torch.tensor((np.stack([z[0] for z in data['validation']])-mean)/std,device=dev); vy=torch.tensor([z[1] for z in data['validation']],device=dev)
    model=Classifier().to(dev); opt=torch.optim.Adam(model.parameters(),lr=.002); rng=np.random.default_rng(a.seed); best=-1; state=None
    buckets=[np.flatnonzero(y==i) for i in range(4)]
    if any(len(z)==0 for z in buckets): raise RuntimeError('Missing intervention class')
    for ep in range(80):
        model.train(); idx=np.concatenate([rng.choice(b,128) for b in buckets]); xx=torch.tensor((x[idx]-mean)/std,device=dev); yy=torch.tensor(y[idx],device=dev)
        loss=torch.nn.functional.cross_entropy(model(xx),yy); opt.zero_grad(); loss.backward(); opt.step(); model.eval()
        with torch.no_grad(): pred=model(vx).argmax(1).cpu().numpy()
        f=float(f1_score(vy.cpu().numpy(),pred,average='macro',zero_division=0))
        if f>best: best=f; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state); model.eval(); torch.save({'model':state,'mean':mean,'std':std,'args':vars(a)},out/'checkpoint.pt')
    rows=[]; truth=[]; prediction=[]
    for scene,sample,kind,severity in cases['test']:
        for mode in ['clean','depth_bias','pose_bias']:
            for method in ['scenemend','learned']:
                met,e=sequence(cfg,scene,sample,dev,mode,model if method=='learned' else None,mean,std)
                rows.append(dict(scene=scene.spec.name,kind=kind,severity=severity,mode=mode,method=method,**met))
                if method=='learned': truth.extend(z[1] for z in e); prediction.extend(z[2] for z in e)
        print('test',scene.spec.name,kind,severity,flush=True)
    with (out/'per_scenario.csv').open('w',newline='',encoding='utf-8') as f:
        keys=sorted(set().union(*(r.keys() for r in rows))); w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    matrix=confusion_matrix(truth,prediction,labels=[0,1,2,3]); summary={}
    for mode in ['clean','depth_bias','pose_bias']:
        summary[mode]={}
        for method in ['scenemend','learned']:
            z=[r for r in rows if r['mode']==mode and r['method']==method]; summary[mode][method]={}
            for k in ['RSR','URR','fscore@0.05']:
                vals=np.array([r[k] for r in z],float); vals=vals[np.isfinite(vals)]; summary[mode][method][k]=float(vals.mean()) if len(vals) else None
    result={'args':vars(a),'splits':splits,'classes':['no injected conflict','observation bias','temporary occlusion','memory corruption scenario'],
      'validation_macro_f1':best,'test_macro_f1':float(f1_score(truth,prediction,average='macro',zero_division=0)),
      'confusion':matrix.tolist(),'summary':summary,'peak_vram_mb':torch.cuda.max_memory_allocated()/2**20 if dev.type=='cuda' else 0,'elapsed_s':time.time()-start,
      'limitations':'Frame intervention labels, not pointwise causes; one corruption seed, synthetic fixed bias; classes may overlap; no calibrated uncertainty.'}
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(7,5)); im=ax.imshow(matrix,cmap='Blues'); labels=['clean','obs bias','occlusion','map scenario']; ax.set_xticks(range(4),labels,rotation=25); ax.set_yticks(range(4),labels); ax.set(xlabel='Prediction',ylabel='Injected label',title='Frame intervention classification')
    for i in range(4):
        for j in range(4): ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(out/'confusion.png',dpi=200); fig.savefig(out/'confusion.svg'); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,4)); modes=['clean','depth_bias','pose_bias']; pos=np.arange(3)
    for ax,key in zip(axes,['RSR','URR','fscore@0.05']):
        for j,m in enumerate(['scenemend','learned']): ax.bar(pos+(j-.5)*.35,[summary[q][m][key] for q in modes],.35,label=m)
        ax.set_xticks(pos,modes,rotation=20); ax.set_ylabel(key)
    axes[0].legend(); fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=200); fig.savefig(out/'comparison.svg'); plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
