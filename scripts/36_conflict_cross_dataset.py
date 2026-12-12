"""Evaluate existing 7-Scenes trained hypothesis checkpoint cross-dataset."""
import argparse,importlib.util,json,csv,dataclasses
from pathlib import Path
import numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scenemend.corruption.benchmark import make_spec,load_scene,make_sample,run_stream,evaluate_sample
from scenemend.models.memory.update import SceneUpdater
from scenemend.utils.config import load_config
spec=importlib.util.spec_from_file_location('ledger25',Path(__file__).with_name('35_train_conflict_hypotheses.py')); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
p=argparse.ArgumentParser(); p.add_argument('--out',required=True); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
cfg=load_config('debug'); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ck=torch.load('outputs/trained_conflict_hypotheses_seed51_v2/checkpoint.pt',map_location=dev,weights_only=False); net=mod.Score().to(dev); net.load_state_dict(ck['model']); net.eval(); threshold=ck['thresholds']['learned']; rows=[]
manifest=json.loads(Path('outputs/dataset_overview_20261115/manifest.json').read_text(encoding='utf8'))
for item in manifest:
 ds=item['dataset']
 if not item.get('depth') or not item.get('pose'):
  rows.append(dict(dataset=ds,status='skipped',reason='RGB-only: metric RGB-D reference unavailable')); continue
 try:
  name='pumpkin' if ds=='7scenes' else item['sequence']; spec=make_spec(cfg,ds,name,12,6); scene=load_scene(cfg,spec,dev,cache=False); sample=make_sample(cfg,scene,'incorrect_depth',2,123)
  first=dataclasses.replace(scene,revisit=scene.revisit[:3],views=scene.views[:3]); rec=mod.bounded.gather(cfg,first,sample,dev,.12); rec['scene']=dataclasses.replace(scene,revisit=scene.revisit[3:],views=scene.views[3:]); ev=mod.evidence(rec,dev); score=mod.score(net,ev,dev); chosen=rec['eligible']&(score>=threshold)
  proposed=sample.memory.clone(); proposed.xyz=torch.tensor(np.where(chosen[:,None],rec['candidate'],rec['xyz']),device=dev)
  base,info=run_stream(cfg,scene,sample,SceneUpdater(cfg,'scenemend'),dev)
  for method,mem in [('learned',proposed),('scenemend',base)]:
   rows.append(dict(dataset=ds,status='ok',method=method,coverage=float(chosen.mean()) if method=='learned' else None,**evaluate_sample(cfg,scene,sample,mem)))
  fig,axes=plt.subplots(1,4,figsize=(14,4))
  for ax,title,pts in zip(axes,['Corrupted','Learned candidate','SceneMend','Fused reference'],[sample.memory.xyz,proposed.xyz,base.xyz,scene.ref.xyz]):
   q=pts.detach().cpu().numpy(); q=q[::max(1,len(q)//12000)]; ax.scatter(q[:,0],q[:,2],s=.2); ax.set_aspect('equal'); ax.set_title(title); ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
  fig.suptitle(f'{ds}: fixed 7-Scenes trained model; action spaces differ'); fig.tight_layout(); fig.savefig(out/(ds+'_comparison.png'),dpi=180); fig.savefig(out/(ds+'_comparison.svg')); plt.close(fig)
  print(ds,'completed',flush=True)
 except Exception as e: rows.append(dict(dataset=ds,status='failed',reason=repr(e))); print(ds,'failed',repr(e),flush=True)
fields=sorted(set().union(*(r.keys() for r in rows)))
with (out/'results.csv').open('w',encoding='utf8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
