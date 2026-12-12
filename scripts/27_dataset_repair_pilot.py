import argparse,json,csv,traceback
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scenemend.corruption.benchmark import make_spec,load_scene,make_sample,run_stream,evaluate_sample
from scenemend.models.memory.update import SceneUpdater
from scenemend.utils.config import load_config
p=argparse.ArgumentParser(); p.add_argument('--out',required=True); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
cfg=load_config('debug'); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); manifest=json.loads(Path('outputs/dataset_overview_20261115/manifest.json').read_text(encoding='utf-8')); rows=[]
for item in manifest:
 ds=item['dataset']
 if not item.get('depth') or not item.get('pose'):
  rows.append(dict(dataset=ds,status='skipped',reason='Loader lacks RGB-D or pose; no metric reference')); continue
 try:
  name='pumpkin' if ds=='7scenes' else item['sequence']; spec=make_spec(cfg,ds,name,n_map=12,n_rev=6); scene=load_scene(cfg,spec,dev,cache=False)
  sample=make_sample(cfg,scene,'incorrect_depth',2,123); results={}
  for method in ['no_update','fusion','threshold','scenemend']:
   final,info=run_stream(cfg,scene,sample,SceneUpdater(cfg,method),dev); results[method]=final
   rows.append(dict(dataset=ds,status='ok',sequence=name,method=method,**evaluate_sample(cfg,scene,sample,final),**info))
  fig,axes=plt.subplots(1,4,figsize=(14,4)); arrays=[sample.memory.xyz,results['threshold'].xyz,results['scenemend'].xyz,scene.ref.xyz]
  for ax,title,pts in zip(axes,['Corrupted','Threshold','SceneMend','Fused reference'],arrays):
   q=pts.detach().cpu().numpy(); q=q[::max(1,len(q)//12000)]; ax.scatter(q[:,0],q[:,2],s=.2); ax.set_title(title); ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
  fig.suptitle(f'{ds}: synthetic incorrect depth, severity 2 (reference is sensor fusion)'); fig.tight_layout(); fig.savefig(out/f'{ds}_repair.png',dpi=180); fig.savefig(out/f'{ds}_repair.svg'); plt.close(fig)
  print(ds,'completed',flush=True)
 except Exception as e:
  rows.append(dict(dataset=ds,status='failed',reason=str(e))); print(ds,'failed',str(e),flush=True)
fields=sorted(set().union(*(r.keys() for r in rows)))
with (out/'results.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
