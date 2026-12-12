"""Paired online REFINE gate experiment on RGB-D data, isolated outputs."""
import argparse,csv,importlib.util,json
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scenemend.corruption.benchmark import make_spec,load_scene,make_sample,run_stream,evaluate_sample
from scenemend.models.memory.update import SceneUpdater
from scenemend.models.diagnosis.refine_gate import RefineGate
from scenemend.utils.config import load_config
from scenemend.visualization.panels import state_map
from scenemend.visualization.colors import state_colors
from scenemend.visualization.figures import hstack,label_image,write_video
from scenemend.visualization.render import render_scene,overview_camera
sp=importlib.util.spec_from_file_location('conflict_training',Path(__file__).with_name('35_train_conflict_hypotheses.py')); mod=importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
p=argparse.ArgumentParser(); p.add_argument('--out',required=True); args=p.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
cfg=load_config('debug'); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ck=torch.load('outputs/trained_conflict_hypotheses_seed51_v2/checkpoint.pt',map_location=dev,weights_only=False)
net=mod.Score().to(dev); net.load_state_dict(ck['model']); net.eval(); threshold=ck['thresholds']['learned']; records=[]
manifest=json.loads(Path('outputs/dataset_overview_20261115/manifest.json').read_text(encoding='utf-8'))
for item in manifest:
 ds=item['dataset']
 if not item.get('depth') or not item.get('pose'):
  records.append(dict(dataset=ds,status='skipped',reason='RGB-only; requires separate pseudo-reference protocol')); continue
 try:
  seq='pumpkin' if ds=='7scenes' else item['sequence']; spec=make_spec(cfg,ds,seq,12,6); scene=load_scene(cfg,spec,dev,cache=False); sample=make_sample(cfg,scene,'incorrect_depth',2,123)
  results={}; poses=np.stack([f.T_wc for f in scene.revisit]); camera=overview_camera(sample.clean.xyz,poses,40,-25); H,W=scene.revisit[0].hw
  for method in ['scenemend','refine_gate']:
   gate=RefineGate(net,threshold) if method=='refine_gate' else None; frames=[]
   def cb(t,mem,obs,ev,diag,plan,s_mem,s_obs):
    # callback runs before the update; each frame depicts the current memory.
    rgb=(obs['rgb'].clamp(0,1)*255).byte().cpu().numpy(); state=state_map(ev,diag.state_mem,diag.state_obs)
    view=render_scene(mem.xyz,state_colors(mem.state),camera,hw=(H,int(H*4/3)),cameras=poses[:int(t)+1],cam_K=scene.revisit[0].K,cam_hw=(H,W),point_size=cfg.memory.voxel_size*.6)
    frames.append(hstack([label_image(rgb,f'Observation t={int(t)}'),label_image(state,'Scene-state map'),label_image(view,'Memory + cameras')]))
   final,info=run_stream(cfg,scene,sample,SceneUpdater(cfg,'scenemend',photo=gate),dev,callback=cb if method=='refine_gate' else None)
   results[method]=final
   records.append(dict(dataset=ds,status='ok',sequence=seq,method=method,proposed=gate.proposed if gate else None,rejected=gate.rejected if gate else None,**evaluate_sample(cfg,scene,sample,final),**info))
   if frames: write_video(frames,out/(ds+'_timeline.mp4'),fps=4)
  fig,axes=plt.subplots(1,4,figsize=(14,4))
  for ax,title,pts in zip(axes,['Corrupted','SceneMend','SceneMend + REFINE gate','Fused reference'],[sample.memory.xyz,results['scenemend'].xyz,results['refine_gate'].xyz,scene.ref.xyz]):
   q=pts.detach().cpu().numpy(); q=q[::max(1,len(q)//12000)]; ax.scatter(q[:,0],q[:,2],s=.2); ax.set_title(title); ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('z (m)')
  fig.suptitle(ds+': same observation and updater; 12 map / 6 revisit'); fig.tight_layout(); fig.savefig(out/(ds+'_comparison.png'),dpi=180); fig.savefig(out/(ds+'_comparison.svg')); plt.close(fig)
  print(ds,'completed',flush=True)
 except Exception as exc:
  records.append(dict(dataset=ds,status='failed',reason=repr(exc))); print(ds,'failed',repr(exc),flush=True)
fields=sorted(set().union(*(r.keys() for r in records)))
with (out/'results.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(records)

