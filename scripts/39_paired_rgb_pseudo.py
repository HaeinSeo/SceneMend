"""RGB-only VGGT pseudo-reference repair pilot, not independent GT evaluation."""
import argparse,json,csv,importlib.util,dataclasses
from pathlib import Path
import numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scenemend.datasets import DATASETS,build_sequence
from scenemend.models.geometry.vggt_runner import run_vggt,to_frames
from scenemend.models.memory.point_memory import fuse_frames
from scenemend.corruption.benchmark import SceneSpec,SceneData,make_sample,run_stream,evaluate_sample
from scenemend.corruption.ops import make_views
from scenemend.models.memory.update import SceneUpdater
from scenemend.models.diagnosis.refine_gate import RefineGate
from scenemend.utils.config import load_config
from scenemend.visualization.panels import state_map
from scenemend.visualization.colors import state_colors
from scenemend.visualization.figures import hstack,label_image,write_video
from scenemend.visualization.render import render_scene,overview_camera
p=argparse.ArgumentParser(); p.add_argument('--out',required=True); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
sp=importlib.util.spec_from_file_location('ledger25',Path(__file__).with_name('35_train_conflict_hypotheses.py')); lm=importlib.util.module_from_spec(sp); sp.loader.exec_module(lm)
cfg=load_config('debug'); cfg.vggt.num_frames=8; cfg.vggt.image_size=392; cfg.data.max_depth=0.; dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); rows=[]
checkpoint=torch.load('outputs/trained_conflict_hypotheses_seed51_v2/checkpoint.pt',map_location=dev,weights_only=False); net=lm.Score().to(dev); net.load_state_dict(checkpoint['model']); net.eval()
for ds in ['kitti','dl3dv']:
 try:
  seq=DATASETS[ds].list_sequences(cfg.data_root)[0]; data=build_sequence(ds,seq,cfg.data_root,image_scale=.5,max_depth=0.)
  ids=np.linspace(0,min(len(data)-1,70),8).astype(int); frames=[data[int(i)] for i in ids]
  res=run_vggt(cfg,frames,dev,key='pseudo_repair_'+ds,use_cache=False)
  aligned={'depth':res.depth,'T_wc':res.T_wc,'K':res.K,'scale':1.}
  vf=to_frames(frames,aligned,res,pose='vggt',intrinsics='vggt',max_depth=0.)
  clean=fuse_frames(vf[:4],cfg,dev); ref=fuse_frames(vf,cfg,dev)
  scene=SceneData(SceneSpec(ds,seq,seq,list(ids[:4]),list(ids[4:]),name=ds),clean,ref,vf[4:],make_views(vf[4:],dev))
  sample=make_sample(cfg,scene,'spurious',2,123); finals={}
  for method in ['no_update','fusion','threshold','scenemend']:
   final,info=run_stream(cfg,scene,sample,SceneUpdater(cfg,method),dev); finals[method]=final
   rows.append(dict(dataset=ds,status='ok',sequence=seq,method=method,vggt_peak_mb=res.stats['peak_vram_mb'],**evaluate_sample(cfg,scene,sample,final),**info))
  gate=RefineGate(net,checkpoint['thresholds']['learned']); timeline=[]; poses=np.stack([f.T_wc for f in scene.revisit]); H,W=scene.revisit[0].hw; camera=overview_camera(sample.clean.xyz,poses,40,-25)
  def callback(t,mem,obs,ev,diag,plan,s_mem,s_obs):
   rgb=(obs['rgb'].clamp(0,1)*255).byte().cpu().numpy(); state=state_map(ev,diag.state_mem,diag.state_obs)
   view=render_scene(mem.xyz,state_colors(mem.state),camera,hw=(H,int(H*4/3)),cameras=poses[:int(t)+1],cam_K=scene.revisit[0].K,cam_hw=(H,W),point_size=cfg.memory.voxel_size*.6)
   timeline.append(hstack([label_image(rgb,f'Observation t={int(t)}'),label_image(state,'Scene-state map'),label_image(view,'VGGT pseudo memory + cameras')]))
  learned,info=run_stream(cfg,scene,sample,SceneUpdater(cfg,'scenemend',photo=gate),dev,callback=callback)
  if timeline: write_video(timeline,out/(ds+'_timeline.mp4'),fps=4)
  rows.append(dict(dataset=ds,status='ok',sequence=seq,method='refine_gate',proposed=gate.proposed,rejected=gate.rejected,vggt_peak_mb=res.stats['peak_vram_mb'],**evaluate_sample(cfg,scene,sample,learned),**info))
  fig,axes=plt.subplots(1,5,figsize=(17,4))
  for ax,title,pts in zip(axes,['Corrupted','SceneMend + REFINE gate','Threshold','SceneMend','VGGT pseudo-reference'],[sample.memory.xyz,learned.xyz,finals['threshold'].xyz,finals['scenemend'].xyz,ref.xyz]):
   q=pts.detach().cpu().numpy(); q=q[::max(1,len(q)//10000)]; ax.scatter(q[:,0],q[:,2],s=.2); ax.set_aspect('equal'); ax.set_title(title); ax.set_xlabel('x (VGGT units)'); ax.set_ylabel('z (VGGT units)')
  fig.suptitle(ds+' | pseudo-reference: same VGGT input; arbitrary scale'); fig.tight_layout(); fig.savefig(out/(ds+'_pseudo_repair.png'),dpi=180); fig.savefig(out/(ds+'_pseudo_repair.svg')); plt.close(fig)
  print(ds,'completed',flush=True)
 except Exception as e:
  rows.append(dict(dataset=ds,status='failed',reason=repr(e))); print(ds,'failed',repr(e),flush=True)
fields=sorted(set().union(*(r.keys() for r in rows)))
with (out/'results.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

