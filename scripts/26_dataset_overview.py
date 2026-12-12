"""Render one available sample from each configured dataset; no inferred GT."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scenemend.datasets import DATASETS,build_sequence
from scenemend.utils.config import load_config
p=argparse.ArgumentParser(); p.add_argument('--out',required=True); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
cfg=load_config('debug'); summary=[]
for name,cls in DATASETS.items():
    entry={'dataset':name,'status':'failed'}
    try:
        seqs=cls.list_sequences(cfg.data_root); entry['available_sequences']=len(seqs)
        for seq in seqs:
            try:
                dataset=build_sequence(name,seq,cfg.data_root,image_scale=.5,max_depth=cfg.data.max_depth)
                if len(dataset)<1: continue
                frame=dataset[len(dataset)//2]
                if frame.rgb is None: continue
                break
            except Exception: continue
        else: raise RuntimeError('no readable sequence')
        entry.update(status='ok',sequence=seq,frame=frame.name,depth=frame.depth is not None,pose=bool(np.isfinite(frame.T_wc).all()))
        fig=plt.figure(figsize=(12,4)); ax=fig.add_subplot(131); ax.imshow(frame.rgb); ax.set_title('RGB'); ax.axis('off')
        ax=fig.add_subplot(132)
        if frame.depth is not None:
            d=frame.depth; im=ax.imshow(np.where(d>0,d,np.nan),cmap='turbo'); fig.colorbar(im,ax=ax,shrink=.7,label='m'); ax.set_title('Measured depth')
            ax3=fig.add_subplot(133,projection='3d'); v,u=np.mgrid[0:d.shape[0]:5,0:d.shape[1]:5]; z=d[::5,::5]; ok=np.isfinite(z)&(z>0)
            x=(u-frame.K[0,2])/frame.K[0,0]*z; y=(v-frame.K[1,2])/frame.K[1,1]*z
            ax3.scatter(x[ok],z[ok],-y[ok],c=frame.rgb[::5,::5][ok]/255.,s=.15); ax3.set_title('Single-view point cloud'); ax3.set_xlabel('x (m)'); ax3.set_ylabel('z (m)')
        else:
            ax.text(.5,.5,'Depth unavailable in loader',ha='center',va='center'); ax.set_axis_off(); ax3=fig.add_subplot(133); ax3.text(.5,.5,'3D unavailable without depth',ha='center',va='center'); ax3.set_axis_off()
        fig.suptitle(f'{name} | {seq} | {frame.name}'); fig.tight_layout(); fig.savefig(out/f'{name}.png',dpi=200); fig.savefig(out/f'{name}.svg'); plt.close(fig)
    except Exception as exc: entry['error']=str(exc)
    summary.append(entry); print(json.dumps(entry,ensure_ascii=False),flush=True)
(out/'manifest.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
