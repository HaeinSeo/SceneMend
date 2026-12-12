"""Plot paired scenario results from the independent abstention experiment."""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('run',type=Path); args=p.parse_args()
with (args.run/'per_scenario.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
methods=['no_update','residual','confidence','learned','existing_threshold','existing_scenemend']
colors={'no_update':'#777777','residual':'#e99547','confidence':'#b7a449','learned':'#3974b9','existing_threshold':'#b36d92','existing_scenemend':'#61a57d'}
def num(x):
    try: return float(x)
    except (TypeError,ValueError): return float('nan')
fig,ax=plt.subplots(figsize=(7,5))
for m in methods:
    a=[r for r in rows if r['method']==m]; x=np.array([num(r['URR']) for r in a]); y=np.array([num(r['RSR']) for r in a]); ok=np.isfinite(x)&np.isfinite(y)
    ax.scatter(x[ok],y[ok],color=colors[m],alpha=.22,s=18)
    if ok.any(): ax.scatter(x[ok].mean(),y[ok].mean(),color=colors[m],edgecolor='black',s=100,label=m)
ax.set(xlabel='Unnecessary revision rate ↓',ylabel='Repair success rate ↑',title='Scenario points; outlined = mean (defined RSR only)'); ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout()
for ext in ['png','svg']: fig.savefig(args.run/('repair_preservation_tradeoff.'+ext),dpi=200)
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
for ax,k in zip(axes,['drift','incorrect_depth','occlusion']):
    for m in ['residual','learned','existing_scenemend']:
        ys=[]
        for severity in [1,2,3]:
            v=np.array([num(r['URR']) for r in rows if r['kind']==k and r['method']==m and int(r['severity'])==severity]); ys.append(np.nanmean(v))
        ax.plot([1,2,3],ys,'o-',color=colors[m],label=m)
    ax.set(title=k,xlabel='Severity',xticks=[1,2,3]); ax.grid(alpha=.2)
axes[0].set_ylabel('URR ↓'); axes[-1].legend(fontsize=8); fig.suptitle('Preservation by corruption and severity'); fig.tight_layout()
for ext in ['png','svg']: fig.savefig(args.run/('preservation_by_severity.'+ext),dpi=200)
plt.close(fig)
