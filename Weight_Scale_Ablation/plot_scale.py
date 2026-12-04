import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot(directory):
    directory=Path(directory)
    with (directory/'summary.csv').open() as f: rows=list(csv.DictReader(f))
    candidates=sorted([r for r in rows if r['factor']],key=lambda r:float(r['factor']))
    if not candidates:return
    baseline=next((r for r in rows if r['method']=='MXFP4_W_only'),None)
    fp=next((r for r in rows if r['method']=='FP_reference'),None)
    metric='ppl' if 'ppl' in rows[0] else 'accuracy_pct'
    names=[f'{float(r["factor"]):g}×' for r in candidates]
    fig,ax=plt.subplots(figsize=(6.1,3.6),layout='constrained')
    vals=[float(r[metric]) for r in candidates]
    ax.plot(names,vals,'o-',color='#397c90',label='Adaptive scale only')
    if baseline:ax.axhline(float(baseline[metric]),ls='--',color='#c66b6b',label='MXFP4 W-only')
    if fp:ax.axhline(float(fp[metric]),ls=':',color='#666666',label='FP reference')
    ax.set(xlabel='Candidate subgroup scale multiplier',ylabel='Perplexity (lower is better)' if metric=='ppl' else 'Accuracy (%) (higher is better)')
    ax.grid(axis='y',alpha=.22);ax.legend(frameon=False)
    for ext in ('pdf','png'):fig.savefig(directory/f'task_metric.{ext}',dpi=300)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.1,3.6),layout='constrained');other=ax.twinx()
    ax.bar(names,[float(r['selected_pct']) for r in candidates],color='#397c90',alpha=.75,label='Metadata = 1')
    other.plot(names,[float(r['mse_reduction_pct']) for r in candidates],'o-',color='#c66b6b',label='MSE reduction')
    ax.set(xlabel='Candidate subgroup scale multiplier',ylabel='Selected subgroups (%)',ylim=(0,100));other.set(ylabel='Weight MSE reduction (%)',ylim=(0,100))
    ax.legend(loc='upper left',frameon=False);other.legend(loc='upper right',frameon=False)
    for ext in ('pdf','png'):fig.savefig(directory/f'selection_mse.{ext}',dpi=300)
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');plot(p.parse_args().directory)
