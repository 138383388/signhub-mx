"""Plot results of run_weight_hub_stats.py as side-by-side 3-way bar charts."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS = {'HUB Better': '#4B899D', 'Approx. Equal': '#E3B969', 'HUB Worse': '#C8787B'}
MODEL_ORDER = ['Qwen2.5-7B', 'Mistral-7B-v0.3', 'GPT-J-6B']


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def chart(rows, labels, out_base, title, figsize=None):
    if not rows:
        return
    labels = list(labels)
    x = np.arange(len(rows))
    width = 0.25
    fig, ax = plt.subplots(figsize=figsize or (max(8, 1.3 * len(rows) + 2), 5.4))
    for offset, (name, field) in enumerate([
        ('HUB Better', 'better_pct'),
        ('Approx. Equal', 'equal_pct'),
        ('HUB Worse', 'worse_pct'),
    ]):
        y = [float(r[field]) for r in rows]
        bars = ax.bar(x + (offset-1)*width, y, width=width*0.92, color=COLORS[name], label=name)
        for bar, val in zip(bars, y):
            ax.text(bar.get_x() + bar.get_width()/2, val+0.7, f'{val:.1f}%',
                    ha='center', va='bottom', fontsize=9, rotation=90)
    ax.set_xticks(x, labels, rotation=18 if len(rows) < 6 else 38, ha='right')
    ax.set_ylim(0, 70)
    ax.set_ylabel('Elements (%)', fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=16)
    ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.11), frameon=False)
    ax.grid(axis='y', linestyle='--', alpha=0.23)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix('.png'), dpi=220, bbox_inches='tight')
    fig.savefig(out_base.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def render(output):
    overall = output / 'overall_summary.csv'
    groups = output / 'group_summary.csv'
    if overall.exists():
        rows = read_csv(overall)
        rows.sort(key=lambda r: MODEL_ORDER.index(r['model']) if r['model'] in MODEL_ORDER else 999)
        chart(rows, [r['model'] for r in rows], output / 'figures' / 'hub_weight_overall',
              'HUB Quantization: Element-wise Weight Error Comparison')
    if groups.exists():
        rows = read_csv(groups)
        preferred = ['Attention Q', 'Attention K', 'Attention V', 'Attention O',
                     'FFN Gate', 'FFN Up', 'FFN Down', 'FFN Other',
                     'Token Embedding', 'Output Head', 'Normalization', 'Other']
        for model in MODEL_ORDER:
            sub = [r for r in rows if r['model'] == model]
            sub.sort(key=lambda r: preferred.index(r['group']) if r['group'] in preferred else 999)
            if sub:
                chart(sub, [r['group'] for r in sub],
                      output / 'figures' / ('hub_weight_groups_' + model.replace('/', '-')),
                      model + ': Weight Tensor Groups', figsize=(max(10, 1.08*len(sub)), 5.8))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output-dir', default='results')
    render(Path(p.parse_args().output_dir))
