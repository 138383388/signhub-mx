"""Plot HUB group-size (K) sweep results as line charts.

Usage:
    python plot_hub_group_sweep.py [path/to/hub_group_sweep.csv] [outdir]

Defaults: 结果/hub_group_sweep/hub_group_sweep.csv -> 结果/hub_group_sweep/plots/
Generates, per model: one figure with PPL (twin axis) + accuracies vs K,
plus one cross-model comparison figure (one subplot per metric).
X-axis carries both the subgroup size K and the equivalent weight bits.
If fp16 / mxfp4 rows ever appear in the CSV they are drawn as dashed reference
lines. English labels to avoid missing-CJK-font boxes.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

K_ORDER = [4, 8, 16, 32]
PPL_METRICS = [("wikitext2_ppl", "WikiText-2 PPL", "tab:blue"),
               ("c4_ppl", "C4 PPL", "tab:orange")]
ACC_METRICS = [("hellaswag_acc_norm", "HellaSwag (acc_norm)", "tab:green"),
               ("arc_challenge_acc_norm", "ARC-Challenge (acc_norm)", "tab:red"),
               ("arc_easy_acc_norm", "ARC-Easy (acc_norm)", "tab:purple")]
ALL_METRICS = PPL_METRICS + ACC_METRICS
BASELINE_METHODS = {"fp16": "#777777", "mxfp4": "#444444"}


def load(csv_path):
    with open(csv_path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    models = {}
    for r in rows:
        m = r["model"].strip()
        k = int(float(r["hub_group_size"]))
        d = models.setdefault(m, {})
        for key, _, _ in ALL_METRICS:
            v = r.get(key, "")
            if v not in ("", None):
                d.setdefault(k, {})[key] = float(v)
        if r.get("equivalent_weight_bits"):
            d.setdefault("bits", {})[k] = float(r["equivalent_weight_bits"])
    return models


def bits_ticks(ax, bits_map):
    """Secondary top x-axis: equivalent weight bits aligned to K ticks."""
    sec = ax.secondary_xaxis("top")
    sec.set_xticks(K_ORDER)
    sec.set_xticklabels([f"{bits_map.get(k, float('nan')):g}" for k in K_ORDER])
    sec.set_xlabel("equivalent weight bits (4 + 8/32 + 1/K)")
    return sec


def plot_model(model, data, outdir):
    ks = [k for k in K_ORDER if k in data]
    bits = data.get("bits", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    for key, label, color in PPL_METRICS:
        ys = [data[k][key] for k in ks if key in data[k]]
        xs = [k for k in ks if key in data[k]]
        ax1.plot(xs, ys, marker="o", color=color, label=label)
    ax1.set_xlabel("subgroup size K")
    ax1.set_ylabel("perplexity ↓")
    ax1.set_xticks(K_ORDER)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax1.set_title(f"{model} — PPL vs K")
    bits_ticks(ax1, bits)

    for key, label, color in ACC_METRICS:
        ys = [100 * data[k][key] for k in ks if key in data[k]]
        xs = [k for k in ks if key in data[k]]
        ax2.plot(xs, ys, marker="s", color=color, label=label)
    acc_vals = [100 * data[k][key] for _, key, _ in ACC_METRICS for k in ks if key in data[k]]
    if acc_vals:
        ax2.set_ylim(bottom=max(0, min(acc_vals) - 1))
    ax2.set_xlabel("subgroup size K")
    ax2.set_ylabel("accuracy (%) ↑")
    ax2.set_xticks(K_ORDER)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    ax2.set_title(f"{model} — accuracy vs K")
    bits_ticks(ax2, bits)

    fig.tight_layout()
    stem = os.path.join(outdir, f"hub_group_sweep_{model}")
    fig.savefig(stem + ".png", dpi=200)
    fig.savefig(stem + ".pdf")
    plt.close(fig)
    return stem + ".png", stem + ".pdf"


def plot_comparison(models, outdir):
    fig, axes = plt.subplots(1, len(ALL_METRICS), figsize=(3.6 * len(ALL_METRICS), 3.4))
    colors = {"mistral-7b-v0.3": "tab:blue", "qwen2.5-7b": "tab:red"}
    for ax, (key, label, _) in zip(axes, ALL_METRICS):
        for model, data in models.items():
            pts = [(k, data[k][key]) for k in K_ORDER if k in data and key in data[k]]
            if not pts:
                continue
            xs, ys = zip(*pts)
            ys = [100 * y if "acc" in key else y for y in ys]
            ax.plot(xs, ys, marker="o", color=colors.get(model), label=model)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("K")
        ax.set_xticks(K_ORDER)
        ax.grid(alpha=0.3)
        if any(k == "ppl" for k in [key]):
            ax.set_ylabel("PPL ↓")
    axes[0].legend(fontsize=8)
    fig.suptitle("HUB-only weight quantization across subgroup sizes K (weight-only track)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    stem = os.path.join(outdir, "hub_group_sweep_models_compare")
    fig.savefig(stem + ".png", dpi=200)
    fig.savefig(stem + ".pdf")
    plt.close(fig)
    return stem + ".png", stem + ".pdf"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        here, "结果", "hub_group_sweep", "hub_group_sweep.csv")
    outdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(csv_path), "plots")
    os.makedirs(outdir, exist_ok=True)
    models = load(csv_path)
    if not models:
        sys.exit(f"no rows parsed from {csv_path}")
    made = []
    for m, d in models.items():
        made += plot_model(m, d, outdir)
    made += plot_comparison(models, outdir)
    print("wrote:")
    for p in made:
        print("  ", p)


if __name__ == "__main__":
    main()
