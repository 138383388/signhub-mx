# -*- coding: utf-8 -*-
"""
把多个 Activation_Sign_Distribution 结果文件夹里的 "observed" 数据，
按 operator 画成三模型并列柱状图（每个位置三根柱子，三种颜色）。

数据来源（自动扫描，见 RESULTS_ROOT）:
    ...\\结果\\Activation_Sign_Distribution_20261124_imagenet_vit_full\\activation_sign_summary.csv
    ...\\结果\\Activation_Sign_Distribution_20261112\\activation_sign_summary.csv
同一个 (workload, dataset) 在多份结果里出现时，自动取最新的一份（按文件夹修改时间）。

用法:
    python plot_activation_sign_observed.py
输出:
    activation_sign_observed_grouped.png / .pdf   图
    activation_sign_observed_grouped.csv          画图用的数据（便于核对）
"""

import os
import sys
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # 无界面后端，避免弹窗；改成交互调试可注释掉
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# =============================================================================
# 1. 数据位置 —— 想换数据只改这里
# =============================================================================
# “结果”目录，脚本会扫描它下面所有含 activation_sign_summary.csv 的子文件夹。
# 默认使用本脚本同级的 结果/ 目录，也可用环境变量 ACTIVATION_SIGN_RESULTS_ROOT 覆盖。
RESULTS_ROOT = os.environ.get(
    "ACTIVATION_SIGN_RESULTS_ROOT",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "结果"),
)
SUMMARY_NAME = "activation_sign_summary.csv"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))  # 输出目录，可改成任意路径

# =============================================================================
# 2. 要画哪三个模型（按 workload + dataset 精确匹配；dataset=None 表示不限制）
#    label 是图例文字，color 是柱子填充色（淡色系，改这里就能换配色）
# =============================================================================
MODEL_SPECS = [
    dict(workload="bert-qnli", dataset=None,          label="BERT-base / QNLI",         color="#A9C6DB"),
    dict(workload="deit",      dataset="CIFAR-10",    label="DeiT-base / CIFAR-10",     color="#F3C9A6"),
    dict(workload="vit",       dataset="ImageNet-1K", label="ViT-base / ImageNet-1K",   color="#BFD2AE"),
]

# =============================================================================
# 3. x 轴：operator 的排列顺序 + 显示名称
#    顺序就是图中从左到右的顺序；想删/加某个 operator 直接改这两个表
# =============================================================================
OP_ORDER = [
    "q", "k", "softmax", "v", "v_pv",
    "attn_context", "attn_output",
    "ffn_act", "ffn_output",
    "residual_1", "residual_2",
    "layernorm_1", "layernorm_2",
]

OP_LABELS = {
    "q": "Q",
    "k": "K",
    "softmax": "Softmax",
    "v": "V",
    "v_pv": "V\n(PV axis)",          # \n 换行，和第二行标签对齐
    "attn_context": "Attn.\ncontext",
    "attn_output": "Attn.\noutput",
    "ffn_act": "FFN\nGELU",
    "ffn_output": "FFN\noutput",
    "residual_1": "Resid\nual1",
    "residual_2": "Resid\nual2",
    "layernorm_1": "Layer\nNorm 1",
    "layernorm_2": "Layer\nNorm 2",
}

# 取哪一列作为纵轴（观察值：同号 8 元素组的百分比）
VALUE_COL = "observed_same_sign_pct"

# =============================================================================
# 4. 版式参数 —— 字号/尺寸都在这里，改完直接重跑脚本即可
# =============================================================================
FIG_SIZE = (13.0, 5.4)          # 画布英寸尺寸 (宽, 高)；想让图更扁就调小高
SAVE_DPI = 300                  # PNG 分辨率；投稿一般 300~600
FONT_FAMILY = "DejaVu Sans"     # 想用 Times New Roman 就改成 "Times New Roman"

TITLE_TEXT = "Activation Sign Distribution by Operator "
FS_TITLE = 21                   # 大标题字号（reference 图里标题偏大，21~24 合适）
FS_AXIS_LABEL = 16              # 坐标轴标题字号（x/y 轴文字）
FS_TICK = 13                    # 刻度字号（x 轴 operator 名 + y 轴百分比）
FS_LEGEND = 15                  # 图例字号
FS_VALUE = 12                   # 柱顶数值标注字号

BAR_WIDTH = 0.225               # 单根柱子宽度（相对 1 个 group 的宽度）
BAR_GAP = 0.035                 # 同组内三根柱子之间的缝隙
EDGE_COLOR = "white"            # 柱子描边颜色（白色描边显得干净、有分隔感）
EDGE_WIDTH = 0.9                # 描边粗细；设 0 就是无描边

YLIM = (0, 112)                 # y 轴范围；上限留 12% 空间给柱顶数值标注
YTICKS = np.arange(0, 101, 20)  # y 轴刻度位置
TOP_SPACE = 0.86                # 标题/图例占用的顶部空白比例
Y_LABEL = "Same-sign 8-element groups (%)"

GRID_COLOR = "#DCDCDC"          # 横向网格线颜色
GRID_WIDTH = 0.8
GRID_ALPHA = 1.0
SPINE_WIDTH = 1.0               # 左/下坐标轴线宽

ANNOTATE_VALUES = True          # 是否在柱顶标数值（False = 全都不标）
ANNOTATE_MIN_PCT = 0.0          # 只标注高度 >= 该值(%)的柱子；0.0=全标


# =============================================================================
# 5. 读取数据
# =============================================================================
def load_all_summaries(root: str) -> pd.DataFrame:
    """扫描 root 下所有子文件夹的 activation_sign_summary.csv，拼成一张表。"""
    frames = []
    if not os.path.isdir(root):
        sys.exit(f"[错误] 结果目录不存在: {root}")

    for name in os.listdir(root):
        run_dir = os.path.join(root, name)
        csv_path = os.path.join(run_dir, SUMMARY_NAME)
        if not (os.path.isdir(run_dir) and os.path.isfile(csv_path)):
            continue
        df = pd.read_csv(csv_path)
        df["run_dir"] = name
        df["run_mtime"] = os.path.getmtime(run_dir)
        frames.append(df)
        print(f"[读取] {name}: {len(df)} 行")

    if not frames:
        sys.exit(f"[错误] 在 {root} 下没找到 {SUMMARY_NAME}")
    return pd.concat(frames, ignore_index=True)


def select_three_models(df: pd.DataFrame) -> pd.DataFrame:
    """按 MODEL_SPECS 各挑一行（同一个 workload/dataset 有多份结果时取最新）。"""
    picked = []
    for spec in MODEL_SPECS:
        sub = df[df["workload"] == spec["workload"]]
        if spec["dataset"] is not None:
            sub = sub[sub["dataset"] == spec["dataset"]]
        if sub.empty:
            sys.exit(f"[错误] 数据里没有 workload={spec['workload']}, dataset={spec['dataset']}")
        newest = sub["run_mtime"].max()
        sub = sub[sub["run_mtime"] == newest]
        picked.append(sub.assign(model_label=spec["label"]))
        print(f"[选用] {spec['label']}  <- {sorted(sub['run_dir'].unique())}")
    return pd.concat(picked, ignore_index=True)


def build_matrix(sel: pd.DataFrame) -> pd.DataFrame:
    """转成 行=operator、列=模型、值=百分比的表。"""
    mat = sel.pivot_table(
        index="operator", columns="model_label", values=VALUE_COL, aggfunc="mean"
    )
    mat = mat.reindex(OP_ORDER)
    mat = mat[[spec["label"] for spec in MODEL_SPECS]]
    if mat.isna().any().any():
        missing = mat[mat.isna().any(axis=1)].index.tolist()
        sys.exit(f"[错误] 这些 operator 缺数据: {missing}")
    return mat


# =============================================================================
# 6. 画图
# =============================================================================
def plot(mat: pd.DataFrame, out_dir: str) -> None:
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "axes.unicode_minus": False,
    })

    fig, ax = plt.subplots(figsize=FIG_SIZE)

    n_models = len(MODEL_SPECS)
    x = np.arange(len(mat.index))
    total_width = n_models * BAR_WIDTH + (n_models - 1) * BAR_GAP
    offsets = np.linspace(-total_width / 2 + BAR_WIDTH / 2,
                          +total_width / 2 - BAR_WIDTH / 2,
                          n_models)

    for i, spec in enumerate(MODEL_SPECS):
        values = mat[spec["label"]].to_numpy(dtype=float)
        bars = ax.bar(
            x + offsets[i],
            values,
            width=BAR_WIDTH,
            color=spec["color"],
            edgecolor=EDGE_COLOR,
            linewidth=EDGE_WIDTH,
            label=spec["label"],
            zorder=3,
        )
        # 柱顶标数值（加 %，加粗）
        if ANNOTATE_VALUES:
            for rect, v in zip(bars, values):
                if v >= ANNOTATE_MIN_PCT:
                    txt = "100%" if v >= 99.95 else f"{v:.1f}%"
                    ax.annotate(
                        txt,
                        xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom",
                        fontsize=FS_VALUE,
                        fontweight="bold",      # ← 加粗
                        color="#404040",
                        rotation=90,
                        zorder=4,
                    )

    # ---- 坐标轴（刻度文字加粗）----
    ax.set_xticks(x)
    ax.set_xticklabels(
        [OP_LABELS[op] for op in mat.index],
        fontsize=FS_TICK, fontweight="bold",
    )
    ax.set_ylabel(
        Y_LABEL,
        fontsize=FS_AXIS_LABEL, fontweight="bold",
    )
    ax.set_ylim(*YLIM)
    ax.set_yticks(YTICKS)
    ax.set_yticklabels(
        [f"{int(t)}%" for t in YTICKS],
        fontsize=FS_TICK, fontweight="bold",
    )
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=3.5, width=0.9, pad=4)

    # ---- 网格与边框 ----
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=GRID_WIDTH, alpha=GRID_ALPHA, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(SPINE_WIDTH)
        ax.spines[side].set_color("black")

    # ---- 标题与图例（加粗）----
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, TOP_SPACE))
    fig.suptitle(
        TITLE_TEXT,
        fontsize=FS_TITLE,
        fontweight="bold",      # ← 加粗（本来就已是加粗，保留）
        y=0.995,
    )
    leg = fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.928),
        ncol=n_models,
        frameon=False,
        fontsize=FS_LEGEND,
        handlelength=1.6,
        columnspacing=2.2,
        handletextpad=0.6,
    )
    # 图例文字加粗
    for text in leg.get_texts():
        text.set_fontweight("bold")

    # ---- 保存 ----
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, "activation_sign_observed_grouped")
    fig.savefig(stem + ".png", dpi=SAVE_DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(stem + ".pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[输出] {stem}.png / .pdf")


# =============================================================================
# 7. 主流程
# =============================================================================
def main() -> None:
    df = load_all_summaries(RESULTS_ROOT)
    sel = select_three_models(df)
    mat = build_matrix(sel)

    out_csv = os.path.join(OUT_DIR, "activation_sign_observed_grouped.csv")
    mat.round(4).to_csv(out_csv, encoding="utf-8-sig")
    print(mat.round(2).to_string())
    print(f"[输出] {out_csv}")

    plot(mat, OUT_DIR)
    print("[完成] ", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()