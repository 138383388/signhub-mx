"""SignHUB K subgroup sweep on already fine-tuned BERT/ViT/BEiT checkpoints.

K is the subgroup length, NOT the MXFP4 scale block (always 32 elements).
No calibration, fine-tuning, model quality metrics, or pruning are invented.
The original HF/GLUE/vision eval implementations are invoked unchanged aside
from the K parameter forwarded into the existing SignHUB quantizers.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .glue import GLUEEvalConfig, evaluate_glue
from .method_catalog import METHOD_LABELS
from .scheme_registry import SCHEME_DEFINITIONS
from .utils import slugify_model_id
from .vision import VisionEvalConfig, evaluate_vision
from .vision_imagenet import ImageNetEvalConfig, evaluate_imagenet

# ★ 用户指定 11 项。严格使用上一版工程的方案名称，不重新定义量化误差或舍入方式。
K_SWEEP_METHODS: list[str] = [
    "ablation-a-sign-reuse",       # Abl:A-SignReuse
    "ablation-a-top1",             # Abl:A-Top1
    "ablation-a-hub",              # Abl:A-Hub (elementwise; K invariant)
    "ablation-a-sign-reuse-top1",  # Abl:A-SR+Top1
    "ablation-w-hub",              # Abl:W-Hub
    "ablation-w-scale",            # Abl:W-Scale
    "ablation-w-hub-scale",        # Abl:W-Hub+Scale
    "ablation-w4a4-no-act-hub",    # W4A4(no act-Hub)
    "signhub-w-only",              # SignHUB W-only (W4A32)
    "signhub-a-only",              # SignHUB A-only (W32A4)
    "signhub-w4a4-full",          # SignHUB W4A4
]
BASELINES = ["fp32", "mxfp4-w4a4"]

# 便于论文画图的三个小组，每个图不超过 4 条曲线。
PLOT_SECTIONS = {
    "activation_ablation": K_SWEEP_METHODS[0:4],
    "weight_ablation": K_SWEEP_METHODS[4:7],
    "signhub_combinations": K_SWEEP_METHODS[7:11],
}


def _as_local_checkpoint(value: str, *, name: str) -> str:
    """Keep local-only default: never use an unfine-tuned model by accident."""
    p = Path(value).expanduser().resolve()
    if not p.is_dir() or not (p / "config.json").is_file():
        raise FileNotFoundError(
            f"{name}: checkpoint 必须是微调完成、含 config.json 的本地目录：{p}\n"
            "请先运行原工程 glue-train / vision-train，或填写现有的微调 checkpoint 路径。"
        )
    return str(p)


def _validate_config(config: dict[str, Any], *, only_models: list[str] | None) -> tuple[list[dict[str, Any]], list[int], list[str]]:
    entries = config.get("models")
    if not isinstance(entries, list) or not entries:
        raise ValueError("config.models 必须是非空列表")
    names = [entry.get("name", "") for entry in entries]
    if len(names) != len(set(names)) or any(not re.fullmatch(r"[\w. -]+", x, flags=re.UNICODE) for x in names):
        raise ValueError("模型 name 必须唯一，仅使用中英文、数字、空格、下划线、句点或连字符")
    if only_models:
        missing = sorted(set(only_models) - set(names))
        if missing:
            raise ValueError(f"--only 名称不在 JSON 中：{missing}")
        entries = [x for x in entries if x["name"] in only_models]
    ks = config.get("K_values", [4, 8, 16, 32])
    if not isinstance(ks, list) or not ks or any(type(k) is not int or k not in (4, 8, 16, 32) for k in ks):
        raise ValueError("K_values 必须是 [4,8,16,32] 的非空子集")
    if len(set(ks)) != len(ks):
        raise ValueError("K_values 不能重复")
    ks = sorted(ks)
    methods = config.get("methods", K_SWEEP_METHODS)
    if not isinstance(methods, list) or not methods or len(set(methods)) != len(methods):
        raise ValueError("methods 必须是非空且不重复的列表")
    invalid = [m for m in methods if m not in K_SWEEP_METHODS or m not in SCHEME_DEFINITIONS]
    if invalid:
        raise ValueError(f"不支持的 K 扫描方法：{invalid}")
    for entry in entries:
        kind = entry.get("kind")
        if kind not in {"glue", "vision", "imagenet"}:
            raise ValueError(f"{entry['name']}：kind 只能是 glue / vision / imagenet")
        if kind == "glue" and not entry.get("task"):
            raise ValueError(f"{entry['name']} 缺少 task，如 sst2 或 qnli")
        if kind == "vision" and not entry.get("dataset"):
            raise ValueError(f"{entry['name']} 缺少 dataset，如 cifar10")
        if kind == "imagenet" and not entry.get("data_dir"):
            raise ValueError(f"{entry['name']} 缺少 ImageNet 文件夹 data_dir")
        if not isinstance(entry.get("checkpoint"), str) or not entry["checkpoint"].strip():
            raise ValueError(f"{entry['name']} 缺少 checkpoint（必须是微调好的本地模型）")
    return entries, ks, methods


def _run_one(entry: dict[str, Any], *, k: int, schemes: list[str], dest: Path,
             defaults: dict[str, Any], resume: bool) -> pd.DataFrame:
    name, kind = entry["name"], entry["kind"]
    checkpoint = _as_local_checkpoint(entry["checkpoint"], name=name)
    batch = int(entry.get("eval_batch_size", defaults.get("eval_batch_size", 16)))
    if batch <= 0:
        raise ValueError("eval_batch_size 必须 >0")
    max_samples = entry.get("max_eval_samples", defaults.get("max_eval_samples"))
    seed = int(entry.get("seed", defaults.get("seed", 42)))
    quantize_device = str(entry.get("device", defaults.get("device", "auto")))
    include = entry.get("include_patterns")
    exclude = entry.get("exclude_patterns")
    collect = bool(defaults.get("collect_stats", False))

    if kind == "glue":
        return evaluate_glue(GLUEEvalConfig(
            checkpoint=checkpoint,
            task=entry["task"], schemes=schemes,
            output_dir=str(dest), eval_batch_size=batch,
            max_length=int(entry.get("max_length", 128)),
            max_eval_samples=max_samples, collect_stats=collect, seed=seed,
            include_patterns=include, exclude_patterns=exclude,
            quantize_device=quantize_device, resume=resume,
            subgroup_size=k,
        ))
    if kind == "vision":
        return evaluate_vision(VisionEvalConfig(
            checkpoint=checkpoint,
            dataset_name=entry["dataset"], schemes=schemes,
            data_dir=entry.get("data_dir"), output_dir=str(dest),
            eval_batch_size=batch, max_eval_samples=max_samples,
            collect_stats=collect, seed=seed,
            include_patterns=include, exclude_patterns=exclude,
            quantize_device=quantize_device, resume=resume,
            subgroup_size=k,
        ))

    # ImageNet: use explicit local Hugging Face checkpoint; NEVER silently load
    # a remote BEiT/ViT model with a 22K-vs-1K classifier head mismatch.
    ckpt = Path(checkpoint)
    # A 22K-class BEiT head cannot be directly evaluated as ImageNet-1K Top-1.
    # Require the user's fine-tuned local checkpoint to have exactly 1000 logits.
    model_meta = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    output_classes = model_meta.get("num_labels")
    if output_classes is None and isinstance(model_meta.get("id2label"), dict):
        output_classes = len(model_meta["id2label"])
    if output_classes is None or int(output_classes) != 1000:
        raise ValueError(
            f"{name}: ImageNet-1K 必须加载 1000 类分类头。当前 config.json 的类别数={output_classes}；"
            "不要直接把 BEiT ImageNet-22K 模型当作 ImageNet-1K 已微调模型使用。"
        )
    if not any((ckpt / file).is_file() for file in ("preprocessor_config.json", "image_processor_config.json")):
        raise FileNotFoundError(
            f"{name}: ImageNet Hugging Face checkpoint 缺少 image processor 配置。"
            "请使用 save_pretrained 保存模型及 AutoImageProcessor。"
        )
    return evaluate_imagenet(ImageNetEvalConfig(
        model="hf:" + checkpoint,
        data_dir=entry["data_dir"], schemes=schemes,
        output_dir=str(dest), eval_batch_size=batch,
        num_workers=int(entry.get("num_workers", 4)),
        max_eval_samples=max_samples, collect_stats=collect, seed=seed,
        include_patterns=include, exclude_patterns=exclude,
        device=quantize_device, resume=resume, subgroup_size=k,
    ))


def _get_primary(row: pd.Series, *, kind: str, task: str | None) -> tuple[str, float]:
    if kind == "imagenet":
        metric = "top1"
    elif kind == "vision":
        metric = "accuracy"
    elif task == "cola":
        metric = "matthews_correlation"
    elif task == "stsb":
        metric = "combined_score"
    else:
        metric = "accuracy"
    if metric not in row or pd.isna(row[metric]):
        raise ValueError(f"缺少 {metric} 列，请检查数据或评测程序")
    return metric, float(row[metric])


def collect_summary(root: Path, entries: list[dict[str, Any]], ks: list[int],
                    methods: list[str], with_baselines: bool) -> pd.DataFrame:
    """Merge only planned output paths; unrelated old CSVs are not included."""
    frames = []
    first_k = ks[0]
    for entry in entries:
        for k in ks:
            folder = root / slugify_model_id(entry["name"]) / f"K{k}"
            kind = entry["kind"]
            if kind == "glue":
                result_path = folder / f"{entry['task']}__results.csv"
            elif kind == "vision":
                result_path = folder / f"{entry['dataset']}__results.csv"
            else:
                # Path derived from same model key passed to ImageNetEvalConfig.
                model_source = "hf:" + str(Path(entry["checkpoint"]).expanduser().resolve())
                result_path = folder / f"{slugify_model_id(model_source)}__imagenet_results.csv"
            if not result_path.is_file():
                continue
            sub = pd.read_csv(result_path)
            expected = set(methods) | (set(BASELINES) if with_baselines and k == first_k else set())
            sub = sub[sub["scheme"].isin(expected)].copy()
            if sub.empty:
                continue
            if "subgroup_size" not in sub or not sub["subgroup_size"].eq(k).all():
                raise ValueError(f"K 校验失败：{result_path}")
            sub["model_name"] = entry["name"]
            sub["runner_kind"] = kind
            sub["k"] = k
            sub["result_file"] = str(result_path)
            metrics = [_get_primary(row, kind=kind, task=entry.get("task")) for _,row in sub.iterrows()]
            sub["primary_metric"] = [m for m,score in metrics]
            sub["primary_score"] = [score for m,score in metrics]
            sub["score_pct"] = sub["primary_score"] * 100.0
            sub["method_label"] = sub["scheme"].map(METHOD_LABELS)
            if "split" not in sub:
                sub["split"] = "validation" if kind != "imagenet" else "val"
            sub["split"] = sub["split"].fillna("validation")
            sub["dataset_key"] = (
                entry["task"] if kind=="glue" else entry["dataset"] if kind=="vision" else "imagenet-1k-val"
            )
            frames.append(sub)
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True, sort=False)
    dupe_cols = ["model_name", "dataset_key", "split", "k", "scheme"]
    if frame.duplicated(dupe_cols).any():
        raise ValueError(f"重复实验结果：{frame.loc[frame.duplicated(dupe_cols, keep=False),dupe_cols].to_dict('records')}")
    return frame


def write_tables(frame: pd.DataFrame, root: Path, methods: list[str],
                 ks: list[int], with_baselines: bool) -> None:
    """Write long + wide + delta CSV. Stored scores are real evaluations only."""
    if frame.empty:
        return
    root.mkdir(parents=True, exist_ok=True)
    frame.sort_values(["model_name", "dataset_key", "split", "k", "scheme"]).to_csv(
        root / "k_sweep_long.csv", index=False, float_format="%.8f"
    )
    keys = ["model_name", "runner_kind", "dataset_key", "split", "primary_metric"]
    all_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    for group_id, chunk in frame.groupby(keys, dropna=False, sort=False):
        baseline = {}
        if with_baselines:
            for method in BASELINES:
                ref = chunk.loc[chunk["scheme"].eq(method)]
                if len(ref) > 1:
                    raise ValueError(f"同一模型出现多个 {method} 基准，请清理旧结果")
                if len(ref):
                    baseline[method] = float(ref.iloc[0]["score_pct"])
        for k in ks:
            selected = chunk.loc[chunk["k"].eq(k)]
            if selected.empty:
                continue
            row = dict(zip(keys,group_id))
            row["K"] = k
            row["SignHUB_bits_per_side"] = 4.25 + 2/k
            for method in BASELINES:
                if with_baselines:
                    row[METHOD_LABELS[method]] = baseline.get(method, np.nan)
            for method in methods:
                values = selected.loc[selected["scheme"].eq(method), "score_pct"]
                row[METHOD_LABELS[method]] = float(values.iloc[0]) if len(values) else np.nan
                if len(values):
                    dr = {**dict(zip(keys,group_id)), "K":k, "scheme":method,
                          "method_label":METHOD_LABELS[method], "score_pct":float(values.iloc[0]),
                          "FP32_score_pct":baseline.get("fp32",np.nan),
                          "MXFP4_score_pct":baseline.get("mxfp4-w4a4",np.nan)}
                    dr["delta_vs_FP32_points"] = dr["score_pct"] - dr["FP32_score_pct"]
                    dr["delta_vs_MXFP4_points"] = dr["score_pct"] - dr["MXFP4_score_pct"]
                    delta_rows.append(dr)
            all_rows.append(row)
    wide = pd.DataFrame(all_rows)
    if not wide.empty:
        columns = keys+["K","SignHUB_bits_per_side"]
        for meth in (BASELINES if with_baselines else []) + methods:
            columns.append(METHOD_LABELS[meth])
        wide = wide.reindex(columns=columns)
        wide.sort_values(keys+["K"]).to_csv(root/"k_sweep_wide.csv", index=False, float_format="%.6f")
    if delta_rows:
        pd.DataFrame(delta_rows).to_csv(root/"k_sweep_delta_vs_baselines.csv",index=False,float_format="%.6f")


def _plot_charts(frame: pd.DataFrame, root: Path, methods: list[str], ks: list[int],
                 with_baselines: bool) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] 未安装 matplotlib，CSV 已保存，跳过绘图。安装：pip install matplotlib")
        return
    if frame.empty:
        return
    out = root / "plots"
    out.mkdir(parents=True, exist_ok=True)
    for (name, dataset, split), chunk in frame.groupby(["model_name", "dataset_key", "split"], sort=False):
        short = slugify_model_id(name + "_" + str(dataset) + "_" + str(split))
        base = None
        if with_baselines:
            found = chunk.loc[chunk["scheme"].eq("fp32"), "score_pct"]
            base = float(found.iloc[0]) if len(found) else None
        for group, section in PLOT_SECTIONS.items():
            section = [m for m in section if m in methods]
            if not section:continue
            fig, ax = plt.subplots(figsize=(7.2,4.6))
            palette = ["#386D8B", "#C18445", "#538E80", "#956DA8"]
            all_y = []
            if base is not None:
                ax.axhline(base,ls="--",lw=1.2,c="#777777",label=f"FP32 ({base:.2f})",zorder=1)
                all_y.append(base)
            for i,method in enumerate(section):
                vals=[]
                for k in ks:
                    f = chunk.loc[chunk["k"].eq(k) & chunk["scheme"].eq(method),"score_pct"]
                    vals.append(float(f.iloc[0]) if len(f) else np.nan)
                y = np.asarray(vals,dtype=float)
                valid = y[np.isfinite(y)]
                all_y.extend(valid.tolist())
                if len(valid):
                    ax.plot(ks,y, marker=["o","s","D","^"][i], ms=6,lw=2,
                            color=palette[i],label=METHOD_LABELS[method],zorder=2)
            ax.set_xticks(ks)
            ax.set_xlabel("Subgroup size K (MX scale block = 32)", fontsize=10)
            ax.set_ylabel("Primary score (%)", fontsize=11)
            ax.set_title(f"{name} | {dataset} | {split}\n{group.replace('_',' ').title()}", fontsize=11)
            if all_y:
                lo,hi=min(all_y),max(all_y)
                pad=max(0.4, (hi-lo)*0.12)
                ax.set_ylim(max(-100,lo-pad),min(105,hi+pad))
            ax.grid(axis="y",alpha=0.18)
            ax.spines[["top","right"]].set_visible(False)
            ax.legend(loc="best",frameon=False,fontsize=8)
            fig.tight_layout()
            for suffix in (".png",".pdf"):
                fig.savefig(out/f"{short}__{group}{suffix}",dpi=220,bbox_inches="tight")
            plt.close(fig)


def run_from_config(path: str | Path, *, output_root: str | None = None,
                    resume: bool = False, dry_run: bool = False,
                    make_plots: bool = True, only_models: list[str] | None = None,
                    summarize_only: bool = False) -> None:
    config_path = Path(path).expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    entries, ks, methods = _validate_config(config, only_models=only_models)
    root = Path(output_root or config.get("output_root", "outputs/signhub_k_sweep")).expanduser().resolve()
    with_baselines = bool(config.get("with_baselines", True))
    steps = len(entries)*(len(ks)*len(methods)+(len(BASELINES) if with_baselines else 0))
    print(f"计划 {len(entries)} 个模型任务，K={ks}，11 种方案中选 {len(methods)} 种，"
          f"FP32/MXFP4 基线={'开' if with_baselines else '关'}，共 {steps} 个方法级评测。")
    for entry in entries:
        print(f"  {entry['name']}: {entry['kind']} | {entry['checkpoint']}")
    if dry_run:
        for k in ks:
            print(f"K={k}: " + ", ".join((["fp32","mxfp4-w4a4"] if k==ks[0] and with_baselines else [])+methods))
        return
    if summarize_only:
        frame = collect_summary(root,entries,ks,methods,with_baselines)
        if frame.empty:
            raise FileNotFoundError(f"{root} 中没有找到当前 JSON 指定的已完成评测 CSV")
        write_tables(frame,root,methods,ks,with_baselines)
        if make_plots:
            _plot_charts(frame,root,methods,ks,with_baselines)
        print(f"已重新汇总：{root / 'k_sweep_wide.csv'}（{len(frame)} 条实际测得的记录）")
        return
    root.mkdir(parents=True, exist_ok=True)
    (root/"run_manifest.json").write_text(json.dumps({
        "original_config":str(config_path), "K_values":ks,
        "methods":methods, "with_baselines":with_baselines,
        "models":entries,
        "definition":"MX E8M0 block=32; SignHUB subgroup size K=4/8/16/32. PTQ fake-quant of nn.Linear only."
    },ensure_ascii=False,indent=2),encoding="utf-8")
    for entry in entries:
        for k in ks:
            active = ((BASELINES if k==ks[0] and with_baselines else []) + methods)
            dest = root / slugify_model_id(entry["name"]) / f"K{k}"
            dest.mkdir(parents=True, exist_ok=True)
            print(f"\n{'='*65}\n{entry['name']} | K={k} | {len(active)} methods\n{'='*65}",flush=True)
            _run_one(entry,k=k,schemes=active,dest=dest,defaults=config,resume=resume)
            # Save a usable partial summary after each whole K even if interrupted later.
            frame = collect_summary(root,entries,ks,methods,with_baselines)
            write_tables(frame,root,methods,ks,with_baselines)
    frame = collect_summary(root,entries,ks,methods,with_baselines)
    write_tables(frame,root,methods,ks,with_baselines)
    if make_plots:
        _plot_charts(frame,root,methods,ks,with_baselines)
    print("\n完成：",root/"k_sweep_long.csv",root/"k_sweep_wide.csv",root/"k_sweep_delta_vs_baselines.csv")
