from __future__ import annotations

from pathlib import Path

import pandas as pd

from .glue import PRIMARY_METRIC
from .method_catalog import METHOD_LABELS
from .scheme_registry import FULL_ABLATION_SCHEMES


def summarize_results(
    input_root: str | Path, output_csv: str | Path,
    *, wide_output: str | Path | None = None,
) -> pd.DataFrame:
    root = Path(input_root)
    files = sorted(set(root.rglob("*__results.csv")) | set(root.rglob("*__imagenet_results.csv")))
    if not files:
        raise FileNotFoundError(f"No GLUE or vision result CSVs found under {root}")
    frames = [pd.read_csv(path).assign(source_file=str(path)) for path in files]
    frame = pd.concat(frames, ignore_index=True, sort=False)

    def primary_metric(row: pd.Series) -> str:
        if pd.notna(row.get("task")):
            if row["task"] == "stsb" and pd.notna(row.get("combined_score")):
                return "combined_score"
            return PRIMARY_METRIC[str(row["task"])]
        return "top1" if row.get("dataset") == "imagenet-1k-val" else "accuracy"

    frame["primary_metric"] = frame.apply(primary_metric, axis=1)
    frame["primary_score"] = [
        row[metric] for (_, row), metric in zip(frame.iterrows(), frame["primary_metric"])
    ]

    # Never pair baselines from different model checkpoints / data splits.
    group_columns = ["source_file"]
    if "split" in frame:
        group_columns.append("split")
    for scheme, column in (
        ("fp32", "fp32_primary_score"),
        ("mxfp4-w4a4", "mxfp4_primary_score"),
    ):
        baseline = frame.loc[frame["scheme"] == scheme, [*group_columns, "primary_score"]]
        frame = frame.merge(
            baseline.rename(columns={"primary_score": column}),
            on=group_columns, how="left", validate="many_to_one",
        )

    frame["absolute_drop_vs_fp32"] = frame["fp32_primary_score"] - frame["primary_score"]
    frame["relative_drop_vs_fp32"] = frame["absolute_drop_vs_fp32"] / frame[
        "fp32_primary_score"
    ].abs().clip(lower=1e-12)
    # Multiply score differences by 100; for correlation/MCC, this denotes
    # 100x correlation-score difference rather than literal percentage points.
    frame["delta_vs_mxfp4_pp"] = 100 * (frame["primary_score"] - frame["mxfp4_primary_score"])
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)

    # A wide, manuscript-friendly matrix: one row per (model,task,split,checkpoint).
    # Source file is the primary join key; this never merges models that happen
    # to have the same task name. A separate long CSV preserves all raw scores.
    index_cols = ["source_file", "primary_metric"]
    for col in ("checkpoint", "model", "task", "dataset", "split"):
        if col in frame.columns:
            index_cols.append(col)
    wide = _safe_wide_pivot(frame, index_cols)
    wide = wide.rename(columns=METHOD_LABELS)
    display_order = [METHOD_LABELS[n] for n in FULL_ABLATION_SCHEMES if METHOD_LABELS[n] in wide.columns]
    metadata = [col for col in wide.columns if col not in display_order]
    wide = wide[[*metadata, *display_order]]
    # Extra normalized score drops useful for paper plotting and diagnostics.
    if "FP32" in wide.columns:
        for name in display_order:
            if name != "FP32":
                wide[f"drop_vs_FP32__{name}"] = 100 * (wide["FP32"] - wide[name])
    wide_path = Path(wide_output) if wide_output else output.with_name(output.stem + "_wide.csv")
    wide_path.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(wide_path, index=False)
    return frame


def _safe_wide_pivot(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Pivot rows with mixed GLUE/CIFAR/ImageNet metadata and NaNs."""
    key = ["source_file", "primary_metric"]
    if "split" in frame.columns:
        key.append("split")
    # pandas pivot_table drops any row whose index contains NaN. Create a
    # small metadata lookup separately and join via a temporary numeric key.
    group = frame[key].fillna("")
    signatures = list(map(tuple, group.itertuples(index=False, name=None)))
    unique_keys = list(dict.fromkeys(signatures))
    key_lookup = {key: i for i, key in enumerate(unique_keys)}
    frame2 = frame.copy()
    frame2["_group_id"] = [key_lookup[k] for k in signatures]
    wide = frame2.pivot(index="_group_id", columns="scheme", values="primary_score")
    base = frame2.groupby("_group_id", sort=True).first()
    info_cols = [col for col in columns if col not in key]
    info_cols += [col for col in ("eval_samples", "eval_batch_size", "max_length")
                  if col in frame2.columns and col not in info_cols]
    result = base[info_cols].copy()
    # Preserve source/split even when source GLUE and ImageNet files are mixed.
    for ix, name in enumerate(key):
        result[name] = [key_tuple[ix] for key_tuple in unique_keys]
    result = result.join(wide)
    return result.reset_index(drop=True)
