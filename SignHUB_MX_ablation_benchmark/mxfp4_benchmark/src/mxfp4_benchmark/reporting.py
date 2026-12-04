from __future__ import annotations

from pathlib import Path

import pandas as pd

from .glue import PRIMARY_METRIC


def summarize_results(input_root: str | Path, output_csv: str | Path) -> pd.DataFrame:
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

    # Match each scheme to the baseline from the same evaluation and split.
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
            on=group_columns,
            how="left",
            validate="many_to_one",
        )

    frame["absolute_drop_vs_fp32"] = frame["fp32_primary_score"] - frame["primary_score"]
    frame["relative_drop_vs_fp32"] = frame["absolute_drop_vs_fp32"] / frame[
        "fp32_primary_score"
    ].abs().clip(lower=1e-12)
    frame["delta_vs_mxfp4_pp"] = 100 * (frame["primary_score"] - frame["mxfp4_primary_score"])
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return frame
