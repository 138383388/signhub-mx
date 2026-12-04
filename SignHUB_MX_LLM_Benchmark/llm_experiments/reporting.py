from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .protocol import HUB_METHOD_GROUP_SIZES, METHODS, PRIMARY_METRICS, TASK_LABELS, TRACKS, hub_configuration


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}-", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, obj: Any) -> None:
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def method_label(method: str, track: str) -> str:
    if method == "fp16":
        return "FP16 (W16A16)" if track == "weight-only" else "FP16 weights (W16A4)"
    return METHODS[method]


def _baseline_change(score: float, baseline: float | None, *, is_ppl: bool) -> float | None:
    if baseline is None:
        return None
    if is_ppl:
        return 100 * (score / baseline - 1)
    return 100 * (score - baseline)


def write_hub_sweep(output: Path, rows: list[dict[str, Any]]) -> None:
    task_columns = {
        "wikitext2": "wikitext2_ppl",
        "c4": "c4_ppl",
        "hellaswag": "hellaswag_acc_norm",
        "arc_challenge": "arc_challenge_acc_norm",
        "arc_easy": "arc_easy_acc_norm",
        "gsm8k": "gsm8k_exact_match",
    }
    columns = [
        "model", "run_id", "track", "hub_group_size", "scale_block_size",
        "equivalent_weight_bits", *task_columns.values(),
    ]
    cohorts = {}
    for row in rows:
        if row["method"] not in HUB_METHOD_GROUP_SIZES:
            continue
        key = row["model"], row["run_id"], row["track"], row["method"]
        if key not in cohorts:
            settings = hub_configuration(row["method"])
            cohorts[key] = {
                "model": row["model"], "run_id": row["run_id"], "track": row["track"],
                **{name: settings[name] for name in (
                    "hub_group_size", "scale_block_size", "equivalent_weight_bits"
                )},
            }
        cohorts[key][task_columns[row["task"]]] = row["metrics"][row["primary_metric"]]
    if cohorts:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=columns)
        writer.writeheader()
        writer.writerows(cohorts.values())
        write_text(output / "hub_group_sweep.csv", buffer.getvalue())


def summarize(output: Path) -> int:
    cases = sorted((output / "runs").glob("*/*/*/*.json"))
    if not cases:
        raise FileNotFoundError(f"No completed evaluation cases under {output / 'runs'}")
    rows = [read_json(path) for path in cases]
    rows.sort(key=lambda row: (
        row["model"], row["run_id"], row["track"],
        list(METHODS).index(row["method"]), list(PRIMARY_METRICS).index(row["task"]),
    ))
    values = {
        (row["run_id"], row["track"], row["task"], row["method"]):
        row["metrics"][row["primary_metric"]]
        for row in rows
    }

    report = [
        "# SignHUB-MX LLM 评测",
        "",
        "PPL 保留原始量纲。下游任务分数按百分数显示。",
        "",
    ]
    if any(row["method"] in HUB_METHOD_GROUP_SIZES for row in rows):
        report.extend([
            "HUB-only 消融按每 K 个权重选择标准 E2M1 或 E2M1-HUB，外层尺度块固定 32，倍率为 1×。",
            "K 为 4、8、16、32，对应的理论等效权重位宽分别为 4.5、4.375、4.3125、4.28125 bit/element。",
            "HellaSwag/ARC 的 CSV 分数采用 0–1，GSM8K 使用 flexible-extract Exact Match。",
            "",
        ])
    write_hub_sweep(output, rows)
    for track, activation in TRACKS.items():
        track_rows = [row for row in rows if row["track"] == track]
        if not track_rows:
            continue

        buffer = io.StringIO()
        columns = [
            "model", "run_id", "track", "method", "method_label", "precision", "weight_format",
            "activation_format", "task", "primary_metric", "score", "n_eval",
            "ppl", "mean_nll", "acc", "acc_norm", "exact_match_strict", "exact_match_flexible",
            "change_unit", "change_vs_reference", "change_vs_mxfp4",
            "change_vs_nvfp4", "change_vs_m2xfp",
            "hub_group_size", "scale_block_size", "scale_multiplier",
            "weight_grid_selection", "metadata_bits_per_group", "equivalent_weight_bits",
        ]
        writer = csv.DictWriter(buffer, fieldnames=columns)
        writer.writeheader()
        for row in track_rows:
            metrics = row["metrics"]
            score = metrics[row["primary_metric"]]
            group = row["run_id"], track, row["task"]
            is_ppl = row["primary_metric"] == "ppl"
            writer.writerow({
                **{key: row[key] for key in columns if key in row},
                **{key: value for key, value in hub_configuration(row["method"]).items() if key in columns},
                "method_label": method_label(row["method"], track),
                "score": score,
                "ppl": metrics.get("ppl"),
                "mean_nll": metrics.get("mean_nll"),
                "acc": metrics.get("acc,none"),
                "acc_norm": metrics.get("acc_norm,none"),
                "exact_match_strict": metrics.get("exact_match,strict-match"),
                "exact_match_flexible": metrics.get("exact_match,flexible-extract"),
                "change_unit": "relative_percent" if is_ppl else "percentage_points",
                "change_vs_reference": _baseline_change(
                    score, values.get((*group, "fp16")), is_ppl=is_ppl
                ),
                **{
                    f"change_vs_{baseline}": _baseline_change(
                        score, values.get((*group, baseline)), is_ppl=is_ppl
                    )
                    for baseline in ("mxfp4", "nvfp4", "m2xfp")
                },
            })
        write_text(output / f"{track}.csv", buffer.getvalue())

        report.extend([f"## {track} · {activation} 激活", ""])
        cohorts = dict.fromkeys((row["model"], row["run_id"]) for row in track_rows)
        for model, run_id in cohorts:
            report.extend([
                f"### {model} · {run_id[:12]}", "",
                "| 方法 | " + " | ".join(TASK_LABELS.values()) + " |",
                "|---" + "|---:" * len(TASK_LABELS) + "|",
            ])
            for method in METHODS:
                scores = [values.get((run_id, track, task, method)) for task in TASK_LABELS]
                if all(score is None for score in scores):
                    continue
                cells = [
                    "—" if score is None else f"{score:.4f}" if task in ("wikitext2", "c4")
                    else f"{100 * score:.2f}%"
                    for task, score in zip(TASK_LABELS, scores)
                ]
                report.append(f"| {method_label(method, track)} | " + " | ".join(cells) + " |")
            report.append("")

            comparisons = []
            for proposed in (
                "signhub",
                "signhub-hub-only",
                "signhub-scale-only",
            ):
                baselines = ["fp16", "mxfp4", "nvfp4", "m2xfp"]
                if proposed != "signhub":
                    baselines.append("signhub")
                blocks = []
                for baseline in baselines:
                    cells = []
                    for task in TASK_LABELS:
                        proposed_value = values.get((run_id, track, task, proposed))
                        reference = values.get((run_id, track, task, baseline))
                        if proposed_value is None or reference is None:
                            cells.append("—")
                        else:
                            is_ppl = PRIMARY_METRICS[task] == "ppl"
                            change = _baseline_change(proposed_value, reference, is_ppl=is_ppl)
                            cells.append(f"{change:+.2f}{'%' if is_ppl else ' pp'}")
                    if any(cell != "—" for cell in cells):
                        blocks.append(
                            f"| {method_label(baseline, track)} | " + " | ".join(cells) + " |"
                        )
                if blocks:
                    comparisons.append((METHODS[proposed], blocks))
            for title, blocks in comparisons:
                report.extend([
                    f"{title} 相对各基线的差值", "",
                    "| 基线 | " + " | ".join(TASK_LABELS.values()) + " |",
                    "|---" + "|---:" * len(TASK_LABELS) + "|",
                    *blocks, "",
                ])

    write_text(output / "report.md", "\n".join(report) + "\n")
    return len(rows)
