#!/usr/bin/env python3
"""Measure same-sign 8-element groups in BERT, ViT, and DeiT encoder weights."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import torch
import transformers
from transformers import AutoModel

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


GROUP_SIZE = 8
OPERATORS = {
    "q": "Q",
    "k": "K",
    "softmax": "Softmax",
    "v": "V",
    "attn_context": "Attn.\ncontext",
    "attn_output": "Attn.\noutput",
    "ffn_up": "FFN\nup",
    "gelu": "GELU",
    "ffn_down": "FFN\ndown",
    "residual_1": "Residual\n1",
    "residual_2": "Residual\n2",
    "layernorm_1": "Layer\nNorm 1",
    "layernorm_2": "Layer\nNorm 2",
}
LINEAR_MODULES = {
    "attn_output": "attention.output.dense",
    "ffn_up": "intermediate.dense",
    "ffn_down": "output.dense",
}
LINEAR_OPERATORS = ("q", "k", "v", *LINEAR_MODULES)
NO_PARAMETER = {
    "softmax": "Softmax has no learned weight",
    "attn_context": "P x V uses two activations and has no learned weight",
    "gelu": "GELU has no learned weight",
    "residual_1": "Residual addition has no learned weight",
    "residual_2": "Residual addition has no learned weight",
}


@dataclass(frozen=True)
class Workload:
    title: str
    architecture: str
    checkpoint: str
    revision: str


WORKLOADS = {
    "bert-sst2": Workload(
        "BERT-base / SST-2", "bert", "textattack/bert-base-uncased-SST-2",
        "95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2",
    ),
    "bert-qnli": Workload(
        "BERT-base / QNLI", "bert", "textattack/bert-base-uncased-QNLI",
        "a63ef5bad18761ededbc04fb8e0f0a2729b1508d",
    ),
    "vit": Workload(
        "ViT-base", "vit", "google/vit-base-patch16-224",
        "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3",
    ),
    "deit": Workload(
        "DeiT-base (distilled)", "deit", "facebook/deit-base-distilled-patch16-224",
        "a0fc9b37fdb63c112e76104f669208784ecfe4ea",
    ),
}


def iid_probability(groups: int, positive: int, negative: int) -> float:
    """Expected agreement when signs are independent with these marginals."""
    elements = GROUP_SIZE * groups
    p_pos_or_zero = (elements - negative) / elements
    p_neg_or_zero = (elements - positive) / elements
    p_zero = (elements - positive - negative) / elements
    return min(1.0, p_pos_or_zero**GROUP_SIZE + p_neg_or_zero**GROUP_SIZE - p_zero**GROUP_SIZE)


@dataclass
class SignCounts:
    groups: int = 0
    positive_groups: int = 0
    negative_groups: int = 0
    all_zero_groups: int = 0
    positive_values: int = 0
    negative_values: int = 0
    nonfinite_groups: int = 0
    tail_values: int = 0
    tensors: int = 0
    tensors_with_groups: int = 0
    iid_expected_groups: float = 0.0

    def add(self, other: SignCounts) -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def metrics(self) -> dict:
        groups = self.groups
        same = self.positive_groups + self.negative_groups + self.all_zero_groups
        elements = GROUP_SIZE * groups
        zero = elements - self.positive_values - self.negative_values
        observed = 100 * same / groups if groups else None
        baseline = 100 * self.iid_expected_groups / groups if groups else None
        return {
            "n_tensors": self.tensors,
            "n_tensors_with_groups": self.tensors_with_groups,
            "n_groups": groups,
            "n_same_sign_groups": same,
            "n_positive_or_zero_groups": self.positive_groups,
            "n_negative_or_zero_groups": self.negative_groups,
            "n_all_zero_groups": self.all_zero_groups,
            "n_mixed_sign_groups": groups - same,
            "n_nonfinite_groups_excluded": self.nonfinite_groups,
            "n_tail_values_excluded": self.tail_values,
            "n_positive_values": self.positive_values,
            "n_negative_values": self.negative_values,
            "n_zero_values": zero,
            "positive_pct": 100 * self.positive_values / elements if elements else None,
            "negative_pct": 100 * self.negative_values / elements if elements else None,
            "zero_pct": 100 * zero / elements if elements else None,
            "observed_same_sign_pct": observed,
            "matched_iid_same_sign_pct": baseline,
            "excess_pp": observed - baseline if groups else None,
        }


def count_tensor(tensor: torch.Tensor, axis: int) -> SignCounts:
    """Group along one axis while keeping each row and tensor boundary."""
    values = tensor.detach().movedim(axis, -1).cpu()
    if values.dtype != torch.float64:
        values = values.float()
    width = values.shape[-1]
    aligned = width - width % GROUP_SIZE
    groups = values.numpy()[..., :aligned].reshape(-1, GROUP_SIZE)

    finite = np.isfinite(groups).all(axis=1)
    included = groups[finite] if not finite.all() else groups
    positive = included > 0
    negative = included < 0
    has_positive = positive.any(axis=1)
    has_negative = negative.any(axis=1)
    result = SignCounts(
        groups=len(included),
        positive_groups=int(np.count_nonzero(has_positive & ~has_negative)),
        negative_groups=int(np.count_nonzero(has_negative & ~has_positive)),
        all_zero_groups=int(np.count_nonzero(~has_positive & ~has_negative)),
        positive_values=int(np.count_nonzero(positive)),
        negative_values=int(np.count_nonzero(negative)),
        nonfinite_groups=len(groups) - len(included),
        tail_values=int(np.prod(values.shape[:-1], dtype=np.int64)) * (width - aligned),
        tensors=1,
        tensors_with_groups=int(len(included) > 0),
    )
    if result.groups:
        result.iid_expected_groups = result.groups * iid_probability(
            result.groups, result.positive_values, result.negative_values
        )
    return result


def layer_modules(architecture: str) -> dict[str, str]:
    if architecture == "bert":
        attention = "attention.self"
        norm1, norm2 = "attention.output.LayerNorm", "output.LayerNorm"
    else:
        attention = "attention.attention"
        norm1, norm2 = "layernorm_before", "layernorm_after"
    return {
        "q": f"{attention}.query",
        "k": f"{attention}.key",
        "v": f"{attention}.value",
        **LINEAR_MODULES,
        "layernorm_1": norm1,
        "layernorm_2": norm2,
    }


def group_axis(operator: str, parameter: str, linear_axis: str) -> tuple[int, str]:
    if operator.startswith("layernorm_") or parameter == "bias":
        return -1, "channel"
    if linear_axis == "input":
        return -1, "input_channel"
    return 0, "output_channel"


def make_row(identifiers, operator, parameter, axis_label, counts: SignCounts, reason=None):
    if reason is not None:
        status = "no_parameter"
    elif not counts.groups:
        status, reason = "no_valid_groups", "No complete finite 8-element groups"
    else:
        status = "ok"
    return {
        **identifiers,
        "operator": operator,
        "parameter": parameter,
        "group_axis": axis_label,
        "status": status,
        "reason": reason,
        **counts.metrics(),
    }


def profile_model(key: str, args):
    workload = WORKLOADS[key]
    checkpoint = getattr(args, key.replace("-", "_") + "_checkpoint")
    revision = workload.revision if checkpoint == workload.checkpoint else None
    print(f"{workload.title} | {checkpoint}", flush=True)
    model, loading = AutoModel.from_pretrained(
        checkpoint, revision=revision, torch_dtype="auto", add_pooling_layer=False,
        output_loading_info=True, local_files_only=args.local_files_only,
    )
    if model.config.model_type != workload.architecture or getattr(model.config, "is_decoder", False):
        raise ValueError(f"{key} requires a {workload.architecture} encoder checkpoint.")

    missing_keys = set(loading["missing_keys"])
    modules = layer_modules(workload.architecture)
    parameters = ("weight", "bias") if args.include_bias else ("weight",)
    totals = {(operator, parameter): SignCounts() for operator in OPERATORS for parameter in parameters}
    reasons = {(operator, parameter): reason for operator, reason in NO_PARAMETER.items()
               for parameter in parameters}
    base = {"workload": key, "title": workload.title, "checkpoint": checkpoint}
    details = []

    for layer_id, layer in enumerate(model.encoder.layer):
        for operator in OPERATORS:
            module_path = modules.get(operator)
            module = layer.get_submodule(module_path) if module_path is not None else None
            for parameter in parameters:
                stat_key = (operator, parameter)
                tensor = getattr(module, parameter, None)
                path = f"encoder.layer.{layer_id}.{module_path}.{parameter}" if module is not None else None
                if tensor is None:
                    counts = SignCounts()
                    reason = NO_PARAMETER.get(operator, f"Module has no {parameter} parameter")
                    axis_label = None
                else:
                    if path in missing_keys or f"{model.base_model_prefix}.{path}" in missing_keys:
                        raise ValueError(f"{checkpoint} did not supply the profiled parameter {path}.")
                    if not tensor.is_floating_point():
                        raise ValueError(f"{path} requires floating-point checkpoint weights.")
                    axis, axis_label = group_axis(operator, parameter, args.linear_axis)
                    counts = count_tensor(tensor, axis)
                    reason = None
                identifiers = {
                    **base, "layer": layer_id, "parameter_path": path if tensor is not None else None,
                    "shape": "x".join(map(str, tensor.shape)) if tensor is not None else None,
                    "dtype": str(tensor.dtype) if tensor is not None else None,
                }
                details.append(make_row(identifiers, operator, parameter, axis_label, counts, reason))
                totals[stat_key].add(counts)
                if reason is not None:
                    reasons[stat_key] = reason

    summary = []
    for (operator, parameter), counts in totals.items():
        axis_label = group_axis(operator, parameter, args.linear_axis)[1] if counts.tensors else None
        reason = reasons.get((operator, parameter)) if not counts.tensors else None
        summary.append(make_row(base, operator, parameter, axis_label, counts, reason))

    metadata = {
        **base,
        "checkpoint_revision": getattr(model.config, "_commit_hash", None) or revision,
        "architecture": workload.architecture,
        "n_encoder_layers": len(model.encoder.layer),
    }
    print(f"  Profiled {metadata['n_encoder_layers']} encoder layers", flush=True)
    return summary, details, metadata


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_figure(
    out_dir: Path, summary: list[dict], runs: list[dict], parameter: str, *, linear_only: bool = False,
) -> None:
    operators = LINEAR_OPERATORS if linear_only else tuple(OPERATORS)
    n_cols = min(2, len(runs))
    n_rows = (len(runs) + n_cols - 1) // n_cols
    width, height = 8.8 * n_cols, 3.35 * n_rows + 1.3
    figure, grid = plt.subplots(n_rows, n_cols, figsize=(width, height), squeeze=False, sharex=True, sharey=True)
    figure.subplots_adjust(
        left=0.74 / width, right=1 - 0.15 / width, top=1 - 1.0 / height, bottom=0.54 / height,
        wspace=0.07, hspace=0.44,
    )
    x = np.arange(len(operators))
    bar = 0.35
    relevant = [row for row in summary if row["parameter"] == parameter and row["operator"] in operators]
    ymax = max(
        (row[field] for row in relevant for field in ("observed_same_sign_pct", "matched_iid_same_sign_pct")
         if row[field] is not None),
        default=0,
    )
    ymax = 105 if ymax > 90 else max(1.0, ymax * 1.18)

    axes = grid.ravel()
    for axis, run in zip(axes, runs):
        rows = [row for row in relevant if row["workload"] == run["workload"]]
        observed = np.array([row["observed_same_sign_pct"] for row in rows], dtype=float)
        baseline = np.array([row["matched_iid_same_sign_pct"] for row in rows], dtype=float)
        axis.bar(x - bar / 2, observed, width=bar, color="#176C75", label="Observed", zorder=3)
        axis.bar(x + bar / 2, baseline, width=bar, color="#D5843B", label="Matched IID", zorder=3)
        for position in x[np.isnan(observed)]:
            axis.text(position, ymax * 0.03, "N/A", ha="center", color="#58616B", fontsize=8)
        axis.set_title(run["title"], loc="left", fontsize=12, fontweight="bold")
        axis.set_xticks(x, [OPERATORS[operator] for operator in operators], fontsize=8.5)
        axis.tick_params(axis="x", length=0, labelbottom=True, pad=5)
        axis.set_xlim(-0.55, len(x) - 0.45)
        axis.set_ylim(0, ymax)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0 if ymax >= 10 else 1))
        axis.grid(axis="y", color="#DCE2E8", linewidth=0.75)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[len(runs):]:
        axis.set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    heading = "Weight" if parameter == "weight" else "Bias"
    title = f"{heading} Sign Distribution by Operator"
    if linear_only:
        title += " · Linear Layers"
    figure.suptitle(title, y=1 - 0.11 / height,
                    fontsize=16, fontweight="bold")
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.37 / height),
                  ncols=2, frameon=False)
    figure.supylabel("Same-sign 8-element groups", x=0.10 / width, fontsize=11)
    stem = f"{parameter}_sign_linear_detail" if linear_only else f"{parameter}_sign_by_operator"
    for extension in ("png", "pdf"):
        figure.savefig(out_dir / f"{stem}.{extension}", dpi=220)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    parser.add_argument("--linear-axis", choices=("input", "output"), default="input",
                        help="Group linear weights along input channels (GEMM reduction axis) or output channels.")
    parser.add_argument("--include-bias", action="store_true", help="Profile bias tensors as separate rows and figures.")
    parser.add_argument("--local-files-only", action="store_true", help="Use local or cached checkpoints only.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/weight_sign"))
    for key, workload in WORKLOADS.items():
        parser.add_argument(f"--{key}-checkpoint", default=workload.checkpoint,
                            help=f"Hugging Face model ID or local checkpoint directory. Default: {workload.checkpoint}.")
    args = parser.parse_args()
    if len(set(args.workloads)) != len(args.workloads):
        parser.error("--workloads must list each workload at most once.")
    return args


def main():
    args = parse_args()
    summary, details, runs = [], [], []
    for key in args.workloads:
        operator_rows, tensor_rows, metadata = profile_model(key, args)
        summary.extend(operator_rows)
        details.extend(tensor_rows)
        runs.append(metadata)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "weight_sign_summary.csv", summary)
    write_csv(args.out_dir / "weight_sign_by_layer.csv", details)
    draw_figure(args.out_dir, summary, runs, "weight")
    draw_figure(args.out_dir, summary, runs, "weight", linear_only=True)
    if args.include_bias:
        draw_figure(args.out_dir, summary, runs, "bias")
    metadata = {
        "group_size": GROUP_SIZE,
        "zero_policy": "positive_or_negative_compatible",
        "matched_iid_scope": "per_weight_or_bias_tensor",
        "linear_axis": args.linear_axis,
        "include_bias": args.include_bias,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "workloads": runs,
    }
    (args.out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
