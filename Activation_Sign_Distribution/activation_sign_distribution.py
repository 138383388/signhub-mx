#!/usr/bin/env python3
"""Profile 8-element activation sign agreement in BERT, ViT, and DeiT."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass, field
from enum import IntEnum
from functools import partial
from pathlib import Path

import datasets
import matplotlib
import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


GROUP_SIZE = 8
OPERATOR_LABELS = {
    "q": "Q",
    "k": "K",
    "softmax": "Softmax",
    "v": "V",
    "v_pv": "V\n(PV axis)",
    "attn_context": "Attn.\ncontext",
    "attn_output": "Attn.\noutput",
    "ffn_act": "FFN\nGELU",
    "ffn_output": "FFN\noutput",
    "residual_1": "Residual\n1",
    "residual_2": "Residual\n2",
    "layernorm_1": "Layer\nNorm 1",
    "layernorm_2": "Layer\nNorm 2",
}
GROUP_AXES = {
    "q": "head_channel",
    "k": "head_channel",
    "v": "head_channel",
    "v_pv": "key_token",
    "softmax": "key_token",
    "attn_context": "head_channel",
}
GLUE_ID = "nyu-mll/glue"
GLUE_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
CIFAR_ID = "uoft-cs/cifar10"
CIFAR_REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Workload:
    label: str
    architecture: str
    checkpoint: str
    revision: str
    glue_task: str | None = None
    text_columns: tuple[str, ...] = ()


WORKLOADS = {
    "bert-sst2": Workload(
        "BERT-base", "bert", "textattack/bert-base-uncased-SST-2",
        "95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2", "sst2", ("sentence",),
    ),
    "bert-qnli": Workload(
        "BERT-base", "bert", "textattack/bert-base-uncased-QNLI",
        "a63ef5bad18761ededbc04fb8e0f0a2729b1508d", "qnli", ("question", "sentence"),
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


class Count(IntEnum):
    GROUPS = 0
    POSITIVE_GROUPS = 1
    NEGATIVE_GROUPS = 2
    ZERO_GROUPS = 3
    POSITIVE_VALUES = 4
    NEGATIVE_VALUES = 5
    NONFINITE_GROUPS = 6


def count_groups(
    tensor: torch.Tensor,
    row_mask: torch.Tensor | None = None,
    column_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Count signs per example, grouping the final axis without crossing rows."""
    batch_size = tensor.shape[0]
    groups_per_row = tensor.shape[-1] // GROUP_SIZE
    width = groups_per_row * GROUP_SIZE
    groups = tensor[..., :width].unflatten(-1, (groups_per_row, GROUP_SIZE))

    valid = torch.ones((), device=tensor.device, dtype=torch.bool)
    if row_mask is not None:
        valid = valid & row_mask.unsqueeze(-1)
    if column_mask is not None:
        valid_columns = column_mask[:, :width].reshape(batch_size, groups_per_row, GROUP_SIZE).all(-1)
        column_shape = (batch_size,) + (1,) * (tensor.ndim - 2) + (groups_per_row,)
        valid = valid & valid_columns.reshape(column_shape)

    finite = torch.isfinite(groups).all(-1)
    included = valid & finite
    num_pos = (groups > 0).sum(-1, dtype=torch.int32)
    num_neg = (groups < 0).sum(-1, dtype=torch.int32)
    has_pos = num_pos > 0
    has_neg = num_neg > 0
    row_dims = tuple(range(1, tensor.ndim))

    counts = (
        included,
        included & has_pos & ~has_neg,
        included & has_neg & ~has_pos,
        included & ~has_pos & ~has_neg,
        num_pos * included,
        num_neg * included,
        valid & ~finite,
    )
    return torch.stack([item.sum(dim=row_dims, dtype=torch.int64) for item in counts], dim=-1)


def iid_rate(n_groups, n_pos, n_neg):
    """Expected same-sign rate under independent draws of +, -, and zero."""
    n_values = GROUP_SIZE * n_groups
    p_pos = n_pos / n_values
    p_neg = n_neg / n_values
    p_zero = (n_values - n_pos - n_neg) / n_values
    return np.clip((1 - p_neg)**GROUP_SIZE + (1 - p_pos)**GROUP_SIZE - p_zero**GROUP_SIZE, 0, 1)


@dataclass
class Totals:
    counts: np.ndarray = field(default_factory=lambda: np.zeros(len(Count), dtype=np.int64))
    iid_expected_groups: float = 0.0
    tensor_instances: int = 0

    def add_batch(self, batch: np.ndarray) -> None:
        self.counts += batch.sum(axis=0)
        valid = batch[batch[:, Count.GROUPS] > 0]
        n_groups = valid[:, Count.GROUPS]
        self.iid_expected_groups += float(np.dot(
            n_groups, iid_rate(n_groups, valid[:, Count.POSITIVE_VALUES], valid[:, Count.NEGATIVE_VALUES])
        ))
        self.tensor_instances += len(valid)

    def add_totals(self, other: Totals) -> None:
        self.counts += other.counts
        self.iid_expected_groups += other.iid_expected_groups
        self.tensor_instances += other.tensor_instances

    def metrics(self) -> dict:
        groups, pos_groups, neg_groups, zero_groups, pos, neg, nonfinite = map(int, self.counts)
        same = pos_groups + neg_groups + zero_groups
        elements = groups * GROUP_SIZE
        observed = 100 * same / groups if groups else None
        baseline = 100 * self.iid_expected_groups / groups if groups else None
        return {
            "n_groups": groups,
            "n_tensor_instances_with_groups": self.tensor_instances,
            "n_positive_or_zero_groups": pos_groups,
            "n_negative_or_zero_groups": neg_groups,
            "n_all_zero_groups": zero_groups,
            "n_mixed_sign_groups": groups - same,
            "n_nonfinite_groups_excluded": nonfinite,
            "n_positive_values": pos,
            "n_negative_values": neg,
            "n_zero_values": elements - pos - neg,
            "positive_pct": 100 * pos / elements if elements else None,
            "negative_pct": 100 * neg / elements if elements else None,
            "zero_pct": 100 * (elements - pos - neg) / elements if elements else None,
            "observed_same_sign_pct": observed,
            "matched_iid_same_sign_pct": baseline,
            "excess_pp": observed - baseline if groups else None,
            "pooled_iid_same_sign_pct": 100 * float(iid_rate(groups, pos, neg)) if groups else None,
        }


class ActivationProfiler:
    """Read encoder tensors from forward hooks and retain only sign counts."""

    def __init__(self, model: torch.nn.Module, architecture: str):
        self.model = model
        self.layers = model.encoder.layer
        self.totals = {
            (layer_id, op): Totals()
            for layer_id in range(len(self.layers))
            for op in OPERATOR_LABELS
        }
        self.pending = {}
        self.token_mask = None
        self.handles = []

        for layer_id, layer in enumerate(self.layers):
            bert = architecture == "bert"
            attn = layer.attention.self if bert else layer.attention.attention
            for op, module in (("q", attn.query), ("k", attn.key), ("v", attn.value)):
                self.handles.append(module.register_forward_hook(partial(
                    self.capture_projection, layer_id, op, attn.attention_head_size
                )))
            self.handles.append(attn.register_forward_hook(partial(
                self.capture_attention, layer_id, attn.attention_head_size
            )))
            self.hook_output(layer.attention.output.dense, layer_id, "attn_output")
            self.hook_output(layer.intermediate, layer_id, "ffn_act")
            self.hook_output(layer.output.dense, layer_id, "ffn_output")

            if bert:
                norm1 = layer.attention.output.LayerNorm
                norm2 = layer.output.LayerNorm
                self.hook_input(norm1, layer_id, "residual_1")
                self.hook_input(norm2, layer_id, "residual_2")
            else:
                norm1, norm2 = layer.layernorm_before, layer.layernorm_after
                self.hook_input(norm2, layer_id, "residual_1")
                self.hook_output(layer.output, layer_id, "residual_2")
            self.hook_output(norm1, layer_id, "layernorm_1")
            self.hook_output(norm2, layer_id, "layernorm_2")

    def record(self, layer_id, op, tensor, row_mask=None, column_mask=None):
        key = (layer_id, op)
        if key in self.pending:
            raise RuntimeError(f"Encoder layer {layer_id} returned {op} more than once in a forward pass.")
        self.pending[key] = count_groups(tensor, row_mask, column_mask)

    def hook_output(self, module, layer_id, op):
        def capture(_module, _inputs, output):
            self.record(layer_id, op, output, row_mask=self.token_mask)
        self.handles.append(module.register_forward_hook(capture))

    def hook_input(self, module, layer_id, op):
        def capture(_module, inputs):
            self.record(layer_id, op, inputs[0], row_mask=self.token_mask)
        self.handles.append(module.register_forward_pre_hook(capture))

    def capture_projection(self, layer_id, op, head_size, _module, _inputs, output):
        heads = output.unflatten(-1, (-1, head_size))
        rows = self.token_mask.unsqueeze(-1) if self.token_mask is not None else None
        self.record(layer_id, op, heads, row_mask=rows)
        if op == "v":
            self.record(layer_id, "v_pv", heads.permute(0, 2, 3, 1), column_mask=self.token_mask)

    def capture_attention(self, layer_id, head_size, _module, _inputs, output):
        if len(output) < 2 or output[1] is None:
            raise RuntimeError("The attention module did not return the actual softmax probabilities.")
        context, probabilities = output[:2]
        token_rows = self.token_mask
        context_rows = token_rows.unsqueeze(-1) if token_rows is not None else None
        query_rows = token_rows.unsqueeze(1) if token_rows is not None else None
        self.record(layer_id, "attn_context", context.unflatten(-1, (-1, head_size)), row_mask=context_rows)
        self.record(layer_id, "softmax", probabilities, row_mask=query_rows, column_mask=token_rows)

    @torch.inference_mode()
    def measure_batch(self, inputs):
        mask = inputs.get("attention_mask")
        self.token_mask = mask.bool() if mask is not None else None
        try:
            self.model(**inputs, output_attentions=True, output_hidden_states=False, return_dict=False)
            missing = self.totals.keys() - self.pending.keys()
            if missing:
                raise RuntimeError(f"Missing activation hooks: {sorted(missing)}")
            counts = torch.stack([self.pending[key] for key in self.totals]).cpu().numpy()
            for stats, batch in zip(self.totals.values(), counts):
                stats.add_batch(batch)
        finally:
            self.pending.clear()
            self.token_mask = None

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


@dataclass
class Samples:
    label: str
    split: str
    source: datasets.Dataset | list[Path]
    indices: np.ndarray
    source_id: str
    revision: str | None = None

    def metadata(self) -> dict:
        return {
            "dataset": self.label,
            "dataset_source": self.source_id,
            "dataset_revision": self.revision,
            "split": self.split,
            "available_samples": len(self.source),
            "sample_count": len(self.indices),
            "sample_index_sha256": hashlib.sha256(self.indices.astype("<i8").tobytes()).hexdigest(),
        }


def sample_indices(total: int, limit: int, seed: int) -> np.ndarray:
    if total == 0:
        raise ValueError("The selected dataset contains no samples.")
    if limit == 0 or limit >= total:
        return np.arange(total)
    return np.sort(np.random.default_rng(seed).choice(total, size=limit, replace=False))


def load_text_samples(workload: Workload, args) -> Samples:
    source = datasets.load_dataset(GLUE_ID, workload.glue_task, split="validation", revision=GLUE_REVISION)
    label = {"sst2": "SST-2", "qnli": "QNLI"}[workload.glue_task]
    return Samples(label, "validation", source, sample_indices(len(source), args.num_samples, args.seed),
                   GLUE_ID, GLUE_REVISION)


def load_vision_samples(args) -> Samples:
    if args.imagenet_dir is not None:
        root = args.imagenet_dir.resolve()
        source = sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file())
        if not source:
            raise ValueError(f"No images found in the ImageNet validation directory: {root}")
        return Samples("ImageNet-1K", "validation", source,
                       sample_indices(len(source), args.num_samples, args.seed), str(root))

    source = datasets.load_dataset(CIFAR_ID, split="test", revision=CIFAR_REVISION)
    return Samples("CIFAR-10", "test", source, sample_indices(len(source), args.num_samples, args.seed),
                   CIFAR_ID, CIFAR_REVISION)


def load_rgb(path: Path):
    with Image.open(path) as image:
        return image.convert("RGB")


def make_batch(samples: Samples, indices, workload: Workload, processor, max_length: int):
    if workload.glue_task is not None:
        records = samples.source[indices.tolist()]
        texts = [records[column] for column in workload.text_columns]
        return processor(*texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    if isinstance(samples.source, list):
        images = [load_rgb(samples.source[int(index)]) for index in indices]
    else:
        images = [image.convert("RGB") for image in samples.source[indices.tolist()]["img"]]
    return processor(images=images, return_tensors="pt")


def profile_workload(key: str, workload: Workload, samples: Samples, args, device: torch.device):
    checkpoint = getattr(args, key.replace("-", "_") + "_checkpoint")
    revision = workload.revision if checkpoint == workload.checkpoint else None
    model = AutoModel.from_pretrained(
        checkpoint,
        revision=revision,
        attn_implementation="eager",
        torch_dtype=torch.float32,
        add_pooling_layer=False,
        chunk_size_feed_forward=0,
    )
    if model.config.model_type != workload.architecture or getattr(model.config, "is_decoder", False):
        raise ValueError(f"{key} requires a {workload.architecture} encoder checkpoint.")
    model = model.to(device).eval()

    if workload.glue_task is not None:
        if args.max_length > model.config.max_position_embeddings:
            raise ValueError(f"--max-length exceeds the position limit of {checkpoint}.")
        processor = AutoTokenizer.from_pretrained(checkpoint, revision=revision, padding_side="right")
    else:
        processor = AutoImageProcessor.from_pretrained(checkpoint, revision=revision, use_fast=False)

    n_samples = len(samples.indices)
    title = f"{workload.label} / {samples.label}"
    print(f"{title} | {n_samples:,} samples | {device}", flush=True)
    profiler = ActivationProfiler(model, workload.architecture)
    try:
        for start in range(0, n_samples, args.batch_size):
            indices = samples.indices[start:start + args.batch_size]
            inputs = make_batch(samples, indices, workload, processor, args.max_length)
            profiler.measure_batch({name: value.to(device) for name, value in inputs.items()})
            batch_number = start // args.batch_size + 1
            finished = start + len(indices)
            if batch_number % 20 == 0 or finished == n_samples:
                print(f"  {finished:,}/{n_samples:,} samples", flush=True)
    finally:
        profiler.close()

    metadata = {
        "workload": key,
        "title": title,
        "checkpoint": checkpoint,
        "checkpoint_revision": getattr(model.config, "_commit_hash", None) or revision,
        "layers": len(profiler.layers),
        "max_length": args.max_length if workload.glue_task else None,
        **samples.metadata(),
    }
    return profiler.totals, metadata


def build_rows(totals, metadata):
    identifiers = {
        name: metadata[name] for name in ("workload", "title", "checkpoint", "dataset", "split", "sample_count")
    }
    per_operator = {op: Totals() for op in OPERATOR_LABELS}
    by_layer = []
    for (layer, op), stats in totals.items():
        per_operator[op].add_totals(stats)
        by_layer.append({
            **identifiers, "layer": layer, "operator": op,
            "group_axis": GROUP_AXES.get(op, "channel"), **stats.metrics(),
        })
    summary = [{
        **identifiers, "operator": op, "group_axis": GROUP_AXES.get(op, "channel"), **stats.metrics(),
    } for op, stats in per_operator.items()]
    return summary, by_layer


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(out_dir: Path, summary: list[dict], run_list: list[dict]) -> None:
    n_cols = min(2, len(run_list))
    n_rows = (len(run_list) + n_cols - 1) // n_cols
    width, height = 8.5 * n_cols, 3.4 * n_rows + 1.25
    figure, grid = plt.subplots(
        n_rows, n_cols, squeeze=False, sharex=True, sharey=True,
        figsize=(width, height),
    )
    figure.subplots_adjust(
        left=0.76 / width, right=1 - 0.14 / width, bottom=0.54 / height,
        top=1 - 0.98 / height, hspace=0.43, wspace=0.06,
    )
    axes = grid.ravel()
    x = np.arange(len(OPERATOR_LABELS))
    bar_width = 0.36
    for ax, run in zip(axes, run_list):
        rows = [row for row in summary if row["workload"] == run["workload"]]
        observed = np.array([row["observed_same_sign_pct"] for row in rows], dtype=float)
        baseline = np.array([row["matched_iid_same_sign_pct"] for row in rows], dtype=float)
        ax.bar(x - bar_width / 2, observed, width=bar_width, color="#176C75", label="Observed", zorder=3)
        ax.bar(x + bar_width / 2, baseline, width=bar_width, color="#D5843B", label="Matched IID", zorder=3)
        for tick in x[np.isnan(observed)]:
            ax.text(tick, 3, "N/A", ha="center", fontsize=8, color="#58616B")
        ax.set_title(run["title"], loc="left", fontsize=12, fontweight="bold")
        ax.set_xticks(x, list(OPERATOR_LABELS.values()), fontsize=9)
        ax.tick_params(axis="x", length=0, pad=6, labelbottom=True)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_ylim(0, 105)
        ax.set_xlim(-0.55, len(x) - 0.45)
        ax.grid(axis="y", color="#DCE2E8", linewidth=0.75)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[len(run_list):]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.suptitle(
        "Activation Sign Distribution by Operator", y=1 - 0.11 / height, fontsize=16, fontweight="bold"
    )
    figure.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.36 / height),
        ncols=2, frameon=False,
    )
    figure.supylabel("Same-sign 8-element groups", x=0.10 / width, fontsize=11)
    for suffix in ("png", "pdf"):
        figure.savefig(out_dir / f"activation_sign_by_operator.{suffix}", dpi=220)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    parser.add_argument("--imagenet-dir", type=Path, help="Local ImageNet-1K validation directory for ViT and DeiT.")
    parser.add_argument("--num-samples", type=int, default=256, help="Examples per workload. Use 0 for the full split.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128, help="Maximum BERT sequence length, including special tokens.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for sampling without replacement.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/activation_sign"))
    for key, workload in WORKLOADS.items():
        parser.add_argument(f"--{key}-checkpoint", default=workload.checkpoint,
                            help=f"HF model ID or local model directory. Default is {workload.checkpoint}.")
    args = parser.parse_args()
    if args.num_samples < 0 or args.batch_size < 1 or args.max_length < GROUP_SIZE or args.seed < 0:
        parser.error("--num-samples and --seed must be nonnegative, --batch-size positive, and --max-length at least 8.")
    if len(set(args.workloads)) != len(args.workloads):
        parser.error("--workloads must list each workload at most once.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    if device.type not in {"cpu", "cuda"}:
        parser.error("--device must be auto, cpu, cuda, or cuda:N.")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check the PyTorch build or pass --device cpu.")
    return args, device


def main():
    args, device = parse_args()
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False

    summary, layers, runs = [], [], []
    vision = None
    for key in args.workloads:
        workload = WORKLOADS[key]
        if workload.glue_task is not None:
            samples = load_text_samples(workload, args)
        else:
            if vision is None:
                vision = load_vision_samples(args)
            samples = vision

        totals, metadata = profile_workload(key, workload, samples, args, device)
        operator_rows, layer_rows = build_rows(totals, metadata)
        summary.extend(operator_rows)
        layers.extend(layer_rows)
        runs.append(metadata)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.out_dir / "activation_sign_summary.csv", summary)
    save_csv(args.out_dir / "activation_sign_by_layer.csv", layers)
    plot_results(args.out_dir, summary, runs)
    metadata = {
        "group_size": GROUP_SIZE,
        "zero_policy": "positive_or_negative_compatible",
        "matched_iid_scope": "per_example_layer_operator",
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": str(device),
        "inference_dtype": "float32",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "workloads": runs,
    }
    (args.out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved results to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
