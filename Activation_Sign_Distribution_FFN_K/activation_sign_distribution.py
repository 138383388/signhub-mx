#!/usr/bin/env python3
"""Profile FFN activation sign agreement at K=4,8,16,32 in encoder models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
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
from transformers import AutoConfig, AutoImageProcessor, AutoModel, AutoTokenizer

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


GROUP_SIZES = (4, 8, 16, 32)
GLUE_ID = "nyu-mll/glue"
GLUE_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Workload:
    label: str
    architecture: str
    checkpoint: str
    revision: str
    task: str | None = None
    columns: tuple[str, ...] = ()
    split: str = "validation"


WORKLOADS = {
    "bert-sst2": Workload(
        "BERT-base / SST-2", "bert", "textattack/bert-base-uncased-SST-2",
        "95f0f6f859b35c8ff0863ae3cd4e2dbc702c0ae2", "sst2", ("sentence",),
    ),
    "bert-qqp": Workload(
        "BERT-base / QQP", "bert", "textattack/bert-base-uncased-QQP",
        "226962dced5a914fa7d486b5f91307f2aee5f37e", "qqp", ("question1", "question2"),
    ),
    "bert-mnli": Workload(
        "BERT-base / MNLI", "bert", "textattack/bert-base-uncased-MNLI",
        "3a97f689528cbd91bcc71ab29ea6c20c089d8f28", "mnli", ("premise", "hypothesis"),
        "validation_matched",
    ),
    "bert-qnli": Workload(
        "BERT-base / QNLI", "bert", "textattack/bert-base-uncased-QNLI",
        "a63ef5bad18761ededbc04fb8e0f0a2729b1508d", "qnli", ("question", "sentence"),
    ),
    "bert-rte": Workload(
        "BERT-base / RTE", "bert", "textattack/bert-base-uncased-RTE",
        "44f1d994cbd4a349cb7867681940bdb1f0472f53", "rte", ("sentence1", "sentence2"),
    ),
    "vit": Workload(
        "ViT-base", "vit", "google/vit-base-patch16-224",
        "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3",
    ),
    "deit": Workload(
        "DeiT-base (distilled)", "deit", "facebook/deit-base-distilled-patch16-224",
        "a0fc9b37fdb63c112e76104f669208784ecfe4ea",
    ),
    "cvt": Workload(
        "CvT-13", "cvt", "microsoft/cvt-13",
        "84e365a5f6a5ca987486abb25f3d8e5265cdc44d",
    ),
    "beit": Workload(
        "BEiT-base", "beit", "microsoft/beit-base-patch16-224-pt22k-ft22k",
        "9da301148150e37e533abef672062fa49f6bda4f",
    ),
    "mae": Workload(
        "MAE-base", "vit_mae", "facebook/vit-mae-base",
        "25b184bea5538bf5c4c852c79d221195fdd2778d",
    ),
    "dinov2": Workload(
        "DINOv2-base", "dinov2", "facebook/dinov2-base",
        "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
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
    TAIL_VALUES = 7
    ROWS = 8


def count_groups_by_k(tensor: torch.Tensor, sizes, token_mask=None) -> dict[int, torch.Tensor]:
    """Count each sample independently and merge adjacent groups for larger K."""
    if tensor.ndim != 3:
        raise ValueError(f"Expected [batch, tokens, FFN channels], received {tuple(tensor.shape)}.")
    batch, tokens, channels = tensor.shape
    if token_mask is None:
        token_mask = torch.ones((batch, tokens), device=tensor.device, dtype=torch.bool)
    elif token_mask.shape != tensor.shape[:2]:
        raise ValueError("The BERT padding mask does not match the FFN tensor.")

    width = channels - channels % 4
    groups = tensor[..., :width].reshape(batch, tokens, width // 4, 4)
    positive = (groups > 0).sum(-1, dtype=torch.int32)
    negative = (groups < 0).sum(-1, dtype=torch.int32)
    finite = torch.isfinite(groups).all(-1)
    valid_rows = token_mask.sum(1, dtype=torch.int64)
    result = {}
    for k in GROUP_SIZES:
        if k > max(sizes):
            break
        if k > 4:
            n_pairs = positive.shape[-1] // 2
            shape = (batch, tokens, n_pairs, 2)
            positive = positive[..., :2 * n_pairs].reshape(shape).sum(-1, dtype=torch.int32)
            negative = negative[..., :2 * n_pairs].reshape(shape).sum(-1, dtype=torch.int32)
            finite = finite[..., :2 * n_pairs].reshape(shape).all(-1)
        if k not in sizes:
            continue
        included = finite & token_mask.unsqueeze(-1)
        has_positive, has_negative = positive > 0, negative > 0
        values = (
            included,
            included & has_positive & ~has_negative,
            included & has_negative & ~has_positive,
            included & ~has_positive & ~has_negative,
            positive * included,
            negative * included,
            ~finite & token_mask.unsqueeze(-1),
        )
        reduced = [value.sum((1, 2), dtype=torch.int64) for value in values]
        result[k] = torch.stack([*reduced, valid_rows * (channels % k), valid_rows], dim=-1)
    return result


def iid_rate(n_groups, n_pos, n_neg, k):
    n_values = n_groups * k
    p_pos = n_pos / n_values
    p_neg = n_neg / n_values
    p_zero = (n_values - n_pos - n_neg) / n_values
    return np.clip((1 - p_neg)**k + (1 - p_pos)**k - p_zero**k, 0, 1)


@dataclass
class Totals:
    counts: np.ndarray = field(default_factory=lambda: np.zeros(len(Count), dtype=np.int64))
    iid_expected_groups: float = 0.0
    tensor_instances: int = 0

    def add_batch(self, batch: np.ndarray, k: int):
        self.counts += batch.sum(0)
        valid = batch[batch[:, Count.GROUPS] > 0]
        groups = valid[:, Count.GROUPS]
        self.iid_expected_groups += float(np.dot(
            groups, iid_rate(groups, valid[:, Count.POSITIVE_VALUES], valid[:, Count.NEGATIVE_VALUES], k)
        ))
        self.tensor_instances += len(valid)

    def add(self, other: Totals):
        self.counts += other.counts
        self.iid_expected_groups += other.iid_expected_groups
        self.tensor_instances += other.tensor_instances

    def to_dict(self):
        return {
            "counts": self.counts.tolist(), "iid_expected_groups": self.iid_expected_groups,
            "tensor_instances": self.tensor_instances,
        }

    @classmethod
    def from_dict(cls, value):
        return cls(np.asarray(value["counts"], dtype=np.int64),
                   value["iid_expected_groups"], value["tensor_instances"])

    def metrics(self, k: int):
        groups, pos_groups, neg_groups, zero_groups, pos, neg, nonfinite, tails, rows = map(int, self.counts)
        elements = groups * k
        same = pos_groups + neg_groups + zero_groups
        observed = 100 * same / groups if groups else None
        iid = 100 * self.iid_expected_groups / groups if groups else None
        return {
            "n_groups": groups, "n_same_sign_groups": same,
            "n_positive_or_zero_groups": pos_groups, "n_negative_or_zero_groups": neg_groups,
            "n_all_zero_groups": zero_groups, "n_mixed_sign_groups": groups - same,
            "n_positive_values": pos, "n_negative_values": neg, "n_zero_values": elements - pos - neg,
            "n_nonfinite_groups_excluded": nonfinite, "n_tail_values_excluded": tails,
            "n_valid_token_rows": rows, "n_sample_layer_tensors": self.tensor_instances,
            "positive_pct": 100 * pos / elements if elements else None,
            "negative_pct": 100 * neg / elements if elements else None,
            "zero_pct": 100 * (elements - pos - neg) / elements if elements else None,
            "observed_same_sign_pct": observed, "matched_iid_same_sign_pct": iid,
            "excess_pp": observed - iid if groups else None,
        }


def ffn_sites(model) -> dict[str, torch.nn.Module]:
    """Locate the second FFN linear projection in every encoder block."""
    architecture = model.config.model_type
    if architecture == "cvt":
        return {
            f"encoder.stages.{stage_id}.layers.{block_id}.output.dense": block.output.dense
            for stage_id, stage in enumerate(model.encoder.stages)
            for block_id, block in enumerate(stage.layers)
        }
    if architecture == "dinov2":
        attribute = "weights_out" if model.config.use_swiglu_ffn else "fc2"
        return {
            f"encoder.layer.{index}.mlp.{attribute}": getattr(layer.mlp, attribute)
            for index, layer in enumerate(model.encoder.layer)
        }
    return {
        f"encoder.layer.{index}.output.dense": layer.output.dense
        for index, layer in enumerate(model.encoder.layer)
    }


class FFNProfiler:
    def __init__(self, model, sizes):
        self.model = model
        self.sizes = sizes
        self.sites = ffn_sites(model)
        self.totals = {(name, k): Totals() for name in self.sites for k in sizes}
        self.pending = {}
        self.mask = None
        self.handles = [
            module.register_forward_pre_hook(partial(self.capture, name))
            for name, module in self.sites.items()
        ]

    def capture(self, name, _module, inputs):
        values = count_groups_by_k(inputs[0].detach(), self.sizes, self.mask)
        for k, counts in values.items():
            key = (name, k)
            if key in self.pending:
                raise RuntimeError(f"The FFN site {name} executed more than once per forward.")
            self.pending[key] = counts

    @torch.inference_mode()
    def measure_batch(self, inputs):
        self.mask = inputs["attention_mask"].bool() if "attention_mask" in inputs else None
        try:
            self.model(**inputs)
            if self.pending.keys() != self.totals.keys():
                raise RuntimeError("A forward pass did not execute every expected FFN hook.")
            counts = torch.stack([self.pending[key] for key in self.totals]).cpu().numpy()
            for (key, stats), batch in zip(self.totals.items(), counts):
                stats.add_batch(batch, key[1])
        finally:
            self.mask = None
            self.pending.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()


class ImageFiles:
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        try:
            with Image.open(path) as image:
                return image.convert("RGB")
        except OSError as exc:
            raise RuntimeError(f"Could not decode ImageNet validation image {path}") from exc


@dataclass
class ImageCollator:
    processor: object

    def __call__(self, images):
        return self.processor(images=images, return_tensors="pt")


@dataclass
class TextCollator:
    tokenizer: object
    columns: tuple[str, ...]
    max_length: int

    def __call__(self, records):
        columns = [[record[name] for record in records] for name in self.columns]
        return self.tokenizer(*columns, padding=True, truncation=True,
                              max_length=self.max_length, return_tensors="pt")


def selected_indices(total, requested, seed):
    if requested == 0:
        return np.arange(total)
    if requested > total:
        raise ValueError(f"Requested {requested:,} samples, but the selected split has {total:,}.")
    return np.sort(np.random.default_rng(seed).choice(total, size=requested, replace=False))


def prepare_imagenet(args):
    root = args.imagenet_dir.expanduser().resolve()
    paths = sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file())
    if not paths:
        raise ValueError(f"No validation images found in {root}.")
    if args.vision_samples in (0, 50000) and len(paths) != 50000:
        raise ValueError(
            f"Full ImageNet validation requires 50,000 images. Found {len(paths):,} in {root}. "
            "Point --imagenet-dir at the validation directory, or set a positive --vision-samples for a subset."
        )
    indices = selected_indices(len(paths), args.vision_samples, args.seed)
    selected = [paths[index] for index in indices]
    relative_paths = "\n".join(path.relative_to(root).as_posix() for path in selected)
    return selected, {
        "dataset": "ImageNet-1K", "split": "validation", "source": str(root),
        "available_samples": len(paths), "sample_count": len(selected),
        "sample_fingerprint": hashlib.sha256(relative_paths.encode()).hexdigest(),
    }


def load_model(key, args):
    workload = WORKLOADS[key]
    checkpoint = getattr(args, key.replace("-", "_") + "_checkpoint")
    revision = workload.revision if checkpoint == workload.checkpoint else None
    kwargs = {"revision": revision, "local_files_only": args.local_files_only}
    config = AutoConfig.from_pretrained(checkpoint, **kwargs)
    if config.model_type != workload.architecture or getattr(config, "is_decoder", False):
        raise ValueError(f"{key} requires a {workload.architecture} encoder checkpoint.")
    config.output_hidden_states = False
    config.output_attentions = False
    config.chunk_size_feed_forward = 0
    if workload.architecture == "vit_mae":
        config.mask_ratio = 0.0
    options = {"add_pooling_layer": False} if workload.architecture in {"bert", "vit", "deit", "beit"} else {}
    model, loading = AutoModel.from_pretrained(
        checkpoint, config=config, torch_dtype=torch.float32, output_loading_info=True, **options, **kwargs
    )
    missing_encoder = [name for name in loading["missing_keys"] if "encoder." in name]
    if missing_encoder:
        raise ValueError(f"Checkpoint is missing encoder parameters: {missing_encoder[:5]}")
    if workload.task is not None:
        processor = AutoTokenizer.from_pretrained(checkpoint, padding_side="right", **kwargs)
        if args.max_length > config.max_position_embeddings:
            raise ValueError("--max-length exceeds this BERT checkpoint's position limit.")
    else:
        processor = AutoImageProcessor.from_pretrained(checkpoint, use_fast=False, **kwargs)
    return model, processor, {
        "workload": key, "title": workload.label, "checkpoint": checkpoint,
        "checkpoint_revision": getattr(config, "_commit_hash", None) or revision,
        "architecture": config.model_type,
        "processor": processor.to_dict() if workload.task is None else processor.name_or_path,
        "mae_mask_ratio": 0.0 if workload.architecture == "vit_mae" else None,
    }


def prepare_data(workload, processor, args, vision):
    if workload.task is None:
        paths, metadata = vision
        return ImageFiles(paths), ImageCollator(processor), metadata
    source = datasets.load_dataset(GLUE_ID, workload.task, split=workload.split, revision=GLUE_REVISION)
    indices = selected_indices(len(source), args.text_samples, args.seed)
    selected = source.select(indices)
    metadata = {
        "dataset": workload.task.upper().replace("SST2", "SST-2"), "split": workload.split,
        "source": GLUE_ID, "dataset_revision": GLUE_REVISION, "available_samples": len(source),
        "sample_count": len(selected), "sample_fingerprint": selected._fingerprint,
    }
    return selected, TextCollator(processor, workload.columns, args.max_length), metadata


def input_batches(source, collator, start, args):
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        mapper = pool.map if args.workers else map
        for offset in range(start, len(source), args.batch_size):
            indices = range(offset, min(offset + args.batch_size, len(source)))
            yield collator(list(mapper(source.__getitem__, indices)))


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def signature_for(metadata, args):
    payload = {
        "run": metadata, "group_sizes": args.group_sizes, "max_length": args.max_length,
        "batch_size": args.batch_size, "inference_dtype": "float32",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def save_progress(path, signature, done, profiler):
    atomic_json(path, {
        "signature": signature, "processed_samples": done,
        "sites": list(profiler.sites),
        "totals": {f"{name}|{k}": stats.to_dict() for (name, k), stats in profiler.totals.items()},
    })


def profile_workload(key, args, device, vision):
    workload = WORKLOADS[key]
    print(f"Loading {workload.label}", flush=True)
    model, processor, metadata = load_model(key, args)
    source, collator, dataset_metadata = prepare_data(workload, processor, args, vision)
    metadata.update(dataset_metadata)
    metadata["max_length"] = args.max_length if workload.task else None
    profiler = FFNProfiler(model, args.group_sizes)
    metadata["ffn_sites"] = list(profiler.sites)
    signature = signature_for(metadata, args)
    state_path = args.out_dir / "checkpoints" / f"{key}.json"
    done = 0
    try:
        if args.resume and state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state["signature"] != signature or state["sites"] != list(profiler.sites):
                raise ValueError(f"Saved settings for {key} differ from this run. Use another --out-dir or rerun without --resume.")
            profiler.totals = {
                (name, k): Totals.from_dict(state["totals"][f"{name}|{k}"])
                for name, k in profiler.totals
            }
            done = state["processed_samples"]
            if not 0 <= done <= len(source):
                raise ValueError(f"Invalid saved sample offset for {key}.")

        total = len(source)
        print(f"  {dataset_metadata['dataset']} | {done:,}/{total:,} | K={args.group_sizes}", flush=True)
        model = model.to(device).eval()
        loader = input_batches(source, collator, done, args)
        last_report = time.monotonic()
        for batch_id, batch in enumerate(loader, 1):
            inputs = {name: tensor.to(device, non_blocking=True) for name, tensor in batch.items()}
            if workload.architecture == "vit_mae":
                n_patches = model.embeddings.patch_embeddings.num_patches
                inputs["noise"] = torch.arange(n_patches, device=device, dtype=torch.float32).expand(
                    inputs["pixel_values"].shape[0], -1
                )
            profiler.measure_batch(inputs)
            done += len(next(iter(batch.values())))
            if batch_id % args.save_every == 0:
                save_progress(state_path, signature, done, profiler)
            if time.monotonic() - last_report >= 30 or done == total:
                print(f"  {done:,}/{total:,} samples", flush=True)
                last_report = time.monotonic()
        save_progress(state_path, signature, done, profiler)
        metadata["processed_samples"] = done
        return profiler.totals, metadata
    finally:
        profiler.close()


def build_rows(totals, metadata, sizes):
    identifiers = {
        name: metadata[name] for name in ("workload", "title", "checkpoint", "dataset", "split", "processed_samples")
    }
    summary = {k: Totals() for k in sizes}
    layers = []
    for (name, k), stats in totals.items():
        summary[k].add(stats)
        layers.append({
            **identifiers, "ffn_site": name, "operator": "ffn_second_linear_input",
            "K": k, "group_axis": "channel", **stats.metrics(k),
        })
    rows = [{
        **identifiers, "operator": "ffn_second_linear_input", "K": k,
        "group_axis": "channel", **stats.metrics(k),
    } for k, stats in summary.items()]
    return rows, layers


def save_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def plot_results(out_dir, summary, runs, sizes):
    families = [
        ("BERT / GLUE", [run for run in runs if run["architecture"] == "bert"]),
        ("Vision / ImageNet-1K", [run for run in runs if run["architecture"] != "bert"]),
    ]
    families = [(label, selected) for label, selected in families if selected]
    n_rows = len(families)
    colors = ("#156B76", "#CC773D", "#4E6CA5", "#7E5C93", "#758A3B", "#B34F62")
    figure, axes = plt.subplots(n_rows, 1, figsize=(11, 3.9 * n_rows), squeeze=False, layout="constrained")
    bars, bar_axes = plt.subplots(n_rows, 1, figsize=(12, 3.9 * n_rows), squeeze=False, layout="constrained")
    for row_id, (title, selected) in enumerate(families):
        axis, bar_axis = axes[row_id, 0], bar_axes[row_id, 0]
        for index, run in enumerate(selected):
            entries = {row["K"]: row for row in summary if row["workload"] == run["workload"]}
            observed = [entries[k]["observed_same_sign_pct"] for k in sizes]
            iid = [entries[k]["matched_iid_same_sign_pct"] for k in sizes]
            label = run["title"].replace("BERT-base / ", "")
            color = colors[index % len(colors)]
            axis.plot(range(len(sizes)), observed, color=color, marker="o", label=label)
            axis.plot(range(len(sizes)), iid, color=color, linestyle="--", alpha=0.8)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xticks(range(len(sizes)), [str(k) for k in sizes])
        axis.set_xlabel("Group size K")
        axis.legend(ncols=min(3, len(selected)), frameon=False, fontsize=9)

        positions = np.arange(len(selected))
        width = 0.8 / len(sizes)
        for index, k in enumerate(sizes):
            entries = [next(row for row in summary if row["workload"] == run["workload"] and row["K"] == k)
                       for run in selected]
            centers = positions + (index - (len(sizes) - 1) / 2) * width
            observed = np.asarray([row["observed_same_sign_pct"] for row in entries], dtype=float)
            iid = np.asarray([row["matched_iid_same_sign_pct"] for row in entries], dtype=float)
            bar_axis.bar(centers, observed, width=width,
                         color=colors[index], label=f"K={k}", zorder=3)
            bar_axis.scatter(centers, iid, marker="_", color="#111111", s=65, zorder=4)
        labels = [run["title"].replace("BERT-base / ", "").replace(" (distilled)", "") for run in selected]
        bar_axis.set_xticks(positions, labels)
        bar_axis.set_title(title, loc="left", fontweight="bold")
        bar_axis.legend(ncols=len(sizes), frameon=False, fontsize=9)
        for panel in (axis, bar_axis):
            panel.set_ylim(0, 105)
            panel.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            panel.set_ylabel("Same-sign FFN groups")
            panel.grid(axis="y", color="#DCE2E8", linewidth=0.7)
            panel.spines[["top", "right"]].set_visible(False)
    figure.suptitle("FFN sign agreement · solid = observed, dashed = matched IID", fontsize=13)
    bars.suptitle("FFN sign agreement · bars = observed, black ticks = matched IID", fontsize=13)
    for fig, stem in ((figure, "ffn_sign_vs_k"), (bars, "ffn_sign_by_workload")):
        for extension in ("png", "pdf"):
            fig.savefig(out_dir / f"{stem}.{extension}", dpi=220)
        plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    parser.add_argument("--group-sizes", "--ks", nargs="+", type=int, choices=GROUP_SIZES, default=list(GROUP_SIZES))
    parser.add_argument("--imagenet-dir", type=Path, help="Local directory containing the 50,000 validation images.")
    parser.add_argument("--vision-samples", type=int, default=50000, help="Images per vision model. Default is all 50,000.")
    parser.add_argument("--text-samples", type=int, default=0, help="Examples per GLUE split. 0 uses the full split.")
    parser.add_argument("--num-samples", type=int, help="Explicit subset limit for both text and vision.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0, help="Sample-loading threads. 0 loads in the main thread.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-every", type=int, default=100, help="Save resumable statistics every this many batches.")
    parser.add_argument("--resume", action="store_true", help="Continue saved per-workload statistics.")
    parser.add_argument("--local-files-only", action="store_true", help="Load model files from local paths or HF cache.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/ffn_sign"))
    for key, workload in WORKLOADS.items():
        parser.add_argument(f"--{key}-checkpoint", default=workload.checkpoint)
    args = parser.parse_args()
    if args.num_samples is not None:
        args.vision_samples = args.text_samples = args.num_samples
    if args.vision_samples < 0 or args.vision_samples > 50000 or args.text_samples < 0:
        parser.error("Vision sample count must be 0..50000, and text sample count nonnegative.")
    if min(args.batch_size, args.save_every, args.max_length) < 1 or min(args.seed, args.workers) < 0:
        parser.error("Batch size, save interval and maximum length must be positive. Seed and workers must be nonnegative.")
    if len(set(args.workloads)) != len(args.workloads) or len(set(args.group_sizes)) != len(args.group_sizes):
        parser.error("Workloads and group sizes must be unique.")
    args.group_sizes.sort()
    if any(WORKLOADS[key].task is None for key in args.workloads) and args.imagenet_dir is None:
        parser.error("Pass --imagenet-dir for the selected vision models.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Select cpu or an available cuda device.")
    return args, device


def main():
    args, device = parse_args()
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vision = prepare_imagenet(args) if args.imagenet_dir and any(
        WORKLOADS[key].task is None for key in args.workloads
    ) else None
    summary, layers, runs = [], [], []
    for key in args.workloads:
        totals, metadata = profile_workload(key, args, device, vision)
        operator_rows, layer_rows = build_rows(totals, metadata, args.group_sizes)
        summary.extend(operator_rows)
        layers.extend(layer_rows)
        runs.append(metadata)
        save_csv(args.out_dir / "ffn_sign_summary.csv", summary)
        save_csv(args.out_dir / "ffn_sign_by_layer.csv", layers)
        atomic_json(args.out_dir / "run_metadata.json", {
            "group_sizes": args.group_sizes, "group_axis": "FFN intermediate channel",
            "capture_point": "activation after first linear, input to second FFN linear",
            "zero_policy": "positive_or_negative_compatible",
            "matched_iid_scope": "per_sample_layer_and_K",
            "inference_dtype": "float32", "device": str(device), "batch_size": args.batch_size,
            "seed": args.seed, "torch": torch.__version__, "transformers": transformers.__version__,
            "datasets": datasets.__version__, "workloads": runs,
        })
    plot_results(args.out_dir, summary, runs, args.group_sizes)
    print(f"Saved results to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
