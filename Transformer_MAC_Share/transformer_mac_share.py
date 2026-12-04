#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Count dense Transformer encoder MACs for FFN Linear 2 and P@V.

No model forward pass or ImageNet files are needed. For GLUE, real tokenizer
sequence lengths are read from the local Hugging Face dataset cache.
The denominator contains 8 dense matmuls in every encoder block:
Q, K, V, Attention output, FFN Linear 1, FFN Linear 2, Q@K^T and P@V.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
from collections import Counter
from typing import Iterable

GLUE_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
GLUE_DATASET = "nyu-mll/glue"
TEXT_TASKS = {
    "bert-sst2": ("BERT-base / SST-2", "sst2", "validation", ("sentence",)),
    "bert-qqp": ("BERT-base / QQP", "qqp", "validation", ("question1", "question2")),
    "bert-mnli": ("BERT-base / MNLI", "mnli", "validation_matched", ("premise", "hypothesis")),
    "bert-qnli": ("BERT-base / QNLI", "qnli", "validation", ("question", "sentence")),
    "bert-rte": ("BERT-base / RTE", "rte", "validation", ("sentence1", "sentence2")),
}
VISION_TASKS = {
    "vit": ("ViT-base / ImageNet-1K", "google/vit-base-patch16-224", 1),
    "deit": ("DeiT-base distilled / ImageNet-1K", "facebook/deit-base-distilled-patch16-224", 2),
}
ALL_TASKS = tuple(TEXT_TASKS) + tuple(VISION_TASKS)
OPS = ("Q_proj", "K_proj", "V_proj", "QK_matmul", "PV_matmul",
       "Attn_out_proj", "FFN_linear1", "FFN_linear2")


@dataclass(frozen=True)
class ModelSpec:
    hidden: int
    intermediate: int
    layers: int
    heads: int
    image_size: int = 0
    patch_size: int = 0
    special_tokens: int = 0
    config_source: str = ""

    def check(self):
        if min(self.hidden, self.intermediate, self.layers, self.heads) <= 0:
            raise ValueError(f"Bad dimensions: {self}")
        if self.hidden % self.heads:
            raise ValueError("Hidden dimension must be divisible by attention heads")
        if self.image_size and (not self.patch_size or self.image_size % self.patch_size):
            raise ValueError("image_size must be divisible by patch_size")
        return self


def standard_spec(name: str) -> ModelSpec:
    """Reference configs of BERT-base, ViT-base/16, distilled DeiT-base/16."""
    return ModelSpec(768, 3072, 12, 12,
                     image_size=224 if name in VISION_TASKS else 0,
                     patch_size=16 if name in VISION_TASKS else 0,
                     special_tokens=VISION_TASKS[name][2] if name in VISION_TASKS else 0,
                     config_source="builtin_reference").check()


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def to_int_size(value, name):
    if isinstance(value, (list, tuple)):
        if len(value) != 2 or value[0] != value[1]:
            raise ValueError(f"Unsupported non-square {name}: {value}")
        return int(value[0])
    return int(value)


def load_config_spec(name: str, local_only: bool) -> ModelSpec:
    from transformers import AutoConfig
    checkpoint = "bert-base-uncased" if name in TEXT_TASKS else VISION_TASKS[name][1]
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=local_only)
    if getattr(config, "is_decoder", False):
        raise ValueError("This script counts encoder attention, not decoder attention")
    expected = "bert" if name in TEXT_TASKS else name
    if config.model_type != expected:
        raise ValueError(f"Expected {expected} model, obtained {config.model_type}")
    spec = ModelSpec(
        hidden=int(config.hidden_size),
        intermediate=int(config.intermediate_size),
        layers=int(config.num_hidden_layers),
        heads=int(config.num_attention_heads),
        image_size=(to_int_size(config.image_size, "image_size") if name in VISION_TASKS else 0),
        patch_size=(to_int_size(config.patch_size, "patch_size") if name in VISION_TASKS else 0),
        special_tokens=(VISION_TASKS[name][2] if name in VISION_TASKS else 0),
        config_source=checkpoint,
    )
    return spec.check()


def macs_for_length(spec: ModelSpec, n: int) -> dict[str, int]:
    """Total MACs across *all layers* for ONE sequence of length n.

    Within each head Q@K^T costs n*n*(hidden/heads).
    Across heads this equals n*n*hidden. Same for P@V.
    """
    if n <= 0:
        raise ValueError(f"Sequence length must be positive, got {n}")
    h, f, layers = spec.hidden, spec.intermediate, spec.layers
    projection = layers * n * h * h
    ffn = layers * n * h * f
    attention = layers * n * n * h
    return {
        "Q_proj": projection,
        "K_proj": projection,
        "V_proj": projection,
        "QK_matmul": attention,
        "PV_matmul": attention,
        "Attn_out_proj": projection,
        "FFN_linear1": ffn,
        "FFN_linear2": ffn,
    }


def aggregate_macs(lengths: Iterable[int], spec: ModelSpec, batch_size: int):
    """Return useful-unpadded and batched-dynamic-padding modeled MAC counts.

    The latter matches padding=True within batches (no padding to max_length).
    Both are *dense* computations; the unpadded case assumes padding-free execution.
    """
    lengths = [int(n) for n in lengths]
    if not lengths or min(lengths) <= 0:
        raise ValueError("lengths must contain positive sequence lengths")
    useful = {op: 0 for op in OPS}
    padded = {op: 0 for op in OPS}
    for n, count in Counter(lengths).items():
        cost = macs_for_length(spec, n)
        for op in OPS:
            useful[op] += count * cost[op]
    computed_lengths = []
    for i in range(0, len(lengths), batch_size):
        batch = lengths[i:i + batch_size]
        padded_len = max(batch)
        computed_lengths.extend([padded_len] * len(batch))
        cost = macs_for_length(spec, padded_len)
        for op in OPS:
            padded[op] += len(batch) * cost[op]
    return {
        "unpadded": (useful, lengths),
        "batch_padded": (padded, computed_lengths),
    }


def read_glue_lengths(name: str, args) -> tuple[list[int], dict]:
    """Read GLUE validation texts from HF cache and tokenize without a forward pass."""
    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer
    except ImportError as e:
        raise RuntimeError("Please install transformers and datasets (see requirements.txt)") from e
    _, dataset_name, split, columns = TEXT_TASKS[name]
    ds = load_dataset(GLUE_DATASET, dataset_name, split=split,
                      revision=GLUE_REVISION, cache_dir=args.datasets_cache)
    total = len(ds)
    if args.text_samples:
        if args.text_samples > total:
            raise ValueError(f"{name} has only {total} examples")
        idx = sorted(random.Random(args.seed).sample(range(total), args.text_samples))
        ds = ds.select(idx)
    tok = AutoTokenizer.from_pretrained(args.bert_tokenizer,
                                         use_fast=True, local_files_only=not args.allow_download)
    lengths = []
    for offset in range(0, len(ds), args.tokenize_batch_size):
        rows = ds[offset:offset + args.tokenize_batch_size]
        texts = [[x or "" for x in rows[col]] for col in columns]
        tokens = tok(*texts, truncation=True, padding=False,
                     max_length=args.max_length, add_special_tokens=True)
        lengths.extend(len(ids) for ids in tokens["input_ids"])
    if len(lengths) != len(ds):
        raise AssertionError("Tokenizer length mismatch")
    return lengths, {"dataset": f"GLUE/{dataset_name}", "split": split,
                     "available_samples": total, "tokenizer": args.bert_tokenizer,
                     "max_length": args.max_length}


def picture_sequence_length(spec: ModelSpec) -> int:
    return (spec.image_size // spec.patch_size) ** 2 + spec.special_tokens


def save_csv(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError("No rows to save")
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary_row(name, title, spec, dataset, split, mode, costs, lengths,
                actual_lengths, notes, info):
    total = sum(costs.values())
    if total <= 0:
        raise ValueError("Total MACs must be positive")
    n = len(lengths)
    def pct(v): return round(100 * v / total, 6)
    row = {
        "workload": name,
        "model": title,
        "dataset": dataset,
        "split": split,
        "count_mode": mode,
        "samples": n,
        "layers": spec.layers,
        "hidden_size": spec.hidden,
        "ffn_intermediate": spec.intermediate,
        "heads": spec.heads,
        "num_special_tokens": spec.special_tokens,
        "min_valid_tokens": min(actual_lengths),
        "mean_valid_tokens": round(sum(actual_lengths) / n, 4),
        "max_valid_tokens": max(actual_lengths),
        "mean_computed_tokens": round(sum(lengths) / n, 4),
        "total_MAC": total,
        "avg_GMAC_per_sample": round(total / n / 1e9, 9),
        "FFN2_MAC": costs["FFN_linear2"],
        "FFN2_pct": pct(costs["FFN_linear2"]),
        "PV_MAC": costs["PV_matmul"],
        "PV_pct": pct(costs["PV_matmul"]),
        "FFN1_MAC": costs["FFN_linear1"],
        "FFN1_pct": pct(costs["FFN_linear1"]),
        "FFN_total_pct": pct(costs["FFN_linear1"] + costs["FFN_linear2"]),
        "QK_pct": pct(costs["QK_matmul"]),
        "QKV_proj_pct": pct(costs["Q_proj"] + costs["K_proj"] + costs["V_proj"]),
        "Attn_out_proj_pct": pct(costs["Attn_out_proj"]),
        "Attn_all_pct": pct(costs["Q_proj"] + costs["K_proj"] + costs["V_proj"] + costs["Attn_out_proj"] + costs["QK_matmul"] + costs["PV_matmul"]),
        "config_source": spec.config_source,
        "notes": notes,
    }
    return row


def operator_rows(row, costs):
    return [{"workload": row["workload"], "model": row["model"],
             "count_mode": row["count_mode"], "operator": op,
             "MAC": costs[op], "pct_of_total": round(100 * costs[op] / row["total_MAC"], 6)}
            for op in OPS]


def draw_chart(out_dir, summary, mode, formats=("png", "pdf")):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    subset = [row for row in summary if row["count_mode"] == mode]
    if not subset:
        return
    labels = [r["workload"].replace("bert-", "BERT-").upper() if r["workload"].startswith("bert-") else r["workload"].upper() for r in subset]
    x = list(range(len(subset)))
    fig, ax = plt.subplots(figsize=(max(9, len(subset)*1.4), 5.5), layout="constrained")
    a = ax.bar([i-0.2 for i in x], [r["FFN2_pct"] for r in subset], width=0.4,
               label="FFN Linear 2 / Total", color="#166d7a")
    b = ax.bar([i+0.2 for i in x], [r["PV_pct"] for r in subset], width=0.4,
               label="P @ V / Total", color="#dc8444")
    for bars in (a,b):
        ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Share of dense encoder MACs (%)")
    ax.set_title(f"Transformer encoder MAC shares ({mode.replace('_', ' ')})")
    ax.set_ylim(0, max(r["FFN2_pct"] for r in subset) * 1.25)
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    for ext in formats:
        fig.savefig(out_dir / f"mac_share_{mode}.{ext}", dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--workloads", nargs="+", choices=ALL_TASKS, default=list(ALL_TASKS))
    p.add_argument("--hf-home", type=Path, default=Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser())
    p.add_argument("--datasets-cache", type=str, default=None,
                   help="HF datasets cache directory (usually no need to pass)")
    p.add_argument("--bert-tokenizer", default="bert-base-uncased")
    p.add_argument("--bert-source", choices=("glue", "fixed"), default="glue",
                   help="glue: real validation token lengths; fixed: theoretical BERT length")
    p.add_argument("--max-length", type=positive_int, default=128)
    p.add_argument("--fixed-length", type=positive_int, default=128)
    p.add_argument("--fixed-text-samples", type=positive_int, default=1)
    p.add_argument("--text-samples", type=int, default=0, help="0 means all validation samples")
    p.add_argument("--vision-samples", type=positive_int, default=50000,
                   help="The same 224px resolution is assumed for every image; no images are loaded")
    p.add_argument("--batch-size", type=positive_int, default=8)
    p.add_argument("--tokenize-batch-size", type=positive_int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-reference-configs", action="store_true",
                   help="Use known BERT-base/ViT-base/distilled DeiT-base dimensions; skip config downloads")
    p.add_argument("--allow-download", action="store_true",
                   help="Allow HF to fetch missing config, tokenizer and GLUE files")
    p.add_argument("--out-dir", type=Path, default=Path("results/mac_share"))
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()
    if len(args.workloads) != len(set(args.workloads)):
        p.error("Do not repeat workloads")
    if args.text_samples < 0:
        p.error("--text-samples must be >=0")
    args.hf_home = args.hf_home.expanduser().resolve()
    os.environ["HF_HOME"] = str(args.hf_home)
    os.environ["HF_HUB_CACHE"] = str(args.hf_home / "hub")
    if args.datasets_cache is None:
        args.datasets_cache = str(args.hf_home / "datasets")
    os.environ["HF_DATASETS_CACHE"] = args.datasets_cache
    if not args.allow_download:
        # These variables must be set BEFORE importing HF libraries.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("HF_DATASETS_OFFLINE", None)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary, operators, metadata = [], [], {}
    for name in args.workloads:
        spec = standard_spec(name) if args.use_reference_configs else load_config_spec(name, not args.allow_download)
        if name in TEXT_TASKS:
            title, task, split, columns = TEXT_TASKS[name]
            if args.bert_source == "glue":
                lengths, info = read_glue_lengths(name, args)
                dataset, split = info["dataset"], info["split"]
            else:
                lengths = [args.fixed_length] * args.fixed_text_samples
                dataset, split = "synthetic fixed sequence length", "not applicable"
                info = {"fixed_length": args.fixed_length}
        else:
            title = VISION_TASKS[name][0]
            seq_len = picture_sequence_length(spec)
            lengths = [seq_len] * args.vision_samples
            dataset, split = "ImageNet-1K (resolution/shape only)", "validation (assumed 50k)"
            info = {"resolution": spec.image_size, "patch_size": spec.patch_size,
                    "special_tokens": spec.special_tokens, "sequence_length": seq_len,
                    "note": "No ImageNet image files loaded; dense computation shape is fixed by resolution"}
        aggregate = aggregate_macs(lengths, spec, args.batch_size)
        valid_costs = aggregate["unpadded"][0]
        batch_costs = aggregate["batch_padded"][0]
        notes = ("valid tokens only (ideal padding-free compute)"
                 if name in TEXT_TASKS else "dense encoder, all 224x224 images have same token length")
        for mode, (costs, compute_lengths) in aggregate.items():
            row = summary_row(name, title, spec, dataset, split, mode, costs,
                              compute_lengths, lengths, notes, info)
            if mode == "batch_padded":
                row["padding_MAC_waste_pct"] = round(
                    100 * (sum(batch_costs.values()) - sum(valid_costs.values())) /
                    sum(batch_costs.values()), 6)
            else:
                row["padding_MAC_waste_pct"] = 0.0
            summary.append(row)
            operators.extend(operator_rows(row, costs))
            print(f"{name:10s} {mode:13s} N={row['mean_computed_tokens']:7.2f} "
                  f"FFN2={row['FFN2_pct']:7.3f}% PV={row['PV_pct']:7.3f}% "
                  f"avg={row['avg_GMAC_per_sample']:.5f} GMAC/sample", flush=True)
        metadata[name] = {"config": vars(spec), "input_info": info, "samples": len(lengths),
                          "valid_seq_min": min(lengths), "valid_seq_max": max(lengths),
                          "valid_seq_mean": sum(lengths)/len(lengths)}
    save_csv(args.out_dir / "mac_share_summary.csv", summary)
    save_csv(args.out_dir / "mac_share_by_operator.csv", operators)
    (args.out_dir / "run_metadata.json").write_text(json.dumps({
        "formula": "per layer: 4*N*H^2 + 2*N*H*I + 2*N^2*H",
        "total_definition": "All layers: Q,K,V,attention output proj, FFN1, FFN2, QK^T, P@V."
                            " Excludes embedding, classifier, bias adds, GELU, LayerNorm, softmax, activation quant/dequant, SRAM/DRAM.",
        "unit": "1 MAC = one scalar multiply-accumulate; FLOPs is often approximated as 2*MAC",
        "unpadded": "Each sample computed at its own valid token length",
        "batch_padded": "Every item in a dynamic batch uses the batch maximum length; dense attention does not skip padding computation",
        "batch_size": args.batch_size, "max_length": args.max_length, "bert_source": args.bert_source,
        "hf_home": str(args.hf_home), "models": metadata}, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.no_plot:
        try:
            draw_chart(args.out_dir, summary, "unpadded")
            draw_chart(args.out_dir, summary, "batch_padded")
        except ImportError:
            print("[WARNING] matplotlib unavailable, CSV generated; use --no-plot to suppress", flush=True)
    print(f"Results saved to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
