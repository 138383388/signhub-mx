from __future__ import annotations

import argparse
import gc
import json
import re
from dataclasses import dataclass
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from typing import Any

from llm_experiments.protocol import (
    HUB_GROUP_SIZES, HUB_SWEEP_METHODS, METHODS, MODELS, PPL_TASKS,
    PRIMARY_METRICS, PROTOCOL_VERSION, TRACKS, hub_configuration,
)
from llm_experiments.reporting import read_json, summarize, write_json


@dataclass(frozen=True)
class ModelSpec:
    name: str
    source: str
    revision: str


def _model_spec(text: str) -> ModelSpec:
    name, equals, source = text.partition("=")
    if not equals and name.lower() in MODELS:
        name = name.lower()
        return ModelSpec(name, *MODELS[name])
    if not equals:
        source = name
        name = Path(source).name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}", name) or not source:
        raise argparse.ArgumentTypeError("Use a model alias, Hub ID, or NAME=/path/to/model.")
    path = Path(source).expanduser()
    if path.is_dir():
        source = str(path.resolve())
    elif path.is_absolute() or source.startswith((".", "~")) or path.exists():
        raise argparse.ArgumentTypeError(f"Local checkpoint directory not found: {path}")
    revision = next(
        (revision for model, revision in MODELS.values() if model.lower() == source.lower()),
        "main",
    )
    return ModelSpec(name, source, revision)


def _selection(text: str, choices: dict[str, Any]) -> list[str]:
    selected = list(dict.fromkeys(item.strip() for item in text.split(",") if item.strip()))
    if not selected or any(item not in choices for item in selected):
        raise argparse.ArgumentTypeError(f"Choose from {', '.join(choices)}.")
    return selected


def _file_provenance(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _local_checkpoint_files(source: str) -> list[dict[str, Any]]:
    path = Path(source)
    if not path.is_dir():
        return []
    suffixes = {".bin", ".safetensors", ".json", ".model", ".txt"}
    return [
        _file_provenance(file)
        for file in sorted(path.iterdir())
        if file.is_file() and file.suffix in suffixes
    ]


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _input_provenance(run_dir: Path, task: str, info: dict[str, Any]) -> None:
    path = run_dir / "inputs" / f"{task}.json"
    if path.is_file():
        if read_json(path) != info:
            raise RuntimeError(
                f"Input data for {task} changed since {path} was created. Use a new --output-dir."
            )
    else:
        write_json(path, info)


def _run_method(
    *,
    spec: ModelSpec,
    revision: str,
    args: argparse.Namespace,
    device: Any,
    tokenizer: Any,
    track: str,
    method: str,
    tasks: list[str],
    run_dir: Path,
    run_id: str,
    ppl_inputs: dict[str, tuple[Any, dict[str, Any]]],
    task_manager: Any,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    from llm_experiments.evaluation import downstream_input, evaluate_downstream, evaluate_ppl
    from llm_experiments.model_quant import apply_llm_quantization

    print(f"[{spec.name}/{track}/{method}] Loading FP16 checkpoint and preparing quantization", flush=True)
    model, loading_info = AutoModelForCausalLM.from_pretrained(
        spec.source,
        revision=revision,
        local_files_only=args.local_files_only,
        dtype=torch.float16,
        device_map={"": str(device)},
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    if loading_info.get("missing_keys") or loading_info.get("mismatched_keys"):
        raise RuntimeError(f"Incomplete checkpoint {spec.source}: {loading_info}")
    model.eval()
    coverage = apply_llm_quantization(
        model, method=method, track=track, chunk_elements=args.chunk_elements
    )
    write_json(run_dir / "coverage" / f"{track}--{method}.json", coverage)

    lm = None
    for task in tasks:
        print(f"[{spec.name}/{track}/{method}] {task}", flush=True)
        if task in PPL_TASKS:
            tokens, data_info = ppl_inputs[task]
            metrics = evaluate_ppl(
                model,
                tokens,
                device=device,
                context_length=args.context_length,
                stride=args.ppl_stride,
            )
            count = metrics["scored_tokens"]
        else:
            if lm is None:
                from lm_eval.models.huggingface import HFLM

                lm = HFLM(
                    pretrained=model,
                    tokenizer=tokenizer,
                    backend="causal",
                    max_length=args.context_length,
                    batch_size=args.batch_size,
                    softmax_dtype=torch.float32,
                )
            harness_task = task_manager.load_task_or_group([task])[task]
            fewshot = args.gsm8k_fewshot if task == "gsm8k" else args.mc_fewshot
            data_info = downstream_input(harness_task, fewshot)
            _input_provenance(run_dir, task, data_info)
            metrics, count = evaluate_downstream(
                lm,
                task_manager,
                harness_task,
                fewshot=fewshot,
                max_new_tokens=args.gsm8k_max_new_tokens,
                limit=args.task_limit,
                seed=args.seed,
            )

        metric = PRIMARY_METRICS[task]
        row = {
            "model": spec.name,
            "run_id": run_id,
            "track": track,
            "method": method,
            "precision": f"W{16 if method == 'fp16' else 4}A{16 if track == 'weight-only' else 4}",
            "weight_format": "FP16" if method == "fp16" else METHODS[method],
            "activation_format": TRACKS[track],
            **hub_configuration(method),
            "task": task,
            "primary_metric": metric,
            "n_eval": count,
            "data": data_info,
            "metrics": metrics,
        }
        write_json(run_dir / track / method / f"{task}.json", row)
        print(f"[{spec.name}/{track}/{method}] {task} {metric}={metrics[metric]:.6f} (n={count})", flush=True)


def _run_model(spec: ModelSpec, args: argparse.Namespace, device: Any) -> None:
    import torch
    from transformers import AutoConfig, AutoTokenizer

    from llm_experiments.evaluation import prepare_ppl_input

    requested_revision = args.revision or spec.revision
    config = AutoConfig.from_pretrained(
        spec.source, revision=requested_revision, local_files_only=args.local_files_only
    )
    if getattr(config, "quantization_config", None):
        raise ValueError(f"{spec.source} is already quantized. Use its original checkpoint.")
    if getattr(config, "is_encoder_decoder", False):
        raise ValueError(f"{spec.source} is an encoder-decoder model. Use a causal LLM.")
    capacity = getattr(config, "max_position_embeddings", None)
    if isinstance(capacity, int) and args.context_length > capacity:
        raise ValueError(f"{spec.name} supports {capacity} positions. Lower --context-length.")

    revision = getattr(config, "_commit_hash", None) or requested_revision
    ppl_files = {"wikitext2": args.wikitext_file, "c4": args.c4_file}
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "hub_sweep_protocol": {
            "scale_block_size": 32,
            "scale_multiplier": 1.0,
            "weight_grid_selection": "per_group_mse_standard_or_hub",
            "tie_breaking": "standard_on_equal_mse",
        },
        "model": spec.name,
        "source": spec.source,
        "revision": revision,
        "checkpoint_files": _local_checkpoint_files(spec.source),
        "dtype": "float16",
        "device_type": device.type,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "versions": {
            package: _package_version(package)
            for package in ("torch", "transformers", "datasets", "lm_eval", "accelerate")
        },
        "context_length": args.context_length,
        "ppl_stride": args.ppl_stride,
        "wikitext_tokens": args.wikitext_tokens,
        "c4_tokens": args.c4_tokens,
        "ppl_files": {
            task: _file_provenance(path) for task, path in ppl_files.items() if path is not None
        },
        "batch_size": args.batch_size,
        "task_limit": args.task_limit,
        "mc_fewshot": args.mc_fewshot,
        "gsm8k_fewshot": args.gsm8k_fewshot,
        "gsm8k_max_new_tokens": args.gsm8k_max_new_tokens,
        "seed": args.seed,
    }
    run_id = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    run_dir = args.output_dir / "runs" / f"{spec.name}-{run_id[:12]}"
    write_json(run_dir / "manifest.json", manifest)
    pending = {
        (track, method): [
            task
            for task in args.tasks
            if not (run_dir / track / method / f"{task}.json").is_file()
        ]
        for track in args.tracks
        for method in args.methods
    }
    pending_tasks = {task for tasks in pending.values() for task in tasks}
    if not pending_tasks:
        print(f"[{spec.name}] All selected cases already completed.", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(
        spec.source, revision=revision, local_files_only=args.local_files_only
    )
    ppl_inputs = {}
    for task in PPL_TASKS:
        if task in pending_tasks:
            print(f"[{spec.name}] Preparing {task} tokens", flush=True)
            token_limit = args.wikitext_tokens if task == "wikitext2" else args.c4_tokens
            tokens, info = prepare_ppl_input(
                task, tokenizer, local_file=ppl_files[task], token_limit=token_limit
            )
            _input_provenance(run_dir, task, info)
            ppl_inputs[task] = tokens, info

    task_manager = None
    if pending_tasks.difference(PPL_TASKS):
        from lm_eval.tasks import TaskManager

        task_manager = TaskManager()
    for (track, method), tasks in pending.items():
        if not tasks:
            continue
        _run_method(
            spec=spec, revision=revision, args=args, device=device, tokenizer=tokenizer,
            track=track, method=method, tasks=tasks, run_dir=run_dir, run_id=run_id,
            ppl_inputs=ppl_inputs, task_manager=task_manager,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the LLM adaptive HUB-only group-size ablation.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run or resume the selected experiments.")
    run.add_argument("--model", action="append", type=_model_spec,
                     help="Repeat an alias, Hub ID, or NAME=/path. Default: all three paper models.")
    run.add_argument("--revision", help="Override the Hub revision for selected model IDs.")
    run.add_argument("--local-files-only", action="store_true", help="Load models from disk/cache.")
    run.add_argument("--tracks", type=lambda text: _selection(text, TRACKS),
                     default=["weight-only"], help="weight-only,w4a4")
    run.add_argument("--methods", type=lambda text: _selection(text, METHODS),
                     help="Optional explicit method list. Default: HUB-only cases selected by --hub-group-sizes.")
    run.add_argument("--hub-group-sizes", "--block-sizes", nargs="+", type=int,
                     choices=HUB_GROUP_SIZES, default=list(HUB_GROUP_SIZES),
                     help="Adaptive standard/HUB selection group sizes. The outer scale block stays at 32.")
    run.add_argument("--tasks", type=lambda text: _selection(text, PRIMARY_METRICS),
                     default=list(PRIMARY_METRICS),
                     help="wikitext2,c4,hellaswag,arc_challenge,arc_easy,gsm8k")
    run.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    run.add_argument("--output-dir", type=Path, default=Path("outputs/hub_group_sweep"))
    run.add_argument("--context-length", type=int, default=2048)
    run.add_argument("--ppl-stride", type=int, help="Default: half of context length.")
    run.add_argument("--wikitext-tokens", type=int, default=0, help="0 means full test split.")
    run.add_argument("--c4-tokens", type=int, default=262144)
    run.add_argument("--wikitext-file", type=Path, help="Optional local test corpus.")
    run.add_argument("--c4-file", type=Path, help="Optional local validation corpus.")
    run.add_argument("--batch-size", type=int, default=1, help="Downstream task batch size.")
    run.add_argument("--task-limit", type=int, help="Limit examples for each downstream task.")
    run.add_argument("--mc-fewshot", type=int, default=0)
    run.add_argument("--gsm8k-fewshot", type=int, default=5)
    run.add_argument("--gsm8k-max-new-tokens", type=int, default=512)
    run.add_argument("--chunk-elements", type=int, default=1048576,
                     help="Maximum elements per fake-quant chunk, with at least one whole row.")
    run.add_argument("--seed", type=int, default=42)
    summary = commands.add_parser("summarize", help="Rebuild CSV and Markdown from completed cases.")
    summary.add_argument("--output-dir", type=Path, default=Path("outputs/hub_group_sweep"))
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir.expanduser()
    if args.command == "run":
        import torch

        if len(set(args.hub_group_sizes)) != len(args.hub_group_sizes):
            parser.error("--hub-group-sizes must list each size at most once.")
        if args.methods is None:
            args.methods = [HUB_SWEEP_METHODS[k] for k in sorted(args.hub_group_sizes)]
        if args.ppl_stride is None:
            args.ppl_stride = args.context_length // 2
        if not 1 <= args.ppl_stride < args.context_length:
            parser.error("Require 1 <= --ppl-stride < --context-length.")
        if args.wikitext_tokens == 1 or args.wikitext_tokens < 0 or args.c4_tokens < 2:
            parser.error("Use 0 or at least 2 for --wikitext-tokens, and at least 2 for --c4-tokens.")
        if args.batch_size < 1 or args.chunk_elements < 1:
            parser.error("Batch size and chunk elements must be positive.")
        if args.task_limit is not None and args.task_limit < 1:
            parser.error("Task limit must be positive.")
        if min(args.mc_fewshot, args.gsm8k_fewshot, args.seed) < 0 or args.seed >= 2**32:
            parser.error("Few-shot counts must be nonnegative and seed must be in [0, 2**32).")
        if "gsm8k" in args.tasks and not 0 < args.gsm8k_max_new_tokens < args.context_length:
            parser.error("Require 0 < --gsm8k-max-new-tokens < --context-length.")
        for path in (args.wikitext_file, args.c4_file):
            if path is not None and not path.expanduser().is_file():
                parser.error(f"Corpus file not found: {path}")
        args.wikitext_file = args.wikitext_file.expanduser().resolve() if args.wikitext_file else None
        args.c4_file = args.c4_file.expanduser().resolve() if args.c4_file else None

        models = args.model or [_model_spec(name) for name in MODELS]
        if len({model.name for model in models}) != len(models):
            parser.error("Use a distinct name for each --model.")
        if args.device == "auto":
            args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        device = torch.device(args.device)
        if device.type not in {"cpu", "cuda"}:
            parser.error("Use a CPU or CUDA device.")
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("Requested CUDA device is unavailable.")

        for model in models:
            _run_model(model, args, device)

    total = summarize(args.output_dir)
    print(f"{total} completed cases. Summary: {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
