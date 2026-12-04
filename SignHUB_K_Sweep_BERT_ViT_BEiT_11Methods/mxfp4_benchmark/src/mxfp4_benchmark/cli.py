from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .glue import (
    GLUEEvalConfig,
    GLUETrainConfig,
    evaluate_glue,
    train_glue_baseline,
)
from .scheme_registry import (
    ABLATION_SCHEMES,
    FULL_ABLATION_SCHEMES,
    LEGACY_ABLATION_SCHEMES,
    DEFAULT_SCHEMES,
    SCHEME_DEFINITIONS,
    build_scheme,
    list_schemes,
)
from .reporting import summarize_results
from .utils import slugify_model_id
from .vision import (
    VisionEvalConfig,
    VisionTrainConfig,
    evaluate_vision,
    train_vision_baseline,
)
from .vision_imagenet import (
    DEFAULT_IMAGENET_MODELS,
    ImageNetEvalConfig,
    evaluate_imagenet,
    list_extended_models,
)


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _scheme_list(value: str) -> list[str]:
    names = []
    for item in _csv(value):
        if item in {"ablation", "full-ablation"}:
            names.extend(FULL_ABLATION_SCHEMES)
        elif item == "legacy-ablation":
            names.extend(LEGACY_ABLATION_SCHEMES)
        elif item in SCHEME_DEFINITIONS:
            names.append(item)
        else:
            raise argparse.ArgumentTypeError(
                f"Unknown scheme {item!r}. Run mxfp4-bench list-schemes."
            )
    if not names:
        raise argparse.ArgumentTypeError("At least one scheme is required.")
    return list(dict.fromkeys(names))


def _add_common_train(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--force", action="store_true")


def _add_common_eval(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--schemes",
        type=_scheme_list,
        default=DEFAULT_SCHEMES,
        help="Comma-separated scheme names or ablation for the revision matrix.",
    )
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-eval-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-stats", action="store_true")
    parser.add_argument("--include-patterns", type=_csv)
    parser.add_argument("--exclude-patterns", type=_csv)
    parser.add_argument("--quantize-device", default="auto")
    parser.add_argument("--resume", action="store_true", help="Skip completed schemes for an identical evaluation signature.")
    parser.add_argument("--subgroup-size", type=int, choices=[4, 8, 16, 32], default=8,
                        help="SignHUB metadata subgroup size K; shared MX scale block stays 32.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mxfp4-bench",
        description="Fine-tune and evaluate BERT/ViT/DeiT with MXFP4 variants.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-schemes", help="Print available quantization schemes.")
    sub.add_parser("smoke-test", help="Run quantizer shape/finite-value checks.")
    sub.add_parser("list-extended-models", help="Print pretrained ImageNet model aliases.")
    summarize = sub.add_parser("summarize", help="Merge result CSVs and compute differences versus MXFP4 and FP32.")
    summarize.add_argument("--input-root", required=True)
    summarize.add_argument("--output", default="outputs/summary.csv")
    summarize.add_argument("--wide-output", help="Wide-format CSV (default: <output>_wide.csv).")

    glue_train = sub.add_parser("glue-train", help="Fine-tune one FP32 GLUE baseline.")
    glue_train.add_argument("--model", required=True)
    glue_train.add_argument("--task", required=True)
    glue_train.add_argument("--output-root", default="outputs/glue_baselines")
    glue_train.add_argument("--max-length", type=int, default=256)
    _add_common_train(glue_train)

    glue_eval = sub.add_parser("glue-eval", help="Evaluate one fine-tuned GLUE checkpoint.")
    glue_eval.add_argument("--checkpoint", required=True)
    glue_eval.add_argument("--task", required=True)
    glue_eval.add_argument("--output-dir", default="outputs/glue_results")
    glue_eval.add_argument("--max-length", type=int, default=256)
    _add_common_eval(glue_eval)

    glue_suite = sub.add_parser(
        "glue-suite", help="Train missing baselines and evaluate a model/task matrix."
    )
    glue_suite.add_argument(
        "--models", type=_csv, default=["bert-base-uncased", "bert-large-uncased"]
    )
    glue_suite.add_argument(
        "--tasks", type=_csv, default=["sst2", "qnli", "mrpc", "rte", "cola", "mnli", "stsb", "qqp"]
    )
    glue_suite.add_argument("--baseline-root", default="outputs/glue_baselines")
    glue_suite.add_argument("--results-root", default="outputs/glue_results")
    glue_suite.add_argument("--max-length", type=int, default=256)
    _add_common_train(glue_suite)
    glue_suite.add_argument(
        "--schemes", type=_scheme_list, default=DEFAULT_SCHEMES, help="Comma-separated schemes or the ablation preset."
    )
    glue_suite.add_argument("--no-stats", action="store_true")
    glue_suite.add_argument("--quantize-device", default="auto")
    glue_suite.add_argument("--resume", action="store_true")
    glue_suite.add_argument("--subgroup-size", type=int, choices=[4, 8, 16, 32], default=8)

    vision_train = sub.add_parser("vision-train", help="Fine-tune one ViT/DeiT baseline.")
    vision_train.add_argument("--model", required=True)
    vision_train.add_argument("--dataset", default="cifar10")
    vision_train.add_argument("--data-dir")
    vision_train.add_argument("--output-root", default="outputs/vision_baselines")
    _add_common_train(vision_train)

    vision_eval = sub.add_parser("vision-eval", help="Evaluate one ViT/DeiT checkpoint.")
    vision_eval.add_argument("--checkpoint", required=True)
    vision_eval.add_argument("--dataset", default="cifar10")
    vision_eval.add_argument("--data-dir")
    vision_eval.add_argument("--output-dir", default="outputs/vision_results")
    _add_common_eval(vision_eval)

    vision_suite = sub.add_parser(
        "vision-suite", help="Train missing ViT/DeiT baselines and evaluate schemes."
    )
    vision_suite.add_argument(
        "--models",
        type=_csv,
        default=[
            "google/vit-base-patch16-224-in21k",
            "facebook/deit-base-patch16-224",
        ],
    )
    vision_suite.add_argument("--dataset", default="cifar10")
    vision_suite.add_argument("--data-dir")
    vision_suite.add_argument("--baseline-root", default="outputs/vision_baselines")
    vision_suite.add_argument("--results-root", default="outputs/vision_results")
    _add_common_train(vision_suite)
    vision_suite.add_argument("--schemes", type=_scheme_list, default=DEFAULT_SCHEMES)
    vision_suite.add_argument("--no-stats", action="store_true")
    vision_suite.add_argument("--quantize-device", default="auto")
    vision_suite.add_argument("--resume", action="store_true")
    vision_suite.add_argument("--subgroup-size", type=int, choices=[4, 8, 16, 32], default=8)

    imagenet_eval = sub.add_parser(
        "imagenet-eval",
        help="Evaluate one pretrained encoder on a local ImageNet-1K validation folder.",
    )
    imagenet_eval.add_argument("--model", required=True)
    imagenet_eval.add_argument("--data-dir", required=True)
    imagenet_eval.add_argument("--local-models-root")
    imagenet_eval.add_argument("--output-dir", default="outputs/imagenet_results")
    imagenet_eval.add_argument("--schemes", type=_scheme_list, default=DEFAULT_SCHEMES)
    imagenet_eval.add_argument("--eval-batch-size", type=int, default=64)
    imagenet_eval.add_argument("--num-workers", type=int, default=4)
    imagenet_eval.add_argument("--max-eval-samples", type=int)
    imagenet_eval.add_argument("--seed", type=int, default=42)
    imagenet_eval.add_argument("--no-stats", action="store_true")
    imagenet_eval.add_argument("--include-patterns", type=_csv)
    imagenet_eval.add_argument("--exclude-patterns", type=_csv)
    imagenet_eval.add_argument("--device", default="auto")
    imagenet_eval.add_argument("--conformer-repo")
    imagenet_eval.add_argument("--conformer-weights")
    imagenet_eval.add_argument("--require-local-checkpoints", action="store_true",
                               help="Fail instead of silently evaluating downloaded pretrained model weights.")
    imagenet_eval.add_argument("--resume", action="store_true")
    imagenet_eval.add_argument("--subgroup-size", type=int, choices=[4, 8, 16, 32], default=8)

    imagenet_suite = sub.add_parser(
        "imagenet-suite",
        help="Evaluate encoders on the same local ImageNet validation set.",
    )
    imagenet_suite.add_argument(
        "--models",
        type=_csv,
        default=DEFAULT_IMAGENET_MODELS,
    )
    imagenet_suite.add_argument("--data-dir", required=True)
    imagenet_suite.add_argument("--local-models-root")
    imagenet_suite.add_argument("--results-root", default="outputs/imagenet_results")
    imagenet_suite.add_argument("--schemes", type=_scheme_list, default=DEFAULT_SCHEMES)
    imagenet_suite.add_argument("--eval-batch-size", type=int, default=64)
    imagenet_suite.add_argument("--num-workers", type=int, default=4)
    imagenet_suite.add_argument("--max-eval-samples", type=int)
    imagenet_suite.add_argument("--seed", type=int, default=42)
    imagenet_suite.add_argument("--no-stats", action="store_true")
    imagenet_suite.add_argument("--include-patterns", type=_csv)
    imagenet_suite.add_argument("--exclude-patterns", type=_csv)
    imagenet_suite.add_argument("--device", default="auto")
    imagenet_suite.add_argument("--conformer-repo")
    imagenet_suite.add_argument("--conformer-weights")
    imagenet_suite.add_argument("--require-local-checkpoints", action="store_true")
    imagenet_suite.add_argument("--resume", action="store_true")
    imagenet_suite.add_argument("--subgroup-size", type=int, choices=[4, 8, 16, 32], default=8)
    k_sweep = sub.add_parser("k-sweep", help="Run 11 SignHUB schemes at K=4/8/16/32 on fine-tuned checkpoints from JSON.")
    k_sweep.add_argument("--config", required=True, help="JSON manifest listing BERT / ViT / BEiT checkpoints")
    k_sweep.add_argument("--output-root", help="Override output_root in config")
    k_sweep.add_argument("--resume", action="store_true", help="Resume each model/K safely")
    k_sweep.add_argument("--dry-run", action="store_true", help="Print planned evaluations without loading models")
    k_sweep.add_argument("--no-plots", action="store_true", help="Only output result CSV tables")
    k_sweep.add_argument("--summarize-only", action="store_true", help="Regenerate summaries/plots from saved CSVs without inference")
    k_sweep.add_argument("--only", help="Comma-separated model names from the config")
    return parser


def _smoke_test() -> None:
    x = torch.randn(5, 70)
    for name in list_schemes():
        scheme = build_scheme(name, collect_stats=True)
        for kind, quantizer in (
            ("activation", scheme.activation_quantizer),
            ("weight", scheme.weight_quantizer),
        ):
            if quantizer is None:
                continue
            result = quantizer.quantize(x, name="smoke", kind=kind)
            if result.tensor.shape != x.shape:
                raise AssertionError(f"{name}/{kind}: shape mismatch")
            if not torch.isfinite(result.tensor).all():
                raise AssertionError(f"{name}/{kind}: non-finite output")
        print(f"[OK] {name}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.command == "k-sweep":
        from .k_sweep import run_from_config
        run_from_config(
            args.config, output_root=args.output_root, resume=args.resume,
            dry_run=args.dry_run, make_plots=not args.no_plots,
            only_models=_csv(args.only) if args.only else None,
            summarize_only=args.summarize_only,
        )
        return

    if args.command == "list-schemes":
        for name, description in list_schemes().items():
            print(f"{name:30s} {description}")
        return
    if args.command == "smoke-test":
        _smoke_test()
        return
    if args.command == "list-extended-models":
        for name, description in list_extended_models().items():
            print(f"{name:34s} {description}")
        return
    if args.command == "summarize":
        frame = summarize_results(args.input_root, args.output, wide_output=args.wide_output)
        print(frame.to_string(index=False))
        return

    if args.command == "glue-train":
        destination = train_glue_baseline(
            GLUETrainConfig(
                model_id=args.model,
                task=args.task,
                output_root=args.output_root,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                train_batch_size=args.train_batch_size,
                eval_batch_size=args.eval_batch_size,
                max_length=args.max_length,
                max_train_samples=args.max_train_samples,
                max_eval_samples=args.max_eval_samples,
                seed=args.seed,
                fp16=args.fp16,
                bf16=args.bf16,
                force=args.force,
            )
        )
        print(destination)
        return

    if args.command == "glue-eval":
        frame = evaluate_glue(
            GLUEEvalConfig(
                checkpoint=args.checkpoint,
                task=args.task,
                schemes=args.schemes,
                output_dir=args.output_dir,
                eval_batch_size=args.eval_batch_size,
                max_length=args.max_length,
                max_eval_samples=args.max_eval_samples,
                collect_stats=not args.no_stats,
                seed=args.seed,
                include_patterns=args.include_patterns,
                exclude_patterns=args.exclude_patterns,
                quantize_device=args.quantize_device,
                resume=args.resume,
                subgroup_size=args.subgroup_size,
            )
        )
        print(frame.to_string(index=False))
        return

    if args.command == "glue-suite":
        for model_id in args.models:
            for task in args.tasks:
                checkpoint = train_glue_baseline(
                    GLUETrainConfig(
                        model_id=model_id,
                        task=task,
                        output_root=args.baseline_root,
                        epochs=args.epochs,
                        learning_rate=args.learning_rate,
                        train_batch_size=args.train_batch_size,
                        eval_batch_size=args.eval_batch_size,
                        max_length=args.max_length,
                        max_train_samples=args.max_train_samples,
                        max_eval_samples=args.max_eval_samples,
                        seed=args.seed,
                        fp16=args.fp16,
                        bf16=args.bf16,
                        force=args.force,
                    )
                )
                result_dir = Path(args.results_root) / slugify_model_id(model_id)
                frame = evaluate_glue(
                    GLUEEvalConfig(
                        checkpoint=str(checkpoint),
                        task=task,
                        schemes=args.schemes,
                        output_dir=str(result_dir),
                        eval_batch_size=args.eval_batch_size,
                        max_length=args.max_length,
                        max_eval_samples=args.max_eval_samples,
                        collect_stats=not args.no_stats,
                        seed=args.seed,
                        quantize_device=args.quantize_device,
                        resume=args.resume,
                        subgroup_size=args.subgroup_size,
                    )
                )
                print(frame.to_string(index=False))
        return

    if args.command == "vision-train":
        destination = train_vision_baseline(
            VisionTrainConfig(
                model_id=args.model,
                dataset_name=args.dataset,
                data_dir=args.data_dir,
                output_root=args.output_root,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                train_batch_size=args.train_batch_size,
                eval_batch_size=args.eval_batch_size,
                max_train_samples=args.max_train_samples,
                max_eval_samples=args.max_eval_samples,
                seed=args.seed,
                fp16=args.fp16,
                bf16=args.bf16,
                force=args.force,
            )
        )
        print(destination)
        return

    if args.command == "vision-eval":
        frame = evaluate_vision(
            VisionEvalConfig(
                checkpoint=args.checkpoint,
                dataset_name=args.dataset,
                data_dir=args.data_dir,
                schemes=args.schemes,
                output_dir=args.output_dir,
                eval_batch_size=args.eval_batch_size,
                max_eval_samples=args.max_eval_samples,
                collect_stats=not args.no_stats,
                seed=args.seed,
                include_patterns=args.include_patterns,
                exclude_patterns=args.exclude_patterns,
                quantize_device=args.quantize_device,
                resume=args.resume,
                subgroup_size=args.subgroup_size,
            )
        )
        print(frame.to_string(index=False))
        return

    if args.command == "vision-suite":
        for model_id in args.models:
            checkpoint = train_vision_baseline(
                VisionTrainConfig(
                    model_id=model_id,
                    dataset_name=args.dataset,
                    data_dir=args.data_dir,
                    output_root=args.baseline_root,
                    epochs=args.epochs,
                    learning_rate=args.learning_rate,
                    train_batch_size=args.train_batch_size,
                    eval_batch_size=args.eval_batch_size,
                    max_train_samples=args.max_train_samples,
                    max_eval_samples=args.max_eval_samples,
                    seed=args.seed,
                    fp16=args.fp16,
                    bf16=args.bf16,
                    force=args.force,
                )
            )
            result_dir = Path(args.results_root) / slugify_model_id(model_id)
            frame = evaluate_vision(
                VisionEvalConfig(
                    checkpoint=str(checkpoint),
                    dataset_name=args.dataset,
                    data_dir=args.data_dir,
                    schemes=args.schemes,
                    output_dir=str(result_dir),
                    eval_batch_size=args.eval_batch_size,
                    max_eval_samples=args.max_eval_samples,
                    collect_stats=not args.no_stats,
                    seed=args.seed,
                    quantize_device=args.quantize_device,
                    resume=args.resume,
                    subgroup_size=args.subgroup_size,
                )
            )
            print(frame.to_string(index=False))
        return

    if args.command == "imagenet-eval":
        frame = evaluate_imagenet(
            ImageNetEvalConfig(
                model=args.model,
                data_dir=args.data_dir,
                schemes=args.schemes,
                output_dir=args.output_dir,
                local_models_root=args.local_models_root,
                eval_batch_size=args.eval_batch_size,
                num_workers=args.num_workers,
                max_eval_samples=args.max_eval_samples,
                collect_stats=not args.no_stats,
                seed=args.seed,
                include_patterns=args.include_patterns,
                exclude_patterns=args.exclude_patterns,
                device=args.device,
                conformer_repo=args.conformer_repo,
                conformer_weights=args.conformer_weights,
                require_local_checkpoints=args.require_local_checkpoints,
                resume=args.resume,
                subgroup_size=args.subgroup_size,
            )
        )
        print(frame.to_string(index=False))
        return

    if args.command == "imagenet-suite":
        frames = []
        for model_name in args.models:
            model_output = Path(args.results_root) / slugify_model_id(model_name)
            frame = evaluate_imagenet(
                ImageNetEvalConfig(
                    model=model_name,
                    data_dir=args.data_dir,
                    schemes=args.schemes,
                    output_dir=str(model_output),
                    local_models_root=args.local_models_root,
                    eval_batch_size=args.eval_batch_size,
                    num_workers=args.num_workers,
                    max_eval_samples=args.max_eval_samples,
                    collect_stats=not args.no_stats,
                    seed=args.seed,
                    include_patterns=args.include_patterns,
                    exclude_patterns=args.exclude_patterns,
                    device=args.device,
                    conformer_repo=args.conformer_repo,
                    conformer_weights=args.conformer_weights,
                    require_local_checkpoints=args.require_local_checkpoints,
                    resume=args.resume,
                    subgroup_size=args.subgroup_size,
                )
            )
            frames.append(frame)
            print(frame.to_string(index=False))
        if frames:
            import pandas as pd
            merged = pd.concat(frames, ignore_index=True)
            root = Path(args.results_root)
            root.mkdir(parents=True, exist_ok=True)
            merged.to_csv(root / "extended_imagenet_summary.csv", index=False)
        return

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()
