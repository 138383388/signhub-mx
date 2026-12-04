from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score

from .modules import apply_fake_quantization
from .scheme_registry import build_scheme
from .resume import evaluation_signature, existing_rows, append_and_save
from .utils import dump_json, ensure_dir, set_seed, slugify_model_id


@dataclass
class VisionTrainConfig:
    model_id: str
    dataset_name: str = "cifar10"
    data_dir: str | None = None
    output_root: str = "outputs/vision_baselines"
    epochs: float = 5.0
    learning_rate: float = 5e-5
    train_batch_size: int = 32
    eval_batch_size: int = 64
    weight_decay: float = 0.01
    max_train_samples: int | None = None
    max_eval_samples: int | None = None
    seed: int = 42
    fp16: bool = False
    bf16: bool = False
    force: bool = False


@dataclass
class VisionEvalConfig:
    checkpoint: str
    dataset_name: str
    schemes: list[str]
    data_dir: str | None = None
    output_dir: str = "outputs/vision_results"
    eval_batch_size: int = 64
    max_eval_samples: int | None = None
    collect_stats: bool = True
    seed: int = 42
    include_patterns: list[str] | None = None
    exclude_patterns: list[str] | None = None
    quantize_device: str = "auto"
    resume: bool = False
    subgroup_size: int = 8


def baseline_dir(output_root: str, model_id: str, dataset_name: str) -> Path:
    return Path(output_root) / slugify_model_id(model_id) / dataset_name.replace("/", "__")


def _lazy_vision() -> dict[str, Any]:
    try:
        from datasets import load_dataset
        from torchvision.transforms import (
            CenterCrop,
            Compose,
            Normalize,
            RandomHorizontalFlip,
            RandomResizedCrop,
            Resize,
            ToTensor,
        )
        from transformers import (
            AutoImageProcessor,
            AutoModelForImageClassification,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Vision execution requires packages from requirements.txt. "
            "Run: pip install -e ."
        ) from exc
    return locals()


def _load_raw_dataset(api: dict[str, Any], dataset_name: str, data_dir: str | None) -> Any:
    if dataset_name == "imagefolder":
        if not data_dir:
            raise ValueError("dataset_name='imagefolder' requires --data-dir")
        return api["load_dataset"]("imagefolder", data_dir=data_dir)
    return api["load_dataset"](dataset_name)


def _find_columns(dataset: Any) -> tuple[str, str]:
    columns = set(dataset.column_names)
    image_key = "image" if "image" in columns else "img" if "img" in columns else ""
    if not image_key:
        raise ValueError(f"Could not find an image column in {sorted(columns)}")
    if "label" in columns:
        label_key = "label"
    elif "fine_label" in columns:
        label_key = "fine_label"
    else:
        raise ValueError(f"Could not find a label column in {sorted(columns)}")
    return image_key, label_key


def _processor_size(processor: Any) -> int:
    size = processor.size
    if isinstance(size, dict):
        return int(size.get("height") or size.get("shortest_edge") or size.get("width") or 224)
    return int(size)


def _prepare_vision_dataset(
    dataset_name: str,
    processor: Any,
    *,
    data_dir: str | None,
    max_train_samples: int | None,
    max_eval_samples: int | None,
) -> tuple[Any, Any, list[str], Any]:
    api = _lazy_vision()
    raw = _load_raw_dataset(api, dataset_name, data_dir)
    train_split = "train"
    eval_split = "validation" if "validation" in raw else "test"
    if train_split not in raw or eval_split not in raw:
        raise ValueError(
            f"Dataset requires train and validation/test splits; found {list(raw.keys())}"
        )
    train_ds = raw[train_split]
    eval_ds = raw[eval_split]
    if max_train_samples is not None:
        train_ds = train_ds.select(range(min(max_train_samples, len(train_ds))))
    if max_eval_samples is not None:
        eval_ds = eval_ds.select(range(min(max_eval_samples, len(eval_ds))))

    image_key, label_key = _find_columns(train_ds)
    label_feature = train_ds.features[label_key]
    label_names = list(getattr(label_feature, "names", []) or [])
    if not label_names:
        unique = sorted(set(int(value) for value in train_ds[label_key]))
        label_names = [str(value) for value in unique]

    size = _processor_size(processor)
    mean = processor.image_mean
    std = processor.image_std
    train_transform = api["Compose"](
        [
            api["RandomResizedCrop"](size),
            api["RandomHorizontalFlip"](),
            api["ToTensor"](),
            api["Normalize"](mean=mean, std=std),
        ]
    )
    eval_transform = api["Compose"](
        [
            api["Resize"](size),
            api["CenterCrop"](size),
            api["ToTensor"](),
            api["Normalize"](mean=mean, std=std),
        ]
    )

    def apply_transform(transform: Any):
        def wrapped(examples: dict[str, Any]) -> dict[str, Any]:
            images = examples[image_key]
            if not isinstance(images, list):
                images = [images]
            examples["pixel_values"] = [
                transform(image.convert("RGB")) for image in images
            ]
            labels = examples[label_key]
            examples["labels"] = labels if isinstance(labels, list) else [labels]
            return examples

        return wrapped

    train_ds = train_ds.with_transform(apply_transform(train_transform))
    eval_ds = eval_ds.with_transform(apply_transform(eval_transform))

    def collate_fn(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return {
            "pixel_values": torch.stack([example["pixel_values"] for example in examples]),
            "labels": torch.tensor([example["labels"] for example in examples], dtype=torch.long),
        }

    return train_ds, eval_ds, label_names, collate_fn


def _vision_metrics(prediction: Any) -> dict[str, float]:
    logits, labels = prediction
    if isinstance(logits, tuple):
        logits = logits[0]
    predictions = np.argmax(np.asarray(logits), axis=-1)
    return {"accuracy": float(accuracy_score(np.asarray(labels), predictions))}


def train_vision_baseline(config: VisionTrainConfig) -> Path:
    set_seed(config.seed)
    destination = baseline_dir(config.output_root, config.model_id, config.dataset_name)
    if (destination / "config.json").exists() and not config.force:
        return destination

    api = _lazy_vision()
    processor = api["AutoImageProcessor"].from_pretrained(config.model_id)
    train_ds, eval_ds, label_names, collate_fn = _prepare_vision_dataset(
        config.dataset_name,
        processor,
        data_dir=config.data_dir,
        max_train_samples=config.max_train_samples,
        max_eval_samples=config.max_eval_samples,
    )
    id2label = {index: label for index, label in enumerate(label_names)}
    label2id = {label: index for index, label in id2label.items()}
    model = api["AutoModelForImageClassification"].from_pretrained(
        config.model_id,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    args = api["TrainingArguments"](
        output_dir=str(destination),
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        num_train_epochs=config.epochs,
        weight_decay=config.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_total_limit=1,
        remove_unused_columns=False,
        report_to=[],
        seed=config.seed,
        fp16=config.fp16,
        bf16=config.bf16,
    )
    trainer = api["Trainer"](
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collate_fn,
        compute_metrics=_vision_metrics,
    )
    trainer.train()
    trainer.save_model(str(destination))
    processor.save_pretrained(str(destination))
    return destination


def _move_for_quantization(model: torch.nn.Module, requested: str) -> None:
    if requested == "cpu":
        model.to("cpu")
    elif requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("quantize_device='cuda' requested but CUDA is unavailable")
        model.to("cuda")
    elif requested == "auto":
        if torch.cuda.is_available():
            model.to("cuda")
    else:
        model.to(requested)


def evaluate_vision(config: VisionEvalConfig) -> pd.DataFrame:
    set_seed(config.seed)
    api = _lazy_vision()
    processor = api["AutoImageProcessor"].from_pretrained(config.checkpoint)
    _, eval_ds, _, collate_fn = _prepare_vision_dataset(
        config.dataset_name,
        processor,
        data_dir=config.data_dir,
        max_train_samples=1,
        max_eval_samples=config.max_eval_samples,
    )
    output_dir = ensure_dir(config.output_dir)
    result_path = output_dir / f"{config.dataset_name}__results.csv"
    signature = evaluation_signature(
        runner="vision-finetuned-v3-k", subgroup_size=config.subgroup_size, checkpoint=str(Path(config.checkpoint).resolve()),
        dataset=config.dataset_name, data_dir=config.data_dir,
        eval_batch_size=config.eval_batch_size, max_eval_samples=config.max_eval_samples,
        seed=config.seed, include_patterns=config.include_patterns,
        exclude_patterns=config.exclude_patterns, collect_stats=config.collect_stats,
        quantize_device=config.quantize_device,
    )
    rows = existing_rows(result_path, signature=signature, resume=config.resume)

    for scheme_name in config.schemes:
        if any(row["scheme"] == scheme_name for row in rows):
            print(f"[VISION/{config.dataset_name}] Resume: skip {scheme_name}", flush=True)
            continue
        model = api["AutoModelForImageClassification"].from_pretrained(config.checkpoint)
        _move_for_quantization(model, config.quantize_device)
        scheme = build_scheme(scheme_name, collect_stats=config.collect_stats, subgroup_size=config.subgroup_size)
        applied = apply_fake_quantization(
            model,
            scheme,
            include_patterns=config.include_patterns,
            exclude_patterns=config.exclude_patterns,
        )
        model.eval()
        args = api["TrainingArguments"](
            output_dir=str(output_dir / "trainer_tmp"),
            per_device_eval_batch_size=config.eval_batch_size,
            remove_unused_columns=False,
            report_to=[],
            do_train=False,
            do_eval=True,
            seed=config.seed,
        )
        trainer = api["Trainer"](
            model=model,
            args=args,
            data_collator=collate_fn,
        )
        prediction = trainer.predict(eval_ds)
        metrics = _vision_metrics((prediction.predictions, prediction.label_ids))
        row = {
            "checkpoint": config.checkpoint,
            "dataset": config.dataset_name,
            "scheme": scheme_name,
            "subgroup_size": config.subgroup_size,
            "wrapped_linear_modules": len(applied.wrapped_modules),
            **metrics,
        }
        if config.collect_stats:
            dump_json(
                scheme.collector.to_dict(),
                output_dir / f"{config.dataset_name}__{scheme_name}__stats.json",
            )
        append_and_save(rows, [row], signature=signature, target=result_path)
        del trainer, model, applied, scheme
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    frame = pd.DataFrame(rows)
    frame.to_csv(result_path, index=False)
    with (output_dir / f"{config.dataset_name}__results.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)
    return frame
