from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from inspect import signature
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from .modules import apply_fake_quantization
from .scheme_registry import build_scheme
from .resume import evaluation_signature, existing_rows, append_and_save
from .utils import dump_json, ensure_dir, set_seed, slugify_model_id

GLUE_TASKS = (
    "cola",
    "sst2",
    "mrpc",
    "stsb",
    "qqp",
    "mnli",
    "qnli",
    "rte",
    "wnli",
)

TASK_TO_KEYS: dict[str, tuple[str, str | None]] = {
    "cola": ("sentence", None),
    "sst2": ("sentence", None),
    "mrpc": ("sentence1", "sentence2"),
    "stsb": ("sentence1", "sentence2"),
    "qqp": ("question1", "question2"),
    "mnli": ("premise", "hypothesis"),
    "qnli": ("question", "sentence"),
    "rte": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}

PRIMARY_METRIC = {
    "cola": "matthews_correlation",
    "sst2": "accuracy",
    "mrpc": "f1",
    "stsb": "pearson",
    "qqp": "f1",
    "mnli": "accuracy",
    "qnli": "accuracy",
    "rte": "accuracy",
    "wnli": "accuracy",
}


@dataclass
class GLUETrainConfig:
    model_id: str
    task: str
    output_root: str = "outputs/glue_baselines"
    epochs: float = 3.0
    learning_rate: float = 2e-5
    train_batch_size: int = 16
    eval_batch_size: int = 32
    weight_decay: float = 0.01
    max_length: int = 256
    max_train_samples: int | None = None
    max_eval_samples: int | None = None
    seed: int = 42
    fp16: bool = False
    bf16: bool = False
    force: bool = False


@dataclass
class GLUEEvalConfig:
    checkpoint: str
    task: str
    schemes: list[str]
    output_dir: str = "outputs/glue_results"
    eval_batch_size: int = 32
    max_length: int = 256
    max_eval_samples: int | None = None
    collect_stats: bool = True
    seed: int = 42
    include_patterns: list[str] | None = None
    exclude_patterns: list[str] | None = None
    quantize_device: str = "auto"
    resume: bool = False
    subgroup_size: int = 8


def baseline_dir(output_root: str, model_id: str, task: str) -> Path:
    return Path(output_root) / slugify_model_id(model_id) / task


def _lazy_transformers() -> dict[str, Any]:
    try:
        from datasets import load_dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover - depends on optional runtime
        raise RuntimeError(
            "GLUE execution requires packages from requirements.txt. "
            "Run: pip install -e ."
        ) from exc
    return {
        "load_dataset": load_dataset,
        "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
        "AutoTokenizer": AutoTokenizer,
        "DataCollatorWithPadding": DataCollatorWithPadding,
        "Trainer": Trainer,
        "TrainingArguments": TrainingArguments,
    }


def _prepare_glue_dataset(
    task: str,
    tokenizer: Any,
    *,
    max_length: int,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
) -> tuple[Any, list[str] | None]:
    if task not in GLUE_TASKS:
        raise ValueError(f"Unsupported GLUE task: {task}")
    api = _lazy_transformers()
    raw = api["load_dataset"]("glue", task)
    sentence1_key, sentence2_key = TASK_TO_KEYS[task]

    def preprocess(examples: dict[str, list[Any]]) -> dict[str, Any]:
        args = (examples[sentence1_key],)
        if sentence2_key is not None:
            args += (examples[sentence2_key],)
        return tokenizer(
            *args,
            padding=False,
            max_length=max_length,
            truncation=True,
        )

    tokenized = raw.map(preprocess, batched=True, desc=f"Tokenizing GLUE/{task}")
    if max_train_samples is not None and "train" in tokenized:
        tokenized["train"] = tokenized["train"].select(
            range(min(max_train_samples, len(tokenized["train"])))
        )
    if max_eval_samples is not None:
        for split in ("validation", "validation_matched", "validation_mismatched", "test"):
            if split in tokenized:
                tokenized[split] = tokenized[split].select(
                    range(min(max_eval_samples, len(tokenized[split])))
                )

    label_names: list[str] | None = None
    if task != "stsb":
        feature = raw["train"].features["label"]
        label_names = list(getattr(feature, "names", []) or [])
    return tokenized, label_names


def _normalized_label_name(name: str) -> str:
    value = name.lower().strip().replace("-", "_").replace(" ", "_")
    aliases = {
        "contradictory": "contradiction",
        "entails": "entailment",
        "neutrality": "neutral",
    }
    return aliases.get(value, value)


def align_logits_to_dataset_labels(
    logits: np.ndarray,
    *,
    id2label: dict[int | str, str] | None,
    dataset_label_names: list[str] | None,
) -> np.ndarray:
    """Reorder logits by semantic label names when an external checkpoint differs.

    Generic labels such as ``LABEL_0`` are left untouched. This fixes the
    common MNLI mismatch between GLUE's
    [entailment, neutral, contradiction] order and some TextAttack models.
    """

    if not id2label or not dataset_label_names or logits.ndim != 2:
        return logits
    source: list[str] = []
    for index in range(logits.shape[1]):
        raw = id2label.get(index, id2label.get(str(index), f"LABEL_{index}"))
        normalized = _normalized_label_name(str(raw))
        if normalized.startswith("label_"):
            return logits
        source.append(normalized)
    target = [_normalized_label_name(name) for name in dataset_label_names]
    if set(source) != set(target):
        return logits
    order = [source.index(label) for label in target]
    return logits[:, order]


def compute_glue_metrics(
    task: str,
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    id2label: dict[int | str, str] | None = None,
    dataset_label_names: list[str] | None = None,
) -> dict[str, float]:
    if task == "stsb":
        predictions = np.squeeze(logits)
        pearson = float(pearsonr(predictions, labels).statistic)
        spearman = float(spearmanr(predictions, labels).statistic)
        return {
            "pearson": pearson,
            "spearmanr": spearman,
            "combined_score": (pearson + spearman) / 2.0,
        }

    aligned = align_logits_to_dataset_labels(
        logits, id2label=id2label, dataset_label_names=dataset_label_names
    )
    predictions = np.argmax(aligned, axis=-1)
    accuracy = float(accuracy_score(labels, predictions))
    metrics: dict[str, float] = {"accuracy": accuracy}
    if task == "cola":
        metrics["matthews_correlation"] = float(matthews_corrcoef(labels, predictions))
    if task in {"mrpc", "qqp"}:
        metrics["f1"] = float(f1_score(labels, predictions))
        metrics["combined_score"] = (metrics["accuracy"] + metrics["f1"]) / 2.0
    return metrics


def _metric_callback(
    task: str,
    *,
    id2label: dict[int | str, str] | None,
    dataset_label_names: list[str] | None,
) -> Callable[[Any], dict[str, float]]:
    def callback(eval_prediction: Any) -> dict[str, float]:
        logits, labels = eval_prediction
        if isinstance(logits, tuple):
            logits = logits[0]
        return compute_glue_metrics(
            task,
            np.asarray(logits),
            np.asarray(labels),
            id2label=id2label,
            dataset_label_names=dataset_label_names,
        )

    return callback


def train_glue_baseline(config: GLUETrainConfig) -> Path:
    set_seed(config.seed)
    destination = baseline_dir(config.output_root, config.model_id, config.task)
    if (destination / "config.json").exists() and not config.force:
        return destination

    api = _lazy_transformers()
    tokenizer = api["AutoTokenizer"].from_pretrained(config.model_id, use_fast=True)
    datasets, label_names = _prepare_glue_dataset(
        config.task,
        tokenizer,
        max_length=config.max_length,
        max_train_samples=config.max_train_samples,
        max_eval_samples=config.max_eval_samples,
    )
    is_regression = config.task == "stsb"
    num_labels = 1 if is_regression else len(label_names or [])
    model = api["AutoModelForSequenceClassification"].from_pretrained(
        config.model_id,
        num_labels=num_labels,
        problem_type="regression" if is_regression else "single_label_classification",
    )

    eval_split = "validation_matched" if config.task == "mnli" else "validation"
    args = api["TrainingArguments"](
        output_dir=str(destination),
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        num_train_epochs=config.epochs,
        weight_decay=config.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model=PRIMARY_METRIC[config.task],
        greater_is_better=True,
        save_total_limit=1,
        report_to=[],
        seed=config.seed,
        fp16=config.fp16,
        bf16=config.bf16,
    )
    trainer_class = api["Trainer"]
    trainer_parameters = signature(trainer_class).parameters
    processor_arg = "processing_class" if "processing_class" in trainer_parameters else "tokenizer"
    trainer = trainer_class(
        model=model,
        args=args,
        train_dataset=datasets["train"],
        eval_dataset=datasets[eval_split],
        data_collator=api["DataCollatorWithPadding"](tokenizer=tokenizer),
        compute_metrics=_metric_callback(
            config.task,
            id2label=model.config.id2label,
            dataset_label_names=label_names,
        ),
        **{processor_arg: tokenizer},
    )
    trainer.train()
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(str(destination))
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


def evaluate_glue(config: GLUEEvalConfig) -> pd.DataFrame:
    set_seed(config.seed)
    api = _lazy_transformers()
    tokenizer = api["AutoTokenizer"].from_pretrained(config.checkpoint, use_fast=True)
    datasets, label_names = _prepare_glue_dataset(
        config.task,
        tokenizer,
        max_length=config.max_length,
        max_eval_samples=config.max_eval_samples,
    )
    splits = (
        ["validation_matched", "validation_mismatched"]
        if config.task == "mnli"
        else ["validation"]
    )
    output_dir = ensure_dir(config.output_dir)
    result_path = output_dir / f"{config.task}__results.csv"
    signature = evaluation_signature(
        runner="glue-v3-k", subgroup_size=config.subgroup_size, checkpoint=str(Path(config.checkpoint).resolve()),
        task=config.task, max_length=config.max_length,
        eval_batch_size=config.eval_batch_size, max_eval_samples=config.max_eval_samples,
        seed=config.seed, include_patterns=config.include_patterns,
        exclude_patterns=config.exclude_patterns, collect_stats=config.collect_stats,
        quantize_device=config.quantize_device,
    )
    rows = existing_rows(result_path, signature=signature, resume=config.resume)
    splits_expected = (
        {"validation_matched", "validation_mismatched"}
        if config.task == "mnli" else {"validation"}
    )

    for scheme_name in config.schemes:
        completed = {str(row["split"]) for row in rows if row["scheme"] == scheme_name}
        if completed == splits_expected:
            print(f"[GLUE/{config.task}] Resume: skip {scheme_name}", flush=True)
            continue
        if completed:
            raise ValueError(f"Incomplete result for {scheme_name}: {completed}")
        print(f"[GLUE/{config.task}] Evaluating {scheme_name}", flush=True)
        model = api["AutoModelForSequenceClassification"].from_pretrained(config.checkpoint)
        _move_for_quantization(model, config.quantize_device)
        scheme = build_scheme(scheme_name, collect_stats=config.collect_stats, subgroup_size=config.subgroup_size)
        applied = apply_fake_quantization(
            model,
            scheme,
            include_patterns=config.include_patterns,
            exclude_patterns=config.exclude_patterns,
        )
        model.eval()

        trainer_args = api["TrainingArguments"](
            output_dir=str(output_dir / "trainer_tmp"),
            per_device_eval_batch_size=config.eval_batch_size,
            report_to=[],
            seed=config.seed,
            do_train=False,
            do_eval=True,
        )
        trainer = api["Trainer"](
            model=model,
            args=trainer_args,
            data_collator=api["DataCollatorWithPadding"](tokenizer=tokenizer),
        )
        new_items = []
        for split in splits:
            prediction = trainer.predict(datasets[split])
            logits = prediction.predictions[0] if isinstance(prediction.predictions, tuple) else prediction.predictions
            metrics = compute_glue_metrics(
                config.task,
                np.asarray(logits),
                np.asarray(prediction.label_ids),
                id2label=model.config.id2label,
                dataset_label_names=label_names,
            )
            row: dict[str, Any] = {
                "checkpoint": config.checkpoint,
                "task": config.task,
                "split": split,
                "eval_samples": len(datasets[split]),
                "eval_batch_size": config.eval_batch_size,
                "max_length": config.max_length,
                "scheme": scheme_name,
            "subgroup_size": config.subgroup_size,
                "wrapped_linear_modules": len(applied.wrapped_modules),
            }
            row.update(metrics)
            new_items.append(row)

        if config.collect_stats:
            stats_path = output_dir / f"{config.task}__{scheme_name}__stats.json"
            dump_json(scheme.collector.to_dict(), stats_path)

        append_and_save(rows, new_items, signature=signature, target=result_path)
        del trainer, model, applied, scheme
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    frame = pd.DataFrame(rows)
    frame.to_csv(result_path, index=False)
    with (output_dir / f"{config.task}__results.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)
    return frame
