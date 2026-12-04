from __future__ import annotations

from collections.abc import Iterator
from hashlib import sha256
from math import exp, isfinite
from numbers import Real
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .protocol import PPL_TASKS, PRIMARY_METRICS


def _local_documents(path: Path) -> Iterator[str]:
    from datasets import load_dataset

    suffixes = path.suffixes
    extension = suffixes[-1] if suffixes else ""
    if extension in {".gz", ".bz2", ".xz", ".zst"} and len(suffixes) > 1:
        extension = suffixes[-2]
    formats = {".jsonl": "json", ".json": "json", ".parquet": "parquet", ".txt": "text"}
    if extension not in formats:
        raise ValueError(f"Expected a .txt, .jsonl, .json or .parquet corpus: {path}")
    dataset = load_dataset(
        formats[extension], data_files=str(path), split="train", streaming=True
    )
    for row in dataset:
        if not isinstance(row.get("text"), str):
            raise ValueError(f"Every row must contain a string 'text' field in {path}")
        yield row["text"]


def prepare_ppl_input(
    task: str,
    tokenizer: Any,
    *,
    local_file: Path | None,
    token_limit: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    from datasets import load_dataset

    dataset_id, subset, split = PPL_TASKS[task]
    if local_file is None:
        dataset = load_dataset(dataset_id, subset, split=split, streaming=task == "c4")
        documents = (row["text"] for row in dataset)
        source = f"{dataset_id}/{subset}/{split}"
    else:
        documents = _local_documents(local_file)
        source = str(local_file)

    def encode(text: str) -> list[int]:
        return tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]

    if task == "wikitext2":
        text = (
            local_file.read_text(encoding="utf-8")
            if local_file is not None and local_file.suffix.lower() == ".txt"
            else "\n\n".join(documents)
        )
        token_ids = encode(text)
        if token_limit:
            token_ids = token_ids[:token_limit]
    else:
        if token_limit < 2:
            raise ValueError("C4 needs a finite token budget of at least two tokens.")
        separator = (
            [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else encode("\n\n")
        )
        token_ids = []
        for text in documents:
            if not text.strip():
                continue
            ids = encode(text)
            if not ids:
                continue
            if token_ids:
                token_ids.extend(separator[: token_limit - len(token_ids)])
            token_ids.extend(ids[: token_limit - len(token_ids)])
            if len(token_ids) >= token_limit:
                break

    if len(token_ids) < 2:
        raise ValueError(f"{task} produced fewer than two tokens from {source}.")
    tokens = torch.tensor(token_ids, dtype=torch.long)
    return tokens, {
        "dataset": source,
        "tokens": tokens.numel(),
        "token_sha256": sha256(tokens.numpy().tobytes()).hexdigest(),
    }


def causal_windows(
    n_tokens: int, context_length: int, stride: int
) -> Iterator[tuple[int, int, int]]:
    """Yield [start, end) windows and the first target position in each."""
    if n_tokens < 2 or not 1 <= stride < context_length:
        raise ValueError("Need at least two tokens and 1 <= stride < context length.")
    target_start = 1
    for start in range(0, n_tokens, stride):
        end = min(start + context_length, n_tokens)
        yield start, end, target_start
        if end == n_tokens:
            break
        target_start = end


def _window_nll(
    model: torch.nn.Module, inputs: torch.Tensor, targets: torch.Tensor, first_logit: int
) -> torch.Tensor:
    logits = model(input_ids=inputs, use_cache=False).logits[0, first_logit:]
    loss = torch.zeros((), dtype=torch.float64, device=logits.device)
    # Avoid converting all 2048 × vocabulary logits to FP32 at once.
    for prediction, labels in zip(logits.split(128), targets.split(128)):
        loss += F.cross_entropy(prediction.float(), labels, reduction="sum").double()
    return loss


@torch.inference_mode()
def evaluate_ppl(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    *,
    device: torch.device,
    context_length: int,
    stride: int,
) -> dict[str, float | int]:
    nll = torch.zeros((), dtype=torch.float64, device=device)
    scored_tokens = 0
    for start, end, target_start in causal_windows(tokens.numel(), context_length, stride):
        inputs = tokens[start : end - 1].unsqueeze(0).to(device)
        targets = tokens[target_start:end].to(device)
        nll += _window_nll(model, inputs, targets, target_start - start - 1)
        scored_tokens += targets.numel()

    total_nll = nll.item()
    average_nll = total_nll / scored_tokens
    ppl = exp(average_nll)
    if not isfinite(ppl):
        raise RuntimeError("Non-finite perplexity. Check the model and quantization outputs.")
    return {
        "ppl": ppl,
        "mean_nll": average_nll,
        "total_nll": total_nll,
        "scored_tokens": scored_tokens,
    }


def downstream_input(task: Any, fewshot: int) -> dict[str, Any]:
    config = task.config
    split = config.test_split if task.has_test_docs() else config.validation_split
    splits = [split]
    if fewshot:
        fewshot_split = config.fewshot_split or config.training_split
        if fewshot_split not in splits:
            splits.append(fewshot_split)
    return {
        "dataset": config.dataset_path,
        "subset": config.dataset_name,
        "eval_split": split,
        "split_fingerprints": {
            name: getattr(task.dataset[name], "_fingerprint", None) for name in splits
        },
    }


@torch.inference_mode()
def evaluate_downstream(
    lm: Any,
    task_manager: Any,
    task: Any,
    *,
    fewshot: int,
    max_new_tokens: int,
    limit: int | None,
    seed: int,
) -> tuple[dict[str, float], int]:
    from lm_eval import simple_evaluate

    name = task.config.task
    gen_kwargs = (
        {"do_sample": False, "max_gen_toks": max_new_tokens} if name == "gsm8k" else None
    )
    # lm_eval 0.4.10 does not forward gen_kwargs from simple_evaluate to
    # evaluate(); inject them into the task config so gsm8k honors max_gen_toks.
    if gen_kwargs is not None:
        task.set_config(key="generation_kwargs", value=gen_kwargs, update=True)
    output = simple_evaluate(
        model=lm,
        tasks=[task],
        task_manager=task_manager,
        num_fewshot=fewshot,
        limit=limit,
        gen_kwargs=gen_kwargs,
        bootstrap_iters=0,
        log_samples=False,
        apply_chat_template=False,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
        fewshot_random_seed=seed,
    )
    metrics = {
        key: float(value)
        for key, value in output["results"][name].items()
        if isinstance(value, Real) and isfinite(value)
    }
    expected_metric = PRIMARY_METRICS[name]
    if expected_metric not in metrics:
        raise RuntimeError(f"{name} did not produce a finite {expected_metric} score.")
    actual_fewshot = output["n-shot"][name]
    if actual_fewshot != fewshot:
        raise RuntimeError(f"{name} used {actual_fewshot} shots, expected {fewshot}.")
    return metrics, int(output["n-samples"][name]["effective"])
