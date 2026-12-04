from __future__ import annotations

import gc
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .modules import apply_fake_quantization
from .scheme_registry import build_scheme
from .resume import evaluation_signature, existing_rows, append_and_save
from .utils import dump_json, ensure_dir, set_seed, slugify_model_id


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    backend: str
    source: str
    description: str


# These aliases deliberately cover architectures that are structurally different
# from plain ViT/DeiT while keeping the quantization implementation unchanged.
MODEL_SPECS: dict[str, ModelSpec] = {
    "pvt_v2_b2": ModelSpec(
        alias="pvt_v2_b2",
        backend="timm",
        source="pvt_v2_b2",
        description="PVT v2-B2 (hierarchical/pyramid vision transformer)",
    ),
    "cvt_13": ModelSpec(
        alias="cvt_13",
        backend="hf",
        source="microsoft/cvt-13",
        description="CvT-13 (convolutional vision transformer)",
    ),
    "swin_base_patch4_window7_224": ModelSpec(
        alias="swin_base_patch4_window7_224",
        backend="hf",
        source="microsoft/swin-base-patch4-window7-224",
        description="Swin-B (hierarchical shifted-window transformer)",
    ),
    "conformer_small_patch16": ModelSpec(
        alias="conformer_small_patch16",
        backend="conformer",
        source="Conformer_small_patch16",
        description="Vision Conformer-S (parallel CNN + Transformer encoder)",
    ),
}

DEFAULT_IMAGENET_MODELS = list(MODEL_SPECS)
MODEL_SPECS.update({
    "vit_base_patch16_224": ModelSpec(
        alias="vit_base_patch16_224",
        backend="hf",
        source="google/vit-base-patch16-224",
        description="ViT-B/16 (ImageNet-1K classifier)",
    ),
    "deit_base_patch16_224": ModelSpec(
        alias="deit_base_patch16_224",
        backend="hf",
        source="facebook/deit-base-patch16-224",
        description="DeiT-B/16 (ImageNet-1K classifier)",
    ),
})



@dataclass
class ImageNetEvalConfig:
    model: str
    data_dir: str
    schemes: list[str]
    output_dir: str = "outputs/imagenet_results"
    local_models_root: str | None = None
    eval_batch_size: int = 64
    num_workers: int = 4
    max_eval_samples: int | None = None
    collect_stats: bool = True
    seed: int = 42
    include_patterns: list[str] | None = None
    exclude_patterns: list[str] | None = None
    device: str = "auto"
    conformer_repo: str | None = None
    conformer_weights: str | None = None
    require_local_checkpoints: bool = False
    resume: bool = False
    subgroup_size: int = 8


@dataclass
class LoadedVisionModel:
    model: nn.Module
    transform: Any
    backend: str
    source: str


def list_extended_models() -> dict[str, str]:
    return {name: spec.description for name, spec in MODEL_SPECS.items()}


def _lazy_torchvision() -> dict[str, Any]:
    try:
        from torchvision.datasets import ImageFolder
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("ImageNet evaluation requires torchvision.") from exc
    return locals()


def _lazy_transformers() -> dict[str, Any]:
    try:
        from transformers import AutoImageProcessor, AutoModelForImageClassification
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Hugging Face vision models require transformers.") from exc
    return locals()


def _lazy_timm() -> Any:
    try:
        import timm
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "PVT v2 / Vision Conformer execution requires timm. "
            "Install the extended package with: pip install -e ."
        ) from exc
    return timm


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is unavailable")
    return torch.device(requested)


def _resolve_val_dir(data_dir: str) -> Path:
    root = Path(data_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"ImageNet data directory does not exist: {root}")

    # User's server layout contains both imagenet2012/val and /validation.
    # Prefer validation, then val, while also accepting a direct class-folder path.
    candidates = [root / "validation", root / "val", root]
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        class_dirs = [p for p in candidate.iterdir() if p.is_dir()]
        if class_dirs:
            return candidate
    raise ValueError(
        "Could not find an ImageFolder-style ImageNet validation directory. "
        "Expected <data-dir>/validation/<class>/*, <data-dir>/val/<class>/*, "
        "or <data-dir>/<class>/*."
    )


def _build_loader(
    val_dir: Path,
    transform: Any,
    *,
    batch_size: int,
    num_workers: int,
    max_eval_samples: int | None,
) -> tuple[DataLoader, int, int]:
    api = _lazy_torchvision()
    dataset = api["ImageFolder"](str(val_dir), transform=transform)
    class_count = len(dataset.classes)
    full_count = len(dataset)
    if max_eval_samples is not None:
        dataset = Subset(dataset, range(min(max_eval_samples, full_count)))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    return loader, class_count, len(dataset)


def _local_candidate(alias: str, root: str | None) -> Path | None:
    if not root:
        return None
    candidate = Path(root).expanduser() / alias
    return candidate if candidate.exists() else None


def _has_hf_checkpoint(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").exists():
        return False
    return any(
        (path / name).exists()
        for name in ("model.safetensors", "pytorch_model.bin", "tf_model.h5")
    )


def _checkpoint_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []
    files: list[Path] = []
    for pattern in ("*.pth", "*.pt", "*.ckpt", "*.bin", "*.safetensors"):
        files.extend(sorted(path.glob(pattern)))
    return files


def _hf_transform(processor: Any):
    # Use the checkpoint's own processor verbatim instead of re-implementing
    # resize/crop rules. This keeps ImageNet preprocessing aligned with the
    # released CvT/Swin checkpoint. ImageFolder invokes this once per image.
    def transform(image: Any) -> torch.Tensor:
        encoded = processor(images=image.convert("RGB"), return_tensors="pt")
        return encoded["pixel_values"][0]

    return transform


def _load_hf(source: str, *, processor_source: str | None = None) -> LoadedVisionModel:
    api = _lazy_transformers()
    processor = api["AutoImageProcessor"].from_pretrained(processor_source or source)
    model = api["AutoModelForImageClassification"].from_pretrained(source)
    return LoadedVisionModel(
        model=model,
        transform=_hf_transform(processor),
        backend="hf",
        source=source,
    )


def _load_timm(model_name: str, local: Path | None) -> LoadedVisionModel:
    timm = _lazy_timm()
    checkpoint_path = ""
    pretrained = True
    source = model_name
    if local is not None:
        checkpoints = _checkpoint_files(local)
        # A Hugging Face checkpoint folder should be handled by the HF backend.
        if _has_hf_checkpoint(local):
            return _load_hf(str(local))
        if checkpoints:
            checkpoint_path = str(checkpoints[0])
            pretrained = False
            source = str(checkpoints[0])

    kwargs: dict[str, Any] = {"pretrained": pretrained}
    if checkpoint_path:
        kwargs["checkpoint_path"] = checkpoint_path
    model = timm.create_model(model_name, **kwargs)
    data_config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_config, is_training=False)
    return LoadedVisionModel(model=model, transform=transform, backend="timm", source=source)


def _clean_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            value = payload.get(key)
            if isinstance(value, dict):
                payload = value
                break
    if not isinstance(payload, dict):
        raise TypeError("Conformer checkpoint does not contain a state_dict mapping")
    clean: dict[str, torch.Tensor] = {}
    for key, value in payload.items():
        if not torch.is_tensor(value):
            continue
        while key.startswith("module."):
            key = key[len("module.") :]
        clean[key] = value
    return clean


def _load_conformer(
    variant: str,
    *,
    local: Path | None,
    repo: str | None,
    weights: str | None,
) -> LoadedVisionModel:
    _lazy_timm()  # Official Conformer source imports timm.

    checkpoint: Path | None = Path(weights).expanduser() if weights else None
    if checkpoint is None and local is not None:
        files = _checkpoint_files(local)
        if files:
            checkpoint = files[0]
    if checkpoint is None or not checkpoint.exists():
        raise FileNotFoundError(
            "Vision Conformer requires the official ImageNet checkpoint. "
            "Pass --conformer-weights /path/to/Conformer_small_patch16.pth "
            "or place the .pth file under <local-models-root>/conformer_small_patch16/."
        )
    if not repo:
        raise ValueError(
            "Vision Conformer uses the official pengzhiliang/Conformer architecture code. "
            "Clone that repository on the server and pass --conformer-repo /path/to/Conformer."
        )
    repo_path = Path(repo).expanduser().resolve()
    models_py = repo_path / "models.py"
    if not models_py.exists():
        raise FileNotFoundError(f"Conformer repo is missing models.py: {repo_path}")

    # The official repository's hubconf.py only lists dependencies, so load
    # models.py directly while making its sibling conformer.py importable.
    import importlib.util

    module_name = "mxfp4_official_vision_conformer_models"
    spec = importlib.util.spec_from_file_location(module_name, models_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import Conformer models from {models_py}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(repo_path))
    try:
        spec.loader.exec_module(module)
    finally:
        try:
            sys.path.remove(str(repo_path))
        except ValueError:
            pass
    factory = getattr(module, variant, None)
    if factory is None:
        raise AttributeError(f"Official Conformer repo has no model factory {variant!r}")
    model = factory(pretrained=False)

    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    state = _clean_state_dict(payload)
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Conformer checkpoint does not exactly match the selected architecture. "
            f"missing={incompatible.missing_keys[:10]}, "
            f"unexpected={incompatible.unexpected_keys[:10]}"
        )

    # Match the official Conformer ImageNet evaluation preprocessing:
    # input 224, crop_pct 0.9, bicubic, ImageNet mean/std.
    import timm as _timm

    transform = _timm.data.create_transform(
        input_size=(3, 224, 224),
        is_training=False,
        interpolation="bicubic",
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        crop_pct=0.9,
    )
    return LoadedVisionModel(
        model=model,
        transform=transform,
        backend="conformer",
        source=f"{repo_path}:{variant}:{checkpoint}",
    )


def _parse_model(model: str) -> tuple[str, str, str]:
    if ":" in model:
        prefix, value = model.split(":", 1)
        if prefix in {"hf", "timm", "conformer"}:
            return model, prefix, value
    spec = MODEL_SPECS.get(model)
    if spec is None:
        # Plain unknown strings default to Hugging Face for backward-friendly use.
        return model, "hf", model
    return spec.alias, spec.backend, spec.source


def _load_model(config: ImageNetEvalConfig) -> LoadedVisionModel:
    alias, backend, source = _parse_model(config.model)
    local = _local_candidate(alias, config.local_models_root)
    if config.require_local_checkpoints:
        has_official_conformer_weights = (
            backend == "conformer" and config.conformer_weights is not None
            and Path(config.conformer_weights).expanduser().is_file()
        )
        has_checkpoint = local is not None and (
            _has_hf_checkpoint(local) or bool(_checkpoint_files(local))
        )
        if not (has_official_conformer_weights or has_checkpoint):
            raise FileNotFoundError(
                f"Local checkpoint required for {alias}; expected a model under "
                f"{config.local_models_root!r}/{alias}/ (or --conformer-weights). "
                "Refusing fallback to unrelated pretrained weights."
            )

    # HF-native aliases (CvT/Swin) use a local save_pretrained folder when present.
    # Timm-native PVT stays on the timm architecture even if its local folder
    # also contains a Hugging Face-style config/model.safetensors pair.
    if backend == "hf":
        if local is None:
            return _load_hf(source)
        has_processor = any(
            (local / name).exists()
            for name in ("preprocessor_config.json", "image_processor_config.json")
        )
        return _load_hf(
            str(local),
            processor_source=str(local) if has_processor else source,
        )
    if backend == "timm":
        return _load_timm(source, local)
    if backend == "conformer":
        return _load_conformer(
            source,
            local=local,
            repo=config.conformer_repo,
            weights=config.conformer_weights,
        )
    raise AssertionError(f"Unhandled model backend: {backend}")


def _extract_logits(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    logits = getattr(output, "logits", None)
    if torch.is_tensor(logits):
        return logits
    if isinstance(output, dict):
        candidate = output.get("logits")
        if torch.is_tensor(candidate):
            return candidate
    if isinstance(output, (list, tuple)):
        tensors = [item for item in output if torch.is_tensor(item)]
        if len(tensors) == 1:
            return tensors[0]
        if len(tensors) >= 2 and all(t.shape == tensors[0].shape for t in tensors):
            # Official Vision Conformer evaluation adds CNN-head and Transformer-head
            # logits before computing Top-1.
            return torch.stack(tensors, dim=0).sum(dim=0)
    raise TypeError(f"Could not extract classification logits from {type(output)!r}")


def _count_linear_modules(model: nn.Module) -> int:
    return sum(1 for module in model.modules() if isinstance(module, nn.Linear))


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    correct1 = 0
    correct5 = 0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = _extract_logits(model(images))
            k = min(5, logits.shape[-1])
            topk = logits.topk(k, dim=-1).indices
            correct = topk.eq(labels[:, None])
            correct1 += int(correct[:, :1].any(dim=1).sum().item())
            correct5 += int(correct.any(dim=1).sum().item())
            total += int(labels.numel())
    if total == 0:
        raise RuntimeError("ImageNet validation loader is empty")
    return correct1 / total, correct5 / total


def evaluate_imagenet(config: ImageNetEvalConfig) -> pd.DataFrame:
    set_seed(config.seed)
    device = _resolve_device(config.device)
    val_dir = _resolve_val_dir(config.data_dir)
    output_dir = ensure_dir(config.output_dir)
    stem = slugify_model_id(config.model)
    result_path = output_dir / f"{stem}__imagenet_results.csv"
    signature = evaluation_signature(
        runner="imagenet-v3-k", subgroup_size=config.subgroup_size, model=config.model,
        data_dir=str(Path(config.data_dir).resolve()),
        local_models_root=config.local_models_root,
        eval_batch_size=config.eval_batch_size, num_workers=config.num_workers,
        max_eval_samples=config.max_eval_samples, seed=config.seed,
        include_patterns=config.include_patterns,
        exclude_patterns=config.exclude_patterns, collect_stats=config.collect_stats,
        device=config.device, conformer_repo=config.conformer_repo,
        conformer_weights=config.conformer_weights,
        require_local_checkpoints=config.require_local_checkpoints,
    )
    rows = existing_rows(result_path, signature=signature, resume=config.resume)

    for scheme_name in config.schemes:
        if any(row["scheme"] == scheme_name for row in rows):
            print(f"[{config.model}] Resume: skip {scheme_name}", flush=True)
            continue
        print(f"[{config.model}] Evaluating {scheme_name}", flush=True)
        loaded = _load_model(config)
        model = loaded.model.to(device)
        linear_count = _count_linear_modules(model)
        loader, class_count, eval_count = _build_loader(
            val_dir,
            loaded.transform,
            batch_size=config.eval_batch_size,
            num_workers=config.num_workers,
            max_eval_samples=config.max_eval_samples,
        )
        if class_count != 1000:
            print(
                f"[WARN] ImageNet folder exposes {class_count} classes, expected 1000. "
                "Check class-folder layout / label mapping.",
                file=sys.stderr,
            )

        scheme = build_scheme(scheme_name, collect_stats=config.collect_stats, subgroup_size=config.subgroup_size)
        applied = apply_fake_quantization(
            model,
            scheme,
            include_patterns=config.include_patterns,
            exclude_patterns=config.exclude_patterns,
        )
        top1, top5 = _evaluate_loader(model, loader, device)
        row = {
            "model": config.model,
            "backend": loaded.backend,
            "source": loaded.source,
            "dataset": "imagenet-1k-val",
            "val_dir": str(val_dir),
            "eval_samples": eval_count,
            "eval_batch_size": config.eval_batch_size,
            "classes": class_count,
            "scheme": scheme_name,
            "subgroup_size": config.subgroup_size,
            "linear_modules_total": linear_count,
            "wrapped_linear_modules": len(applied.wrapped_modules),
            "top1": top1,
            "top5": top5,
        }
        print(
            f"[{config.model}] {scheme_name}: "
            f"Top-1={top1 * 100:.3f}% Top-5={top5 * 100:.3f}% "
            f"Linear={len(applied.wrapped_modules)}/{linear_count}"
        )

        if config.collect_stats:
            dump_json(
                scheme.collector.to_dict(),
                output_dir / f"{slugify_model_id(config.model)}__{scheme_name}__stats.json",
            )

        append_and_save(rows, [row], signature=signature, target=result_path)
        del loader, applied, scheme, model, loaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    frame = pd.DataFrame(rows)
    frame.to_csv(result_path, index=False)
    with (output_dir / f"{stem}__imagenet_results.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)
    return frame
