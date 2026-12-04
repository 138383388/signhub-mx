#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mxfp4_benchmark.vision_imagenet import MODEL_SPECS


def parse_csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def save_hf(model_id: str, destination: Path) -> None:
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    destination.mkdir(parents=True, exist_ok=True)
    print(f"[download] {model_id} -> {destination}")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id)
    processor.save_pretrained(destination)
    model.save_pretrained(destination)


def save_timm(model_name: str, destination: Path) -> None:
    import torch
    import timm

    destination.mkdir(parents=True, exist_ok=True)
    print(f"[download] timm:{model_name} -> {destination}")
    model = timm.create_model(model_name, pretrained=True)
    torch.save({"state_dict": model.state_dict()}, destination / f"{model_name}.pth")
    data_config = timm.data.resolve_model_data_config(model)
    (destination / "timm_model.json").write_text(
        json.dumps({"model_name": model_name, "data_config": data_config}, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--models",
        type=parse_csv,
        default=["pvt_v2_b2", "cvt_13", "swin_base_patch4_window7_224"],
    )
    args = parser.parse_args()

    root = Path(args.output_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        spec = MODEL_SPECS.get(name)
        if spec is None:
            raise ValueError(f"Unknown ImageNet model alias: {name}")
        if spec.backend == "hf":
            save_hf(spec.source, root / name)
        elif spec.backend == "timm":
            save_timm(spec.source, root / name)
        else:
            print(
                "[manual] conformer_small_patch16: clone the official "
                "pengzhiliang/Conformer repo and place Conformer_small_patch16.pth "
                f"under {root / name}. See EXTENDED_ENCODER_MODELS_CN.md."
            )


if __name__ == "__main__":
    main()
