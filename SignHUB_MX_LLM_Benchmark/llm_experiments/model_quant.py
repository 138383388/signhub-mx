from __future__ import annotations

from typing import Any
from functools import partial

import torch
import torch.nn as nn

from mxfp4_benchmark.quantizers.fp8_scaled import NVFP4Quantizer
from mxfp4_benchmark.quantizers.hub_mxfp4 import (
    HUBMXFP4WeightQuantizer,
    HUBOnlyWeightQuantizer,
    ScaleOnlyWeightQuantizer,
)
from mxfp4_benchmark.quantizers.m2xfp import M2XFPWeightQuantizer
from mxfp4_benchmark.quantizers.ocp import MXFP4Quantizer
from mxfp4_benchmark.stats import StatsCollector
from mxfp4_benchmark.types import TensorQuantizer
from .protocol import HUB_SWEEP_METHODS, hub_configuration

WEIGHT_QUANTIZERS = {
    "fp16": None,
    "mxfp4": MXFP4Quantizer,
    "nvfp4": NVFP4Quantizer,
    "m2xfp": M2XFPWeightQuantizer,
    "signhub": HUBMXFP4WeightQuantizer,
    "signhub-hub-only": HUBOnlyWeightQuantizer,
    "signhub-scale-only": ScaleOnlyWeightQuantizer,
    **{
        method: partial(HUBOnlyWeightQuantizer, block_size=32, subgroup_size=k)
        for k, method in HUB_SWEEP_METHODS.items()
    },
}


@torch.no_grad()
def quantize_weight_in_place(
    weight: torch.Tensor,
    quantizer: TensorQuantizer,
    *,
    chunk_elements: int,
    name: str,
) -> None:
    """Split only across output rows. NVFP4 shares the original matrix amax."""
    rows_per_chunk = max(1, chunk_elements // weight.shape[1])
    if isinstance(quantizer, NVFP4Quantizer):
        global_amax = torch.maximum(weight.amax(), -weight.amin()).float()
        for rows in weight.split(rows_per_chunk):
            result = quantizer.quantize(
                rows, name=name, kind="weight", global_amax=global_amax
            )
            rows.copy_(result.tensor)
    else:
        for rows in weight.split(rows_per_chunk):
            rows.copy_(quantizer.quantize(rows, name=name, kind="weight").tensor)


def _activation_hook(quantizer: MXFP4Quantizer, chunk_elements: int):
    def quantize(x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        rows_per_chunk = max(1, chunk_elements // rows.shape[-1])
        if rows.shape[0] <= rows_per_chunk:
            return quantizer.quantize(x, kind="activation").tensor
        output = torch.empty_like(rows)
        for source, destination in zip(rows.split(rows_per_chunk), output.split(rows_per_chunk)):
            destination.copy_(quantizer.quantize(source, kind="activation").tensor)
        return output.reshape(x.shape)

    def pre_hook(
        module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if args:
            return (quantize(args[0]), *args[1:]), kwargs
        return args, {**kwargs, "input": quantize(kwargs["input"])}

    return pre_hook


def _target_layers(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    # Exclude both modules and weights tied to the embedding table or output head.
    excluded_weights = set()
    for layer in (model.get_input_embeddings(), model.get_output_embeddings()):
        if layer is not None:
            excluded_weights.add(id(layer.weight))
    targets = [
        (name, layer)
        for name, layer in model.named_modules()
        if isinstance(layer, nn.Linear)
        and name.rsplit(".", 1)[-1] != "lm_head"
        and id(layer.weight) not in excluded_weights
    ]
    if not targets:
        raise ValueError("No eligible nn.Linear projections found in this checkpoint.")
    return targets


def apply_llm_quantization(
    model: nn.Module, *, method: str, track: str, chunk_elements: int
) -> dict[str, Any]:
    """Prepare one freshly loaded model for the selected evaluation."""
    targets = _target_layers(model)
    collector = StatsCollector()
    weight_factory = WEIGHT_QUANTIZERS[method]
    weight_quantizer = weight_factory(collector) if weight_factory is not None else None
    activation_hook = (
        _activation_hook(MXFP4Quantizer(collector), chunk_elements) if track == "w4a4" else None
    )

    quantized_weights = set()
    weight_elements = 0
    for name, layer in targets:
        if weight_quantizer is not None and id(layer.weight) not in quantized_weights:
            quantize_weight_in_place(
                layer.weight, weight_quantizer, chunk_elements=chunk_elements, name=name
            )
            quantized_weights.add(id(layer.weight))
            weight_elements += layer.weight.numel()
        if activation_hook is not None:
            layer.register_forward_pre_hook(activation_hook, with_kwargs=True)

    return {
        **hub_configuration(method),
        "eligible_linear_layers": [name for name, _ in targets],
        "quantized_weight_matrices": len(quantized_weights),
        "quantized_weight_elements": weight_elements,
        "quantized_activation_layers": len(targets) if activation_hook is not None else 0,
    }
