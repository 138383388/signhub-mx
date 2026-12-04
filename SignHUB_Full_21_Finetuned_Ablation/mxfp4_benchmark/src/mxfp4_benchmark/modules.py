from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scheme_registry import QuantizationScheme


class FakeQuantLinear(nn.Module):
    """Drop-in evaluation wrapper for ``nn.Linear``.

    Weight quantization is performed once during construction, reflecting the
    offline/static path. Activation quantization is performed on each forward.
    Accumulation remains in the model's normal PyTorch precision.
    """

    def __init__(self, base: nn.Linear, scheme: QuantizationScheme, name: str) -> None:
        super().__init__()
        self.base = base
        self.scheme = scheme
        self.quant_name = name
        if scheme.weight_quantizer is not None:
            with torch.no_grad():
                result = scheme.weight_quantizer.quantize(
                    base.weight.detach(), name=name, kind="weight"
                )
            self.register_buffer("quantized_weight", result.tensor.detach().clone())
        else:
            self.register_buffer("quantized_weight", None)

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def weight(self) -> torch.Tensor:
        return self.quantized_weight if self.quantized_weight is not None else self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scheme.activation_quantizer is not None:
            x = self.scheme.activation_quantizer.quantize(
                x, name=self.quant_name, kind="activation"
            ).tensor
        weight = self.quantized_weight if self.quantized_weight is not None else self.base.weight
        return F.linear(x, weight, self.base.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"scheme={self.scheme.name}"
        )


@dataclass(frozen=True)
class AppliedQuantization:
    model: nn.Module
    wrapped_modules: tuple[str, ...]
    scheme: QuantizationScheme


def _matches(name: str, patterns: Iterable[str] | None) -> bool:
    if not patterns:
        return False
    return any(re.search(pattern, name) is not None for pattern in patterns)


def apply_fake_quantization(
    model: nn.Module,
    scheme: QuantizationScheme,
    *,
    include_patterns: Iterable[str] | None = None,
    exclude_patterns: Iterable[str] | None = None,
) -> AppliedQuantization:
    """Replace selected ``nn.Linear`` modules without crossing layer boundaries."""

    wrapped: list[str] = []

    def visit(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, FakeQuantLinear):
                continue
            if isinstance(child, nn.Linear):
                included = True if not include_patterns else _matches(full_name, include_patterns)
                excluded = _matches(full_name, exclude_patterns)
                if included and not excluded:
                    setattr(parent, child_name, FakeQuantLinear(child, scheme, full_name))
                    wrapped.append(full_name)
                    continue
            visit(child, full_name)

    if scheme.activation_quantizer is not None or scheme.weight_quantizer is not None:
        visit(model)
    return AppliedQuantization(model=model, wrapped_modules=tuple(wrapped), scheme=scheme)
