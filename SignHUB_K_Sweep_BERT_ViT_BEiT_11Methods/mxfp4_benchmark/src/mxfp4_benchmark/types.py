from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import torch

TensorKind = Literal["activation", "weight"]


@dataclass
class QuantizationOutput:
    tensor: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


class TensorQuantizer(Protocol):
    def quantize(
        self, x: torch.Tensor, *, name: str = "", kind: TensorKind
    ) -> QuantizationOutput: ...
