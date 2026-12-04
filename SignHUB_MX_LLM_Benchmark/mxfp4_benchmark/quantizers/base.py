from __future__ import annotations

from dataclasses import dataclass

import torch

from ..stats import StatsCollector
from ..types import QuantizationOutput, TensorKind


@dataclass
class QuantizerBase:
    collector: StatsCollector
    block_size: int = 32
    subgroup_size: int = 8

    def _record(
        self,
        *,
        name: str,
        kind: TensorKind,
        original: torch.Tensor,
        quantized: torch.Tensor,
        clipped: torch.Tensor | None = None,
        metadata_counts: dict[str, int | float] | None = None,
        scalar_metrics: dict[str, float] | None = None,
    ) -> None:
        key = f"{kind}:{name or '<unnamed>'}"
        self.collector.update(
            key,
            original,
            quantized,
            clipped=clipped,
            metadata_counts=metadata_counts,
            scalar_metrics=scalar_metrics,
        )

    def quantize(
        self, x: torch.Tensor, *, name: str = "", kind: TensorKind
    ) -> QuantizationOutput:
        raise NotImplementedError
