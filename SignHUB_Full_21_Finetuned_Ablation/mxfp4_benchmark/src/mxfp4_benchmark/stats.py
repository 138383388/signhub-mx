from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class RunningTensorStats:
    count: int = 0
    squared_error_sum: float = 0.0
    original_squared_sum: float = 0.0
    quantized_squared_sum: float = 0.0
    dot_sum: float = 0.0
    zero_count: int = 0
    clipped_count: int = 0
    metadata: Counter[str] = field(default_factory=Counter)
    scalar_sums: defaultdict[str, float] = field(
        default_factory=lambda: defaultdict(float)
    )
    scalar_counts: Counter[str] = field(default_factory=Counter)

    def update(
        self,
        original: torch.Tensor,
        quantized: torch.Tensor,
        *,
        clipped: torch.Tensor | None = None,
        metadata_counts: dict[str, int | float] | None = None,
        scalar_metrics: dict[str, float] | None = None,
    ) -> None:
        with torch.no_grad():
            x = original.detach().to(torch.float32).reshape(-1)
            q = quantized.detach().to(torch.float32).reshape(-1)
            if x.numel() != q.numel():
                raise ValueError("Original and quantized tensors must have equal size")
            self.count += x.numel()
            error = x - q
            self.squared_error_sum += torch.sum(error * error).item()
            self.original_squared_sum += torch.sum(x * x).item()
            self.quantized_squared_sum += torch.sum(q * q).item()
            self.dot_sum += torch.sum(x * q).item()
            self.zero_count += torch.count_nonzero(q == 0).item()
            if clipped is not None:
                self.clipped_count += torch.count_nonzero(clipped).item()
            if metadata_counts:
                for key, value in metadata_counts.items():
                    self.metadata[str(key)] += int(value)
            if scalar_metrics:
                for key, value in scalar_metrics.items():
                    self.scalar_sums[key] += float(value)
                    self.scalar_counts[key] += 1

    def to_dict(self) -> dict[str, Any]:
        if self.count == 0:
            return {
                "count": 0,
                "mse": 0.0,
                "cosine_similarity": 1.0,
                "zero_ratio": 0.0,
                "clipping_ratio": 0.0,
                "metadata": dict(self.metadata),
            }
        denom = (self.original_squared_sum * self.quantized_squared_sum) ** 0.5
        cosine = self.dot_sum / denom if denom else 1.0
        result: dict[str, Any] = {
            "count": self.count,
            "mse": self.squared_error_sum / self.count,
            "relative_rmse": (
                self.squared_error_sum / max(self.original_squared_sum, 1e-30)
            )
            ** 0.5,
            "cosine_similarity": cosine,
            "zero_ratio": self.zero_count / self.count,
            "clipping_ratio": self.clipped_count / self.count,
            "metadata": dict(self.metadata),
        }
        for key, total in self.scalar_sums.items():
            result[key] = total / max(self.scalar_counts[key], 1)
        return result


class StatsCollector:
    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self._stats: dict[str, RunningTensorStats] = {}

    def update(
        self,
        key: str,
        original: torch.Tensor,
        quantized: torch.Tensor,
        *,
        clipped: torch.Tensor | None = None,
        metadata_counts: dict[str, int | float] | None = None,
        scalar_metrics: dict[str, float] | None = None,
    ) -> None:
        if not self.enabled:
            return
        stat = self._stats.setdefault(key, RunningTensorStats())
        stat.update(
            original,
            quantized,
            clipped=clipped,
            metadata_counts=metadata_counts,
            scalar_metrics=scalar_metrics,
        )

    def to_dict(self) -> dict[str, Any]:
        return {key: value.to_dict() for key, value in sorted(self._stats.items())}

    def clear(self) -> None:
        self._stats.clear()
