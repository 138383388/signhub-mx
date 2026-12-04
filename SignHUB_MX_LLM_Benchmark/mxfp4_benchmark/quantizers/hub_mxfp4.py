from __future__ import annotations

from dataclasses import dataclass
import torch

from ..formats import E2M1, ScaleMode, compute_mx_scale, quantize_hub, quantize_minifloat
from ..grouping import group_last_dim, split_subgroups
from ..types import QuantizationOutput, TensorKind
from .base import QuantizerBase


def _mode_counts(modes: torch.Tensor, prefix: str) -> dict[str, int]:
    counts = torch.bincount(modes.to(torch.int64).reshape(-1), minlength=4)
    return {f"{prefix}_{index:02b}": int(counts[index].item()) for index in range(4)}


@dataclass
class HUBMXFP4WeightQuantizer(QuantizerBase):
    """Offline subgroup MSE search over the enabled scale and grid choices."""

    scale_mode: ScaleMode = "floor"
    enable_hub: bool = True
    enable_half_scale: bool = True

    def quantize(
        self, x: torch.Tensor, *, name: str = "", kind: TensorKind
    ) -> QuantizationOutput:
        grouped = group_last_dim(x, self.block_size)
        blocks = grouped.blocks.to(torch.float32)
        base_scale, base_exp, zero_block = compute_mx_scale(
            blocks, mode=self.scale_mode
        )
        source_sg = split_subgroups(blocks, self.subgroup_size)
        group_scale = base_scale.unsqueeze(-2)

        best_error = torch.full(
            source_sg.shape[:-1], float("inf"), device=blocks.device
        )
        best_q = torch.zeros_like(source_sg)
        best_clip = torch.zeros_like(source_sg, dtype=torch.bool)
        best_mode = torch.zeros(
            source_sg.shape[:-1], device=blocks.device, dtype=torch.int64
        )

        candidate_modes = [0]
        if self.enable_hub:
            candidate_modes.append(1)
        if self.enable_half_scale:
            candidate_modes.append(2)
        if self.enable_hub and self.enable_half_scale:
            candidate_modes.append(3)

        for mode in candidate_modes:
            use_half_scale = mode >= 2
            use_hub = (mode & 1) == 1
            local_scale = group_scale * (0.5 if use_half_scale else 1.0)
            normalized = source_sg / local_scale
            if use_hub:
                q_norm, _, clipped = quantize_hub(normalized, E2M1)
            else:
                q_norm, _, clipped = quantize_minifloat(
                    normalized, E2M1, rounding="rtne"
                )
            candidate = q_norm * local_scale
            error = torch.mean((candidate - source_sg) ** 2, dim=-1)
            improve = error < best_error
            best_error = torch.where(improve, error, best_error)
            best_q = torch.where(improve.unsqueeze(-1), candidate, best_q)
            best_clip = torch.where(improve.unsqueeze(-1), clipped, best_clip)
            best_mode = torch.where(
                improve, torch.full_like(best_mode, mode), best_mode
            )

        best_q = torch.where(zero_block.unsqueeze(-2), torch.zeros_like(best_q), best_q)
        q_blocks = best_q.reshape_as(blocks)
        restored = grouped.restore(q_blocks).to(dtype=x.dtype)
        if self.collector.enabled:
            self._record(
                name=name,
                kind=kind,
                original=x,
                quantized=restored,
                clipped=grouped.restore(best_clip.reshape_as(blocks)),
                metadata_counts=_mode_counts(best_mode, "proposed_weight_mode"),
            )
        return QuantizationOutput(
            restored,
            metadata={
                "base_scale_exponent": base_exp,
                "subgroup_mode": best_mode,
            },
        )


@dataclass
class HUBOnlyWeightQuantizer(HUBMXFP4WeightQuantizer):
    """Adaptive standard/HUB grid choice with a fixed 1x block scale."""

    enable_hub: bool = True
    enable_half_scale: bool = False


@dataclass
class ScaleOnlyWeightQuantizer(HUBMXFP4WeightQuantizer):
    """SignHUB-MX weight ablation: 1x/0.5x subgroup scale choice, ordinary E2M1."""

    enable_hub: bool = False
    enable_half_scale: bool = True
