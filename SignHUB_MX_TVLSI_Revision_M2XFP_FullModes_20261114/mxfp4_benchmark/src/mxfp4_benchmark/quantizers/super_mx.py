from __future__ import annotations

from dataclasses import dataclass

import torch

from ..formats import (
    E2M1,
    compute_mx_scale,
    quantize_fixed_max_exponent,
    quantize_minifloat,
)
from ..grouping import group_last_dim
from ..types import QuantizationOutput, TensorKind
from .base import QuantizerBase


@dataclass
class SuperMXAdaptedQuantizer(QuantizerBase):
    """MXFP4 adaptation of Super Microscaling's max-exponent index idea.

    The original SMX paper targets a shared-exponent/mantissa representation,
    not OCP E2M1. For a controlled MXFP4 comparison, this adaptation records
    every element whose normalized private exponent reaches E2's maximum and
    repurposes its known exponent field as three mantissa bits. It therefore
    differs from MX+, which enhances only one block maximum.
    """

    def quantize(
        self, x: torch.Tensor, *, name: str = "", kind: TensorKind
    ) -> QuantizationOutput:
        grouped = group_last_dim(x, self.block_size)
        blocks = grouped.blocks.to(torch.float32)
        scale, scale_exp, zero_block = compute_mx_scale(blocks, mode="floor")
        normalized = blocks / scale

        q_norm, _, clipped = quantize_minifloat(normalized, E2M1, rounding="rtne")
        max_exp_mask = normalized.abs() >= 4.0
        enhanced_q, enhanced_mantissa = quantize_fixed_max_exponent(normalized)
        enhanced_q = torch.where(normalized == 0, torch.zeros_like(enhanced_q), enhanced_q)
        q_norm = torch.where(max_exp_mask, enhanced_q, q_norm)
        clipped = torch.where(max_exp_mask, normalized.abs() > 7.5, clipped)

        q_blocks = torch.where(zero_block, torch.zeros_like(q_norm), q_norm * scale)
        restored = grouped.restore(q_blocks).to(dtype=x.dtype)
        clipped_restored = grouped.restore(clipped)
        nmax_per_block = max_exp_mask.sum(dim=-1)
        self._record(
            name=name,
            kind=kind,
            original=x,
            quantized=restored,
            clipped=clipped_restored,
            metadata_counts={
                "supermx_index_entries": int(nmax_per_block.sum().item()),
                "supermx_blocks": nmax_per_block.numel(),
            },
            scalar_metrics={
                "supermx_mean_max_exp_elements_per_block": float(
                    nmax_per_block.to(torch.float32).mean().item()
                )
            },
        )
        return QuantizationOutput(
            restored,
            metadata={
                "scale_exponent": scale_exp,
                "max_exponent_mask": max_exp_mask,
                "enhanced_mantissa": enhanced_mantissa,
            },
        )
