from __future__ import annotations

from dataclasses import dataclass

import torch

from ..formats import E2M1, ScaleMode, compute_mx_scale, quantize_minifloat
from ..grouping import group_last_dim
from ..types import QuantizationOutput, TensorKind
from .base import QuantizerBase


@dataclass
class MXFP4Quantizer(QuantizerBase):
    """OCP-style MXFP4 fake quantizer with configurable scale rounding."""

    scale_mode: ScaleMode = "floor"

    def quantize(
        self, x: torch.Tensor, *, name: str = "", kind: TensorKind
    ) -> QuantizationOutput:
        grouped = group_last_dim(x, self.block_size)
        blocks = grouped.blocks.to(torch.float32)
        scale, scale_exp, zero_block = compute_mx_scale(
            blocks, mode=self.scale_mode
        )
        normalized = blocks / scale
        q_norm, codes, clipped = quantize_minifloat(
            normalized, E2M1, rounding="rtne"
        )
        q_blocks = torch.where(zero_block, torch.zeros_like(q_norm), q_norm * scale)
        restored = grouped.restore(q_blocks).to(dtype=x.dtype)
        clipped_restored = grouped.restore(clipped)
        self._record(
            name=name,
            kind=kind,
            original=x,
            quantized=restored,
            clipped=clipped_restored,
        )
        return QuantizationOutput(
            restored,
            metadata={
                "scale_exponent": scale_exp,
                "codes": codes,
                "scale_mode": self.scale_mode,
            },
        )
