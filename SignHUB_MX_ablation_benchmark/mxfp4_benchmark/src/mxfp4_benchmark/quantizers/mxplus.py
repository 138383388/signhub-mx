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
class MXPlusQuantizer(QuantizerBase):
    """MXFP4+ fake quantizer.

    The block-maximum (BM) keeps its sign and uses the two private exponent
    bits as additional mantissa bits. Numerically this is an E2M3 value with
    exponent fixed at E2's maximum field. The BM index is retained as
    metadata; all non-BM elements remain ordinary E2M1.
    """

    def quantize(
        self, x: torch.Tensor, *, name: str = "", kind: TensorKind
    ) -> QuantizationOutput:
        grouped = group_last_dim(x, self.block_size)
        blocks = grouped.blocks.to(torch.float32)
        scale, scale_exp, zero_block = compute_mx_scale(blocks, mode="floor")
        normalized = blocks / scale

        q_norm, _, clipped = quantize_minifloat(normalized, E2M1, rounding="rtne")
        bm_index = torch.argmax(blocks.abs(), dim=-1, keepdim=True)
        bm_source = torch.gather(normalized, -1, bm_index).squeeze(-1)
        bm_q, bm_mantissa = quantize_fixed_max_exponent(bm_source)
        bm_q = torch.where(bm_source == 0, torch.zeros_like(bm_q), bm_q)
        q_norm.scatter_(-1, bm_index, bm_q.unsqueeze(-1))
        clipped.scatter_(-1, bm_index, (bm_source.abs() > 7.5).unsqueeze(-1))

        # The paper reserves a special all-zero block encoding when the E8M0
        # lower bound would prevent the BM from using the maximum exponent.
        amax = blocks.abs().amax(dim=-1, keepdim=True)
        safe_amax = torch.where(amax > 0, amax, torch.ones_like(amax))
        flush_tiny = (torch.floor(torch.log2(safe_amax)) <= -125) & (amax > 0)
        q_norm = torch.where(flush_tiny, torch.zeros_like(q_norm), q_norm)

        q_blocks = torch.where(zero_block, torch.zeros_like(q_norm), q_norm * scale)
        restored = grouped.restore(q_blocks).to(dtype=x.dtype)
        clipped_restored = grouped.restore(clipped)
        self._record(
            name=name,
            kind=kind,
            original=x,
            quantized=restored,
            clipped=clipped_restored,
            metadata_counts={
                "mxplus_blocks": bm_index.numel(),
                "mxplus_flushed_tiny_blocks": int(flush_tiny.sum().item()),
            },
        )
        return QuantizationOutput(
            restored,
            metadata={
                "scale_exponent": scale_exp,
                "bm_index": bm_index.squeeze(-1),
                "bm_mantissa": bm_mantissa,
            },
        )
