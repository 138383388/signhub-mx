from __future__ import annotations

from dataclasses import dataclass

import torch

from ..formats import E2M1, quantize_minifloat
from ..grouping import group_last_dim
from ..types import QuantizationOutput, TensorKind
from .base import QuantizerBase

FP4_MAX = 6.0


def _round_fp8_scale(
    x: torch.Tensor, *, mantissa_bits: int, min_normal_exp: int, max_value: float
) -> torch.Tensor:
    """Cast nonnegative scales with RTNE, subnormals and finite saturation."""
    x = x.clamp(0.0, max_value)
    exponent = torch.floor(torch.log2(x)).clamp_min(min_normal_exp)
    step = torch.exp2(exponent - mantissa_bits)
    return (torch.round(x / step) * step).clamp_max(max_value)


def _quantize_e2m1(
    blocks: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    safe_scale = torch.where(scale > 0, scale, 1.0)
    normalized = blocks / safe_scale
    q, _, _ = quantize_minifloat(normalized.clamp(-FP4_MAX, FP4_MAX), E2M1)
    clipped = (normalized.abs() > FP4_MAX) | ((scale == 0) & (blocks != 0))
    return q * scale, clipped


@dataclass
class NVFP4Quantizer(QuantizerBase):
    """NVFP4 with 1D blocks and one FP32 global scale per tensor."""

    block_size: int = 16

    def quantize(
        self, x: torch.Tensor, *, name: str = "", kind: TensorKind
    ) -> QuantizationOutput:
        grouped = group_last_dim(x, self.block_size)
        blocks = grouped.blocks.to(torch.float32)
        block_amax = blocks.abs().amax(dim=-1, keepdim=True)
        global_amax = block_amax.amax()
        # Compute local scales relative to amax before multiplying by 448.
        # The ratio also avoids dividing by an underflowed FP32 global scale.
        e4m3_max = 448.0
        safe_amax = torch.where(global_amax > 0, global_amax, 1.0)
        global_scale = global_amax / (e4m3_max * FP4_MAX)
        block_scale = _round_fp8_scale(
            block_amax / safe_amax * e4m3_max,
            mantissa_bits=3,
            min_normal_exp=-6,
            max_value=e4m3_max,
        )
        q, clipped = _quantize_e2m1(blocks, block_scale * global_scale)
        restored = grouped.restore(q).to(dtype=x.dtype)
        self._record(
            name=name, kind=kind, original=x, quantized=restored,
            clipped=grouped.restore(clipped),
        )
        return QuantizationOutput(
            restored, {"global_scale": global_scale, "block_scale_e4m3": block_scale}
        )


@dataclass
class AMXFP4Quantizer(QuantizerBase):
    """AMXFP4 with two E5M2 scales per 32-element block, selected by sign."""

    def quantize(
        self, x: torch.Tensor, *, name: str = "", kind: TensorKind
    ) -> QuantizationOutput:
        grouped = group_last_dim(x, self.block_size)
        blocks = grouped.blocks.to(torch.float32)
        # Zero is a placeholder when one polarity is absent.
        signed_amax = torch.cat(
            (
                blocks.amax(dim=-1, keepdim=True).clamp_min(0),
                (-blocks.amin(dim=-1, keepdim=True)).clamp_min(0),
            ),
            dim=-1,
        )
        signed_scales = _round_fp8_scale(
            signed_amax / FP4_MAX,
            mantissa_bits=2,
            min_normal_exp=-14,
            max_value=57344.0,
        )
        scale = torch.where(blocks < 0, signed_scales[..., 1:], signed_scales[..., :1])
        q, clipped = _quantize_e2m1(blocks, scale)
        restored = grouped.restore(q).to(dtype=x.dtype)
        self._record(
            name=name, kind=kind, original=x, quantized=restored,
            clipped=grouped.restore(clipped),
        )
        return QuantizationOutput(restored, {"block_scales_e5m2": signed_scales})
