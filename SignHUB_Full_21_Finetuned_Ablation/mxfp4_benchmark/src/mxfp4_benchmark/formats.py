from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import torch

RoundingMode = Literal["rtne", "truncate"]
ScaleMode = Literal[
    "floor",
    "ceil",
    "ceil_empirical",
    "even",
    "rtn1",
    "rtn2",
]


@dataclass(frozen=True)
class MiniFloatSpec:
    """Finite, saturating ExMy format used by OCP FP4/FP6 variants.

    The format has one sign bit, ``exponent_bits`` exponent bits and
    ``mantissa_bits`` explicit fraction bits. Exponent field zero denotes
    zero/subnormals. No encodings are reserved for Inf/NaN.
    """

    exponent_bits: int
    mantissa_bits: int
    bias: int
    name: str

    @property
    def magnitude_bits(self) -> int:
        return self.exponent_bits + self.mantissa_bits

    @property
    def total_bits(self) -> int:
        return 1 + self.magnitude_bits

    @property
    def magnitude_code_count(self) -> int:
        return 1 << self.magnitude_bits

    @property
    def max_exponent_field(self) -> int:
        return (1 << self.exponent_bits) - 1


E2M1 = MiniFloatSpec(2, 1, 1, "E2M1")
E2M2 = MiniFloatSpec(2, 2, 1, "E2M2")
E2M3 = MiniFloatSpec(2, 3, 1, "E2M3")
E3M0 = MiniFloatSpec(3, 0, 3, "E3M0")


@lru_cache(maxsize=None)
def _positive_codebook_cpu(spec: MiniFloatSpec) -> tuple[torch.Tensor, torch.Tensor]:
    values: list[float] = []
    codes: list[int] = []
    for exponent in range(1 << spec.exponent_bits):
        for mantissa in range(1 << spec.mantissa_bits):
            code = (exponent << spec.mantissa_bits) | mantissa
            if exponent == 0:
                value = (2.0 ** (1 - spec.bias)) * (
                    mantissa / float(1 << spec.mantissa_bits)
                )
            else:
                value = (2.0 ** (exponent - spec.bias)) * (
                    1.0 + mantissa / float(1 << spec.mantissa_bits)
                )
            values.append(value)
            codes.append(code)
    return torch.tensor(values, dtype=torch.float64), torch.tensor(codes, dtype=torch.int64)


def positive_codebook(
    spec: MiniFloatSpec, *, device: torch.device, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    values, codes = _positive_codebook_cpu(spec)
    return values.to(device=device, dtype=dtype), codes.to(device=device)


def decode_minifloat_codes(codes: torch.Tensor, spec: MiniFloatSpec) -> torch.Tensor:
    """Decode signed integer bit patterns into float32 values."""

    codes_i = codes.to(torch.int64)
    sign_shift = spec.magnitude_bits
    sign = (codes_i >> sign_shift) & 1
    magnitude_code = codes_i & ((1 << sign_shift) - 1)
    exponent = magnitude_code >> spec.mantissa_bits
    mantissa_mask = (1 << spec.mantissa_bits) - 1
    mantissa = magnitude_code & mantissa_mask

    exponent_f = exponent.to(torch.float32)
    mantissa_f = mantissa.to(torch.float32)
    if spec.mantissa_bits:
        frac = mantissa_f / float(1 << spec.mantissa_bits)
    else:
        frac = torch.zeros_like(mantissa_f)

    subnormal = torch.pow(
        torch.tensor(2.0, device=codes.device), 1 - spec.bias
    ) * frac
    normal = torch.pow(
        torch.tensor(2.0, device=codes.device), exponent_f - spec.bias
    ) * (1.0 + frac)
    magnitude = torch.where(exponent == 0, subnormal, normal)
    signed = torch.where(sign.bool(), -magnitude, magnitude)
    return signed


def decode_hub_codes(codes: torch.Tensor, spec: MiniFloatSpec) -> torch.Tensor:
    """Decode a HUB-style code with an implicit fixed 1 after the explicit LSB.

    The all-zero magnitude code remains exact zero. Every other finite code is
    reconstructed at the midpoint of its direct-truncation interval.
    """

    codes_i = codes.to(torch.int64)
    sign_shift = spec.magnitude_bits
    sign = (codes_i >> sign_shift) & 1
    magnitude_code = codes_i & ((1 << sign_shift) - 1)
    exponent = magnitude_code >> spec.mantissa_bits
    mantissa_mask = (1 << spec.mantissa_bits) - 1
    mantissa = magnitude_code & mantissa_mask

    exponent_f = exponent.to(torch.float32)
    mantissa_f = mantissa.to(torch.float32)
    denom = float(1 << spec.mantissa_bits)
    implicit = 1.0 / float(1 << (spec.mantissa_bits + 1))

    subnormal = torch.pow(
        torch.tensor(2.0, device=codes.device), 1 - spec.bias
    ) * (mantissa_f / denom + implicit)
    normal = torch.pow(
        torch.tensor(2.0, device=codes.device), exponent_f - spec.bias
    ) * (1.0 + mantissa_f / denom + implicit)
    magnitude = torch.where(exponent == 0, subnormal, normal)
    magnitude = torch.where(magnitude_code == 0, torch.zeros_like(magnitude), magnitude)
    return torch.where(sign.bool(), -magnitude, magnitude)


def _nearest_code_indices(
    abs_x: torch.Tensor, values: torch.Tensor, raw_codes: torch.Tensor
) -> torch.Tensor:
    """Return nearest code indices with ties-to-even on the encoded LSB."""

    n = values.numel()
    hi_unclamped = torch.searchsorted(values, abs_x.contiguous(), right=False)
    hi = hi_unclamped.clamp(0, n - 1)
    lo = (hi - 1).clamp(0, n - 1)

    v_hi = values[hi]
    v_lo = values[lo]
    d_hi = (abs_x - v_hi).abs()
    d_lo = (abs_x - v_lo).abs()

    choose_hi = d_hi < d_lo
    tie = d_hi == d_lo
    hi_is_even = (raw_codes[hi] & 1) == 0
    choose_hi = choose_hi | (tie & hi_is_even)
    return torch.where(choose_hi, hi, lo)


def quantize_minifloat(
    x: torch.Tensor,
    spec: MiniFloatSpec = E2M1,
    *,
    rounding: RoundingMode = "rtne",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Saturating fake-quantization to a finite mini-float format.

    Returns ``(dequantized, signed_codes, clipped_mask)``. Calculations are
    performed in float32 and the dequantized tensor is float32.
    """

    if rounding not in {"rtne", "truncate"}:
        raise ValueError(f"Unsupported element rounding mode: {rounding}")

    xf = x.to(torch.float32)
    values, raw_codes = positive_codebook(spec, device=xf.device, dtype=xf.dtype)
    max_value = float(_positive_codebook_cpu(spec)[0][-1])
    abs_x = xf.abs()
    sanitized = torch.nan_to_num(abs_x, nan=0.0, posinf=max_value, neginf=0.0)

    if rounding == "rtne":
        indices = _nearest_code_indices(sanitized, values, raw_codes)
    else:
        indices = torch.searchsorted(values, sanitized.contiguous(), right=True) - 1
        indices = indices.clamp(0, values.numel() - 1)

    magnitude_code = raw_codes[indices]
    # Canonicalize both +0 and -0 to the positive zero code.
    negative = (xf < 0) & (magnitude_code != 0)
    signed_codes = magnitude_code | (negative.to(torch.int64) << spec.magnitude_bits)
    dequantized = decode_minifloat_codes(signed_codes, spec)
    clipped = abs_x > max_value
    return dequantized, signed_codes, clipped


def quantize_hub(
    x: torch.Tensor, spec: MiniFloatSpec = E2M1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """HUB-style direct truncation followed by implicit-LSB reconstruction."""

    _, codes, _ = quantize_minifloat(x, spec, rounding="truncate")
    dequantized = decode_hub_codes(codes, spec)
    overflow_threshold = 2.0 ** (spec.max_exponent_field - spec.bias + 1)
    clipped = x.abs().to(torch.float32) >= overflow_threshold
    return dequantized, codes, clipped


def quantize_fixed_max_exponent(
    x: torch.Tensor,
    *,
    exponent_bits: int = 2,
    mantissa_bits: int = 3,
    bias: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize magnitudes with the exponent fixed to its maximum field.

    This emulates MX+ style BM encoding. For E2M3 the positive grid is
    ``{4.0, 4.5, ..., 7.5}``.
    """

    xf = x.to(torch.float32)
    exponent_field = (1 << exponent_bits) - 1
    base = 2.0 ** (exponent_field - bias)
    values = base * (
        1.0
        + torch.arange(1 << mantissa_bits, device=xf.device, dtype=xf.dtype)
        / float(1 << mantissa_bits)
    )
    raw_codes = torch.arange(values.numel(), device=xf.device, dtype=torch.int64)
    abs_x = torch.nan_to_num(xf.abs(), nan=values[0].item(), posinf=values[-1].item())
    indices = _nearest_code_indices(abs_x, values, raw_codes)
    magnitude = values[indices]
    dequantized = torch.where(xf < 0, -magnitude, magnitude)
    return dequantized, indices


def round_to_unbounded_mantissa(x: torch.Tensor, mantissa_bits: int) -> torch.Tensor:
    """Round positive values to a floating grid with an unbounded exponent."""

    xf = x.to(torch.float32)
    positive = xf > 0
    safe = torch.where(positive, xf, torch.ones_like(xf))
    exponent = torch.floor(torch.log2(safe))
    step = torch.pow(torch.tensor(2.0, device=xf.device), exponent - mantissa_bits)
    rounded = torch.round(safe / step) * step
    return torch.where(positive, rounded, torch.zeros_like(rounded))


def compute_mx_scale(
    blocks: torch.Tensor,
    *,
    mode: ScaleMode = "floor",
    max_power_of_two: float = 4.0,
    max_finite: float = 6.0,
    mantissa_bits: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute an E8M0 power-of-two decoding scale per last-dimension block.

    ``floor`` is the OCP-v1 rule. ``ceil`` is the destination-maximum rule
    used in the MXFP8 recipe and adapted here to E2M1. ``ceil_empirical``
    follows the paper's ``ceil(log2(amax) - maxExp)`` expression. ``even``
    rounds ``amax`` in value space before the OCP floor operation.
    """

    amax = blocks.to(torch.float32).abs().amax(dim=-1, keepdim=True)
    zero_block = amax == 0
    safe = torch.where(zero_block, torch.ones_like(amax), amax)

    if mode == "floor":
        exponent = torch.floor(torch.log2(safe / max_power_of_two))
    elif mode == "ceil":
        exponent = torch.ceil(torch.log2(safe / max_finite))
    elif mode == "ceil_empirical":
        exponent = torch.ceil(torch.log2(safe / max_power_of_two))
    elif mode == "even":
        rounded_amax = round_to_unbounded_mantissa(safe, mantissa_bits)
        rounded_amax = torch.where(
            rounded_amax > 0, rounded_amax, torch.ones_like(rounded_amax)
        )
        exponent = torch.floor(torch.log2(rounded_amax / max_power_of_two))
    elif mode == "rtn1":
        exponent = torch.round(torch.log2(safe / max_finite))
    elif mode == "rtn2":
        exponent = torch.round(torch.log2(safe / max_power_of_two))
    else:
        raise ValueError(f"Unsupported scale mode: {mode}")

    exponent = exponent.clamp(-127, 127)
    scale = torch.pow(torch.tensor(2.0, device=blocks.device), exponent)
    scale = torch.where(zero_block, torch.ones_like(scale), scale)
    exponent = torch.where(zero_block, torch.zeros_like(exponent), exponent)
    return scale, exponent.to(torch.int16), zero_block
