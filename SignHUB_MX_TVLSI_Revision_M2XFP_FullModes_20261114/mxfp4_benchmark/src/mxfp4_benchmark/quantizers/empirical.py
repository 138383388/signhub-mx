from __future__ import annotations

from dataclasses import dataclass

from .ocp import MXFP4Quantizer


@dataclass
class EmpiricalEvenMXFP4Quantizer(MXFP4Quantizer):
    """MXFP4 with the value-space RTNE ('Even') shared-scale rule."""

    scale_mode: str = "even"


@dataclass
class CeilMXFP4Quantizer(MXFP4Quantizer):
    """MXFP4 using ceil(log2(amax / max_finite)) shared scales."""

    scale_mode: str = "ceil"


@dataclass
class EmpiricalCeilMXFP4Quantizer(MXFP4Quantizer):
    """MXFP4 using ceil(log2(amax / 4)), matching the empirical-paper formula."""

    scale_mode: str = "ceil_empirical"
