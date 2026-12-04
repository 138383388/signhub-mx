from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable

from .quantizers import (
    AMXFP4Quantizer,
    CeilMXFP4Quantizer,
    EmpiricalCeilMXFP4Quantizer,
    EmpiricalEvenMXFP4Quantizer,
    HUBMXFP4ActivationQuantizer,
    HUBMXFP4WeightQuantizer,
    M2XFPActivationQuantizer,
    M2XFPWeightQuantizer,
    MXFP4Quantizer,
    MXPlusQuantizer,
    NVFP4Quantizer,
    SuperMXAdaptedQuantizer,
)
from .stats import StatsCollector
from .types import TensorQuantizer

QuantizerFactory = Callable[[StatsCollector], TensorQuantizer]


@dataclass
class QuantizationScheme:
    name: str
    description: str
    collector: StatsCollector
    activation_quantizer: TensorQuantizer | None = None
    weight_quantizer: TensorQuantizer | None = None


@dataclass(frozen=True)
class SchemeDefinition:
    description: str
    activation_factory: QuantizerFactory | None = None
    weight_factory: QuantizerFactory | None = None


def _ocp(c: StatsCollector) -> MXFP4Quantizer:
    return MXFP4Quantizer(collector=c)


def _ocp16(c: StatsCollector) -> MXFP4Quantizer:
    """Research control: E2M1/E8M0 unchanged, 16 rather than 32 elements/block."""
    return MXFP4Quantizer(collector=c, block_size=16)


def _even(c: StatsCollector) -> EmpiricalEvenMXFP4Quantizer:
    return EmpiricalEvenMXFP4Quantizer(collector=c)


def _ceil(c: StatsCollector) -> CeilMXFP4Quantizer:
    return CeilMXFP4Quantizer(collector=c)


def _empirical_ceil(c: StatsCollector) -> EmpiricalCeilMXFP4Quantizer:
    return EmpiricalCeilMXFP4Quantizer(collector=c)


def _m2a(c: StatsCollector) -> M2XFPActivationQuantizer:
    return M2XFPActivationQuantizer(collector=c)


def _m2w(c: StatsCollector) -> M2XFPWeightQuantizer:
    return M2XFPWeightQuantizer(collector=c)


def _proposed_a(c: StatsCollector) -> HUBMXFP4ActivationQuantizer:
    return HUBMXFP4ActivationQuantizer(collector=c, variant="all_hub")


def _proposed_a_nohub(c: StatsCollector) -> HUBMXFP4ActivationQuantizer:
    return HUBMXFP4ActivationQuantizer(collector=c, variant="no_hub")


def _proposed_a_samehub(c: StatsCollector) -> HUBMXFP4ActivationQuantizer:
    return HUBMXFP4ActivationQuantizer(collector=c, variant="same_sign_hub")


def _proposed_a_top1hub(c: StatsCollector) -> HUBMXFP4ActivationQuantizer:
    return HUBMXFP4ActivationQuantizer(collector=c, variant="top1_hub")


def _proposed_w(c: StatsCollector) -> HUBMXFP4WeightQuantizer:
    return HUBMXFP4WeightQuantizer(collector=c)


def _mxplus(c: StatsCollector) -> MXPlusQuantizer:
    return MXPlusQuantizer(collector=c)


def _supermx(c: StatsCollector) -> SuperMXAdaptedQuantizer:
    return SuperMXAdaptedQuantizer(collector=c)


ABLATION_DEFINITIONS = {
    "ablation-a-sign-reuse": SchemeDefinition(
        "Same-sign E2M2 activations, MXFP4 otherwise. MXFP4 weights.",
        partial(HUBMXFP4ActivationQuantizer, variant="sign_reuse_only"),
        _ocp,
    ),
    "ablation-a-top1": SchemeDefinition(
        "Extra mantissa bit for mixed-sign Top-1 activations. MXFP4 weights.",
        partial(HUBMXFP4ActivationQuantizer, variant="top1_only"),
        _ocp,
    ),
    "ablation-a-hub": SchemeDefinition(
        "E2M1-HUB activations at the MXFP4 scale. MXFP4 weights.",
        partial(HUBMXFP4ActivationQuantizer, variant="hub_only"),
        _ocp,
    ),
    "ablation-a-sign-reuse-top1": SchemeDefinition(
        "Same-sign E2M2 and mixed-sign Top-1, standard grids. MXFP4 weights.",
        _proposed_a_nohub,
        _ocp,
    ),
    "ablation-w-hub": SchemeDefinition(
        "MXFP4 activations. Weight MSE search over {standard, HUB} at 1X.",
        _ocp,
        partial(HUBMXFP4WeightQuantizer, enable_half_scale=False),
    ),
    "ablation-w-scale": SchemeDefinition(
        "MXFP4 activations. Standard-grid weight MSE search over {1X, 0.5X}.",
        _ocp,
        partial(HUBMXFP4WeightQuantizer, enable_hub=False),
    ),
    "ablation-w-hub-scale": SchemeDefinition(
        "MXFP4 activations. Weight MSE search over all four paper modes.",
        _ocp,
        _proposed_w,
    ),
    "ablation-w4a4-no-act-hub": SchemeDefinition(
        "SignHUB-MX with standard activation grids and all four weight modes.",
        _proposed_a_nohub,
        _proposed_w,
    ),
    "nvfp4-w4a4": SchemeDefinition(
        "NVFP4 E2M1, 16-element 1D E4M3 blocks and FP32 per-tensor scale.",
        NVFP4Quantizer,
        NVFP4Quantizer,
    ),
    "amxfp4-w4a4": SchemeDefinition(
        "AMXFP4 E2M1, two sign-selected E5M2 scales per 32-element block.",
        AMXFP4Quantizer,
        AMXFP4Quantizer,
    ),
}

# Preserve the previous 15-scheme preset for backwards comparison.
REVISION_MAIN_SCHEMES = [
    "m2xfp-w4a4",
    "signhub-w-only",
    "signhub-a-only",
    "signhub-w4a4-full",
]
LEGACY_ABLATION_SCHEMES = [
    "mxfp4-w4a4", *REVISION_MAIN_SCHEMES, *ABLATION_DEFINITIONS
]

# Full 21-column table in the user's requested order. No numerical duplicates
# from the old `proposed-*` alias names. "ablation" resolves to this list.
FULL_ABLATION_SCHEMES = [
    "fp32",
    "mxfp4-w4a4",
    "nvfp4-w4a4",
    "amxfp4-w4a4",
    "m2xfp-w4a4",
    "ablation-a-sign-reuse",
    "ablation-a-top1",
    "ablation-a-hub",
    "ablation-a-sign-reuse-top1",
    "ablation-w-hub",
    "ablation-w-scale",
    "ablation-w-hub-scale",
    "ablation-w4a4-no-act-hub",
    "signhub-w-only",
    "signhub-a-only",
    "signhub-w4a4-full",
    "empirical-even-w4a4",
    "nvidia-ceil-w4a4",
    "mxplus-w4a4",
    "supermx-adapted-w4a4",
    "mxfp4-16-w4a4",
]
# Older public code imports ABLATION_SCHEMES. Keep it as the non-FP32 list
# so fp32,ablation remains valid with the CLI deduplication logic.
ABLATION_SCHEMES = [s for s in FULL_ABLATION_SCHEMES if s != "fp32"]


SCHEME_DEFINITIONS: dict[str, SchemeDefinition] = {
    "fp32": SchemeDefinition("No fake quantization."),
    "mxfp4-a": SchemeDefinition("OCP MXFP4 activations only.", _ocp, None),
    "mxfp4-w": SchemeDefinition("OCP MXFP4 weights only.", None, _ocp),
    "mxfp4-w4a4": SchemeDefinition("OCP MXFP4(32), E2M1/E8M0, 4.25 bits/element W4A4.", _ocp, _ocp),
    "mxfp4-16-w4a4": SchemeDefinition(
        "Research MXFP4(16) control: E2M1/E8M0, 4 + 8/16 = 4.5 bits/element W4A4 (nonstandard block size).",
        _ocp16, _ocp16,
    ),
    "m2xfp-a": SchemeDefinition("M2XFP Elem-EM top-1 activations only.", _m2a, None),
    "m2xfp-w": SchemeDefinition("M2XFP Sg-EM adaptive weights only.", None, _m2w),
    "m2xfp-w4a4": SchemeDefinition("M2XFP activation and weight paths.", _m2a, _m2w),
    "proposed-a": SchemeDefinition(
        "Supplied sign-reuse + top-1 + all-HUB activation scheme.",
        _proposed_a,
        None,
    ),
    "proposed-w": SchemeDefinition(
        "Supplied offline {1X,0.5X} x {ordinary,HUB} weight scheme.",
        None,
        _proposed_w,
    ),
    "proposed-w4a4": SchemeDefinition(
        "Supplied activation and weight schemes, kept independent.",
        _proposed_a,
        _proposed_w,
    ),
    # Descriptive aliases for the TVLSI revision. They are backed by exactly
    # the same factories as `proposed-a`, `proposed-w`, and `proposed-w4a4`.
    "signhub-w-only": SchemeDefinition(
        "SignHUB-MX FULL weight scheme {STD/HUB} x {1X/0.5X}; FP32 activations (W4A32).",
        None,
        _proposed_w,
    ),
    "signhub-a-only": SchemeDefinition(
        "FP32 weights; SignHUB-MX FULL sign-reuse + Top-1 + HUB activations (W32A4).",
        _proposed_a,
        None,
    ),
    "signhub-w4a4-full": SchemeDefinition(
        "SignHUB-MX FULL activation sign reuse + Top-1 + HUB and full weight four-mode search (W4A4).",
        _proposed_a,
        _proposed_w,
    ),
    "proposed-a2-nohub": SchemeDefinition(
        "Activation ablation A2: sign reuse + top-1, no HUB.",
        _proposed_a_nohub,
        None,
    ),
    "proposed-a3-same-sign-hub": SchemeDefinition(
        "Activation ablation A3: HUB only for same-sign subgroups.",
        _proposed_a_samehub,
        None,
    ),
    "proposed-a6-top1-hub": SchemeDefinition(
        "Activation ablation: only mixed-subgroup top-1 uses HUB.",
        _proposed_a_top1hub,
        None,
    ),
    "empirical-even-w4a4": SchemeDefinition(
        "Empirical-study value-space Even scale rounding, E2M1 W4A4.",
        _even,
        _even,
    ),
    "empirical-ceil-w4a4": SchemeDefinition(
        "Empirical-study ceil(log2(amax/4)) scale rounding, E2M1 W4A4.",
        _empirical_ceil,
        _empirical_ceil,
    ),
    "nvidia-ceil-w4a4": SchemeDefinition(
        "MXFP8 recipe adapted to MXFP4: ceil(log2(amax/6)) W4A4.",
        _ceil,
        _ceil,
    ),
    "mxplus-w4a4": SchemeDefinition(
        "MX+ recommended low-overhead path: MXFP4+ activations, OCP MXFP4 weights.",
        _mxplus,
        _ocp,
    ),
    "mxplus-both-w4a4": SchemeDefinition(
        "MXFP4+ on both activations and weights.",
        _mxplus,
        _mxplus,
    ),
    **ABLATION_DEFINITIONS,
    "supermx-adapted-w4a4": SchemeDefinition(
        "Controlled MXFP4 adaptation of Super Microscaling max-exponent indices.",
        _supermx,
        _supermx,
    ),
}

DEFAULT_SCHEMES = [
    "fp32",
    "mxfp4-a",
    "mxfp4-w",
    "mxfp4-w4a4",
    "m2xfp-a",
    "m2xfp-w",
    "m2xfp-w4a4",
    "proposed-a",
    "proposed-w",
    "proposed-w4a4",
    "empirical-even-w4a4",
    "nvidia-ceil-w4a4",
    "mxplus-w4a4",
    "supermx-adapted-w4a4",
]


def list_schemes() -> dict[str, str]:
    return {name: definition.description for name, definition in SCHEME_DEFINITIONS.items()}


def build_scheme(
    name: str, *, collect_stats: bool = False, subgroup_size: int = 8
) -> QuantizationScheme:
    """Make the scheme. K=subgroup_size; MX block remains exactly 32.

    Only SignHUB activation/weight quantizers use the subgroup size. Standard
    MXFP4 and HUB-only elementwise grids are intentionally K-independent.
    """
    if subgroup_size not in (4, 8, 16, 32):
        raise ValueError("subgroup_size (K) must be 4, 8, 16, or 32")
    try:
        definition = SCHEME_DEFINITIONS[name]
    except KeyError as exc:
        available = ", ".join(sorted(SCHEME_DEFINITIONS))
        raise KeyError(f"Unknown quantization scheme '{name}'. Available: {available}") from exc

    collector = StatsCollector(enabled=collect_stats)
    activation = (
        definition.activation_factory(collector)
        if definition.activation_factory is not None
        else None
    )
    weight = (
        definition.weight_factory(collector)
        if definition.weight_factory is not None
        else None
    )
    for quantizer in (activation, weight):
        if isinstance(quantizer, (HUBMXFP4ActivationQuantizer, HUBMXFP4WeightQuantizer)):
            if quantizer.block_size != 32:
                raise AssertionError("K sweep requires the original MX scale block size of 32")
            quantizer.subgroup_size = subgroup_size
    return QuantizationScheme(
        name=name,
        description=definition.description,
        collector=collector,
        activation_quantizer=activation,
        weight_quantizer=weight,
    )
