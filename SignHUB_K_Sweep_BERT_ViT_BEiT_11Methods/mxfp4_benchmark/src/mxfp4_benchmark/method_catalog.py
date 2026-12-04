"""Full ablation ordering and non-empirical metadata for result exports.

Bit budgets are *theoretical encoded* bits per element, not the memory used by
float32 fake-quantization. A value of None means no unambiguous accounting is
implemented (e.g. model-specific NVFP4 global scales or adapted SMX indices).
"""
from __future__ import annotations

from .scheme_registry import FULL_ABLATION_SCHEMES

METHOD_LABELS = {
    "fp32": "FP32",
    "mxfp4-w4a4": "MXFP4(32)",
    "nvfp4-w4a4": "NVFP4",
    "amxfp4-w4a4": "AMXFP4",
    "m2xfp-w4a4": "M²XFP",
    "ablation-a-sign-reuse": "Abl:A-SignReuse",
    "ablation-a-top1": "Abl:A-Top1",
    "ablation-a-hub": "Abl:A-Hub",
    "ablation-a-sign-reuse-top1": "Abl:A-SR+Top1",
    "ablation-w-hub": "Abl:W-Hub",
    "ablation-w-scale": "Abl:W-Scale",
    "ablation-w-hub-scale": "Abl:W-Hub+Scale",
    "ablation-w4a4-no-act-hub": "W4A4(no act-Hub)",
    "signhub-w-only": "SignHUB W-only",
    "signhub-a-only": "SignHUB A-only",
    "signhub-w4a4-full": "SignHUB W4A4",
    "empirical-even-w4a4": "Empirical [14] (Even)",
    "nvidia-ceil-w4a4": "Recipes [15] (adapted)",
    "mxplus-w4a4": "MX+ [17]",
    "supermx-adapted-w4a4": "SMX [18] (adapted)",
    "mxfp4-16-w4a4": "MXFP4(16)",
}
# Specific nominal overhead comes from E8M0 per 32 (or per 16) and
# 2-bit/subgroup paper-layout slots. This does *not* account for padding,
# activations' live memory, index tags for adapted methods, or a tensor scale.
NOMINAL_BITS = {
    "fp32": (32.0, 32.0),
    "mxfp4-w4a4": (4.25, 4.25),
    "mxfp4-16-w4a4": (4.5, 4.5),
    "nvfp4-w4a4": (4.5, 4.5),  # plus per-tensor FP32 scale amortization
    "amxfp4-w4a4": (4.5, 4.5),
    "ablation-a-sign-reuse": (4.25, 4.5),
    "ablation-a-top1": (4.25, 4.5),
    "ablation-a-hub": (4.25, 4.25),
    "ablation-a-sign-reuse-top1": (4.25, 4.5),
    "ablation-w-hub": (4.5, 4.25),
    "ablation-w-scale": (4.5, 4.25),
    "ablation-w-hub-scale": (4.5, 4.25),
    "ablation-w4a4-no-act-hub": (4.5, 4.5),
    "signhub-w-only": (4.5, 32.0),
    "signhub-a-only": (32.0, 4.5),
    "signhub-w4a4-full": (4.5, 4.5),
    "empirical-even-w4a4": (4.25, 4.25),
    "nvidia-ceil-w4a4": (4.25, 4.25),
}


def method_info(scheme_name: str, *, subgroup_size: int = 8) -> dict[str, object]:
    """Nominal method bit budget, adjusting 2-bit subgroup metadata for K.

    These numbers are layout estimates, NOT actual fake-quant GPU memory.
    """
    bits = NOMINAL_BITS.get(scheme_name, (None, None))
    subgroup_a = {
        "ablation-a-sign-reuse", "ablation-a-top1",
        "ablation-a-sign-reuse-top1", "ablation-w4a4-no-act-hub",
        "signhub-a-only", "signhub-w4a4-full",
    }
    subgroup_w = {
        "ablation-w-hub", "ablation-w-scale", "ablation-w-hub-scale",
        "ablation-w4a4-no-act-hub", "signhub-w-only", "signhub-w4a4-full",
    }
    if subgroup_size not in (4, 8, 16, 32):
        raise ValueError("K must be one of 4, 8, 16, 32")
    w, a = bits
    if scheme_name in subgroup_w:
        w = 4.25 + 2.0 / subgroup_size
    if scheme_name in subgroup_a:
        a = 4.25 + 2.0 / subgroup_size
    bits = (w, a)
    notes = ""
    if scheme_name == "mxfp4-16-w4a4":
        notes = "Experimental non-OCP block size, E8M0/16"
    elif scheme_name == "nvfp4-w4a4":
        notes = "Nominal 4.5 + per-tensor FP32 scale / tensor elements"
    elif scheme_name in {"nvidia-ceil-w4a4", "supermx-adapted-w4a4"}:
        notes = "Adapted from cited paper; not an official bit-exact implementation"
    elif scheme_name in {"ablation-w-hub", "ablation-w-scale"}:
        notes = "W overhead counted as fixed 2-bit/8-element paper metadata slot"
    return {
        "method_label": METHOD_LABELS.get(scheme_name, scheme_name),
        "method_order": FULL_ABLATION_SCHEMES.index(scheme_name)
        if scheme_name in FULL_ABLATION_SCHEMES else None,
        "w_nominal_bits": bits[0],
        "a_nominal_bits": bits[1],
        "method_notes": notes,
    }
