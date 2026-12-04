"""Regression tests for the four main TVLSI revision comparisons.

Tests are deliberately data-only. They do not require Hugging Face models,
weights, or the evaluation datasets.
"""

from copy import deepcopy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mxfp4_benchmark.cli import build_parser
from mxfp4_benchmark.modules import FakeQuantLinear
from mxfp4_benchmark.quantizers import (
    HUBMXFP4ActivationQuantizer,
    HUBMXFP4WeightQuantizer,
    M2XFPActivationQuantizer,
    M2XFPWeightQuantizer,
)
from mxfp4_benchmark.scheme_registry import ABLATION_SCHEMES, build_scheme


@pytest.mark.parametrize(
    ("alias", "original", "kind"),
    [
        ("signhub-a-only", "proposed-a", "activation"),
        ("signhub-w-only", "proposed-w", "weight"),
        ("signhub-w4a4-full", "proposed-w4a4", "activation"),
        ("signhub-w4a4-full", "proposed-w4a4", "weight"),
    ],
)
def test_signhub_new_names_reuse_original_full_quantizers(alias, original, kind):
    # A row containing an all-positive, an all-negative, and mixed-sign group.
    torch.manual_seed(14)
    x = torch.randn(3, 37) * 3.1
    q_alias = getattr(build_scheme(alias), f"{kind}_quantizer")
    q_old = getattr(build_scheme(original), f"{kind}_quantizer")
    assert type(q_alias) is type(q_old)
    actual = q_alias.quantize(x, kind=kind).tensor
    expected = q_old.quantize(x, kind=kind).tensor
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_full_modes_use_paper_quantizers_not_partial_ablation():
    w_only = build_scheme("signhub-w-only")
    a_only = build_scheme("signhub-a-only")
    both = build_scheme("signhub-w4a4-full")
    m2 = build_scheme("m2xfp-w4a4")

    assert w_only.activation_quantizer is None
    assert isinstance(w_only.weight_quantizer, HUBMXFP4WeightQuantizer)
    assert w_only.weight_quantizer.enable_hub
    assert w_only.weight_quantizer.enable_half_scale

    assert a_only.weight_quantizer is None
    assert isinstance(a_only.activation_quantizer, HUBMXFP4ActivationQuantizer)
    assert a_only.activation_quantizer.variant == "all_hub"

    assert isinstance(both.activation_quantizer, HUBMXFP4ActivationQuantizer)
    assert both.activation_quantizer.variant == "all_hub"
    assert isinstance(both.weight_quantizer, HUBMXFP4WeightQuantizer)
    assert both.weight_quantizer.enable_hub
    assert both.weight_quantizer.enable_half_scale

    assert isinstance(m2.activation_quantizer, M2XFPActivationQuantizer)
    assert isinstance(m2.weight_quantizer, M2XFPWeightQuantizer)


def test_linear_wrapper_quantizes_only_requested_operand():
    torch.manual_seed(11)
    base = nn.Linear(32, 4).eval()
    x = torch.randn(5, 32) * 2.1

    w_only = FakeQuantLinear(deepcopy(base), build_scheme("signhub-w-only"), "layer")
    a_only = FakeQuantLinear(deepcopy(base), build_scheme("signhub-a-only"), "layer")
    both = FakeQuantLinear(deepcopy(base), build_scheme("signhub-w4a4-full"), "layer")

    assert w_only.quantized_weight is not None
    assert a_only.quantized_weight is None
    assert both.quantized_weight is not None

    torch.testing.assert_close(
        w_only(x), F.linear(x, w_only.quantized_weight, w_only.base.bias), rtol=0, atol=0
    )
    act_quant = a_only.scheme.activation_quantizer.quantize(x, kind="activation").tensor
    torch.testing.assert_close(
        a_only(x), F.linear(act_quant, a_only.base.weight, a_only.base.bias), rtol=0, atol=0
    )
    both_quant = both.scheme.activation_quantizer.quantize(x, kind="activation").tensor
    torch.testing.assert_close(
        both(x), F.linear(both_quant, both.quantized_weight, both.base.bias), rtol=0, atol=0
    )

    # Existing high-precision model parameters are retained and unaffected.
    torch.testing.assert_close(w_only.base.weight, base.weight, rtol=0, atol=0)
    torch.testing.assert_close(a_only.base.weight, base.weight, rtol=0, atol=0)
    torch.testing.assert_close(both.base.weight, base.weight, rtol=0, atol=0)


def test_m2xfp_w4a4_outputs_are_finite_and_have_separate_metadata():
    torch.manual_seed(42)
    x = torch.randn(2, 41)
    scheme = build_scheme("m2xfp-w4a4", collect_stats=True)
    a = scheme.activation_quantizer.quantize(x, kind="activation")
    w = scheme.weight_quantizer.quantize(x, kind="weight")
    for item in (a, w):
        assert item.tensor.shape == x.shape
        assert torch.isfinite(item.tensor).all()
    assert "top_index" in a.metadata
    assert "subgroup_metadata" in a.metadata
    assert "subgroup_metadata" in w.metadata
    assert "group_exponent_bias" in w.metadata


def test_revision_preset_is_nonduplicated_and_can_include_fp32():
    parser = build_parser()
    args = parser.parse_args([
        "glue-eval", "--checkpoint", "dummy", "--task", "sst2",
        "--schemes", "fp32,ablation",
    ])
    assert args.schemes == ["fp32", *ABLATION_SCHEMES]
    assert len(args.schemes) == len(set(args.schemes)) == 21
    assert set(("mxfp4-w4a4", "m2xfp-w4a4", "signhub-w-only", "signhub-a-only", "signhub-w4a4-full")) <= set(args.schemes)
