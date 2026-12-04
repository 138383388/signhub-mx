import torch

from mxfp4_benchmark.quantizers import (
    HUBMXFP4ActivationQuantizer,
    HUBMXFP4WeightQuantizer,
    M2XFPActivationQuantizer,
    M2XFPWeightQuantizer,
    MXFP4Quantizer,
    MXPlusQuantizer,
    SuperMXAdaptedQuantizer,
)
from mxfp4_benchmark.stats import StatsCollector


def _collector():
    return StatsCollector(enabled=True)


def test_all_quantizers_preserve_shape_and_finiteness():
    x = torch.randn(3, 70)
    quantizers = [
        MXFP4Quantizer(_collector()),
        M2XFPActivationQuantizer(_collector()),
        M2XFPWeightQuantizer(_collector()),
        HUBMXFP4ActivationQuantizer(_collector()),
        HUBMXFP4WeightQuantizer(_collector()),
        MXPlusQuantizer(_collector()),
        SuperMXAdaptedQuantizer(_collector()),
    ]
    for quantizer in quantizers:
        out = quantizer.quantize(x, name="test", kind="activation").tensor
        assert out.shape == x.shape
        assert torch.isfinite(out).all()


def test_m2xfp_top1_tie_uses_lowest_address():
    # 4.1 and 4.2 both map to the same baseline E2M1 value under scale 1.
    x = torch.zeros(1, 32)
    x[0, :8] = torch.tensor([4.1, 4.2, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0])
    q = M2XFPActivationQuantizer(_collector())
    result = q.quantize(x, name="tie", kind="activation")
    assert int(result.metadata["top_index"][0, 0, 0]) == 0


def test_proposed_activation_states():
    x = torch.zeros(1, 32)
    x[0, 0:8] = torch.arange(1, 9)  # 00 all nonnegative
    x[0, 8:16] = -torch.arange(1, 9)  # 01 all nonpositive
    x[0, 16:24] = torch.tensor([1, -2, 3, -4, 5, -6, 7, -8])  # 10/11
    # Last subgroup is all zero and deterministically maps to 00.
    q = HUBMXFP4ActivationQuantizer(_collector(), variant="all_hub")
    result = q.quantize(x, name="states", kind="activation")
    states = result.metadata["subgroup_state"][0, 0]
    assert int(states[0]) == 0
    assert int(states[1]) == 1
    assert int(states[2]) in (2, 3)
    assert int(states[3]) == 0


def test_proposed_weight_modes_are_valid():
    x = torch.randn(4, 65)
    q = HUBMXFP4WeightQuantizer(_collector())
    result = q.quantize(x, name="weights", kind="weight")
    modes = result.metadata["subgroup_mode"]
    assert modes.min() >= 0 and modes.max() <= 3


def test_m2_weight_metadata_is_valid():
    x = torch.randn(4, 65)
    q = M2XFPWeightQuantizer(_collector())
    result = q.quantize(x, name="weights", kind="weight")
    k = result.metadata["subgroup_metadata"]
    b = result.metadata["group_exponent_bias"]
    assert k.min() >= 0 and k.max() <= 3
    assert set(torch.unique(b).tolist()).issubset({-1, 0, 1})


def test_row_boundaries_are_not_crossed():
    # Row 0 has tiny values; row 1 has a huge value. If rows were mixed, the
    # first row would be destroyed by row 1's scale.
    x = torch.cat(
        [
            torch.full((1, 33), 0.125),
            torch.cat([torch.full((1, 32), 0.125), torch.tensor([[1024.0]])], dim=1),
        ],
        dim=0,
    )
    q = MXFP4Quantizer(_collector())
    y = q.quantize(x, name="rows", kind="activation").tensor
    assert torch.count_nonzero(y[0]) > 0
