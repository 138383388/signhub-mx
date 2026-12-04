from pathlib import Path

import pandas as pd
import torch

from mxfp4_benchmark.cli import build_parser
from mxfp4_benchmark.quantizers import AMXFP4Quantizer, NVFP4Quantizer
from mxfp4_benchmark.reporting import summarize_results
from mxfp4_benchmark.scheme_registry import FULL_ABLATION_SCHEMES, LEGACY_ABLATION_SCHEMES, build_scheme
from mxfp4_benchmark.stats import StatsCollector


def test_ablation_cli_preset():
    parser = build_parser()
    args = parser.parse_args(
        ["glue-eval", "--checkpoint", "example", "--task", "sst2", "--schemes", "ablation"]
    )
    assert args.schemes == FULL_ABLATION_SCHEMES
    assert len(args.schemes) == len(set(args.schemes)) == 21
    assert "m2xfp-w4a4" in args.schemes
    assert "signhub-w-only" in args.schemes
    assert "signhub-a-only" in args.schemes
    assert "signhub-w4a4-full" in args.schemes
    assert "proposed-w4a4" not in args.schemes  # avoid duplicate alias evaluation
    for name in args.schemes:
        scheme = build_scheme(name)
        if name != "fp32":
            assert scheme.activation_quantizer is not None or scheme.weight_quantizer is not None
    for name in ("m2xfp-w4a4", "signhub-w4a4-full"):
        scheme = build_scheme(name)
        assert scheme.activation_quantizer is not None
        assert scheme.weight_quantizer is not None
    weight_only = build_scheme("signhub-w-only")
    activation_only = build_scheme("signhub-a-only")
    assert weight_only.activation_quantizer is None
    assert weight_only.weight_quantizer is not None
    assert activation_only.activation_quantizer is not None
    assert activation_only.weight_quantizer is None


def test_activation_ablation_isolates_each_branch():
    x = torch.tensor([[4.75, 1.25] + [0.0] * 6 + [4.75, -4.875] + [0.0] * 6])

    def quantize(name):
        return build_scheme(name).activation_quantizer.quantize(x, kind="activation")

    mx = quantize("mxfp4-w4a4").tensor
    sign = quantize("ablation-a-sign-reuse").tensor
    top = quantize("ablation-a-top1")
    both = quantize("ablation-a-sign-reuse-top1").tensor
    hub = quantize("ablation-a-hub").tensor

    assert sign[0, 0] == 5.0
    assert sign[0, 1] == 1.25
    assert torch.equal(sign[:, 8:], mx[:, 8:])

    # Stored E2M1 magnitudes tie at 4.0, so the first mixed lane wins.
    assert top.metadata["top_index"][0, 0, 1] == 0
    assert top.tensor[0, 8] == 5.0
    assert torch.equal(top.tensor[:, :8], mx[:, :8])
    assert torch.equal(top.tensor[:, 9:], mx[:, 9:])
    assert torch.equal(both, torch.cat((sign[:, :8], top.tensor[:, 8:]), dim=-1))
    assert hub[0, 0] == hub[0, 8] == 5.0
    assert hub[0, 9] == -5.0


def test_weight_candidate_search_and_combined_scheme():
    # The first subgroup favors the ordinary half scale, and the second HUB.
    x = torch.tensor([[0.25] * 8 + [1.25] * 8 + [4.0] * 8 + [0.0] * 8])

    def weights(name):
        return build_scheme(name).weight_quantizer.quantize(x, kind="weight")

    scale = weights("ablation-w-scale")
    hub = weights("ablation-w-hub")
    both = weights("ablation-w-hub-scale")
    assert scale.metadata["subgroup_mode"].tolist() == [[[2, 0, 0, 0]]]
    assert hub.metadata["subgroup_mode"].tolist() == [[[0, 1, 0, 0]]]
    assert both.metadata["subgroup_mode"].tolist() == [[[2, 1, 0, 0]]]
    combined = build_scheme("ablation-w4a4-no-act-hub")
    activation = build_scheme("ablation-a-sign-reuse-top1").activation_quantizer
    assert torch.equal(
        combined.activation_quantizer.quantize(x, kind="activation").tensor,
        activation.quantize(x, kind="activation").tensor,
    )
    assert torch.equal(weights(combined.name).tensor, both.tensor)


def test_nvfp4_uses_one_global_scale_and_rounded_e4m3_local_scales():
    x = torch.zeros(2, 17)
    x[0, 0] = 2688.0
    x[1, 0] = 65.0
    x[1, 16] = 0.004
    result = NVFP4Quantizer(StatsCollector()).quantize(x, kind="activation")
    assert result.metadata["global_scale"] == 1.0
    assert result.metadata["block_scale_e4m3"].squeeze(-1).tolist() == [
        [448.0, 0.0], [11.0, 0.0]
    ]
    assert result.tensor.shape == x.shape
    assert result.tensor[0, 0] == 2688.0
    assert result.tensor[1, 0] == 66.0
    assert result.tensor[1, 16] == 0.0


def test_amxfp4_matches_the_acl_paper_appendix_b3_example():
    x = torch.linspace(-4.9, 31.0, 1024)
    quantizer = AMXFP4Quantizer(StatsCollector(), block_size=1024)
    result = quantizer.quantize(x, kind="activation")
    assert result.metadata["block_scales_e5m2"].flatten().tolist() == [5.0, 0.875]
    assert result.tensor.unique().tolist() == [
        -5.25, -3.5, -2.625, -1.75, -1.3125, -0.875, -0.4375,
        0.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0,
    ]


def test_summary_aligns_mxfp4_per_model_task_and_split(tmp_path: Path):
    pd.DataFrame({
        "scheme": ["mxfp4-w4a4", "nvfp4-w4a4"],
        "task": ["stsb"] * 2,
        "split": ["validation"] * 2,
        "pearson": [0.8, 0.9],
        "combined_score": [0.7, 0.8],
    }).to_csv(tmp_path / "stsb__results.csv", index=False)
    pd.DataFrame({
        "scheme": ["mxfp4-w4a4", "nvfp4-w4a4"],
        "dataset": ["imagenet-1k-val"] * 2,
        "top1": [0.5, 0.48],
    }).to_csv(tmp_path / "vit__imagenet_results.csv", index=False)
    result = summarize_results(tmp_path, tmp_path / "summary.csv")
    assert result["primary_metric"].tolist() == ["combined_score"] * 2 + ["top1"] * 2
    assert result["delta_vs_mxfp4_pp"].round(4).tolist() == [0.0, 10.0, 0.0, -2.0]
