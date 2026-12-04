"""21-mode completeness, real 16-element quantization, resumable reporting."""
from pathlib import Path

import pandas as pd
import pytest
import torch

from mxfp4_benchmark.cli import build_parser
from mxfp4_benchmark.method_catalog import METHOD_LABELS, method_info
from mxfp4_benchmark.quantizers.ocp import MXFP4Quantizer
from mxfp4_benchmark.reporting import summarize_results
from mxfp4_benchmark.resume import evaluation_signature, existing_rows, append_and_save
from mxfp4_benchmark.scheme_registry import (
    FULL_ABLATION_SCHEMES, LEGACY_ABLATION_SCHEMES, build_scheme,
)
from mxfp4_benchmark.stats import StatsCollector
from mxfp4_benchmark.vision_imagenet import ImageNetEvalConfig, _load_model


def test_21_scheme_preset_has_all_requested_methods_and_no_duplicates():
    assert len(FULL_ABLATION_SCHEMES) == 21
    assert len(set(FULL_ABLATION_SCHEMES)) == 21
    assert len(set(METHOD_LABELS.values())) == 21
    assert set(FULL_ABLATION_SCHEMES) == set(METHOD_LABELS)
    assert FULL_ABLATION_SCHEMES[0] == "fp32"
    assert FULL_ABLATION_SCHEMES[-1] == "mxfp4-16-w4a4"
    parser = build_parser()
    for preset in ("ablation", "full-ablation", "fp32,ablation"):
        args = parser.parse_args([
            "glue-eval", "--checkpoint", "some/path", "--task", "sst2", "--schemes", preset,
        ])
        assert args.schemes == FULL_ABLATION_SCHEMES
    args = parser.parse_args([
        "glue-eval", "--checkpoint", "some/path", "--task", "sst2", "--schemes", "legacy-ablation",
    ])
    assert args.schemes == LEGACY_ABLATION_SCHEMES
    assert len(args.schemes) == 15


def test_mxfp4_16_uses_same_fp4_grid_but_16element_e8m0_scales():
    torch.manual_seed(19)
    # Each half has substantially different magnitude; 16-element blocks
    # cannot be emulated merely by aliasing the original 32-element scheme.
    source = torch.cat((torch.full((2, 16), 0.2), torch.full((2, 16), 5.1)), dim=-1)
    s16 = build_scheme("mxfp4-16-w4a4")
    s32 = build_scheme("mxfp4-w4a4")
    assert s16.weight_quantizer.block_size == 16
    assert s16.activation_quantizer.block_size == 16
    assert s32.activation_quantizer.block_size == 32
    actual = s16.activation_quantizer.quantize(source, kind="activation")
    reference = MXFP4Quantizer(StatsCollector(), block_size=16).quantize(source, kind="activation")
    torch.testing.assert_close(actual.tensor, reference.tensor, rtol=0, atol=0)
    torch.testing.assert_close(actual.metadata["scale_exponent"], reference.metadata["scale_exponent"])
    assert actual.metadata["scale_exponent"].shape == (2, 2, 1)
    assert s32.activation_quantizer.quantize(source, kind="activation").metadata["scale_exponent"].shape == (2, 1, 1)
    assert not torch.equal(actual.tensor, s32.activation_quantizer.quantize(source, kind="activation").tensor)
    assert method_info("mxfp4-16-w4a4")["w_nominal_bits"] == 4.5
    assert method_info("mxfp4-w4a4")["a_nominal_bits"] == 4.25


def test_resume_persists_each_scheme_and_refuses_wrong_configuration(tmp_path: Path):
    path = tmp_path / "sst2__results.csv"
    signature = evaluation_signature(task="sst2", checkpoint="fixed", seed=42)
    rows: list[dict] = []
    append_and_save(rows, [{"scheme": "fp32", "accuracy": .9}], signature=signature, target=path)
    append_and_save(rows, [{"scheme": "mxfp4-w4a4", "accuracy": .87}], signature=signature, target=path)
    saved = existing_rows(path, signature=signature, resume=True)
    assert len(saved) == 2
    assert saved[1]["method_label"] == "MXFP4(32)"
    assert existing_rows(path, signature=signature, resume=False) == []
    with pytest.raises(ValueError, match="Cannot resume"):
        existing_rows(path, signature=evaluation_signature(task="sst2", seed=123), resume=True)


def test_summary_wide_has_21_comparable_columns_and_keeps_models_separate(tmp_path: Path):
    for model in ("bert-base-uncased", "bert-large-uncased"):
        dest = tmp_path / model
        dest.mkdir()
        pd.DataFrame({
            "checkpoint": [f"/models/{model}/sst2"] * 3,
            "task": ["sst2"] * 3,
            "split": ["validation"] * 3,
            "scheme": ["fp32", "mxfp4-w4a4", "mxfp4-16-w4a4"],
            "accuracy": [0.9, 0.85, 0.88],
        }).to_csv(dest / "sst2__results.csv", index=False)
    path = tmp_path / "summary_all.csv"
    summary = summarize_results(tmp_path, path)
    wide = pd.read_csv(tmp_path / "summary_all_wide.csv")
    assert len(summary) == 6
    assert len(wide) == 2
    assert (wide["MXFP4(32)"] == .85).all()
    assert (wide["MXFP4(16)"] == .88).all()
    assert (wide["drop_vs_FP32__MXFP4(16)"].round(6) == 2.0).all()


def test_imagenet_finetuned_checkpoint_is_required_when_requested(tmp_path: Path):
    config = ImageNetEvalConfig(model="cvt_13", data_dir="any", schemes=["fp32"],
                                local_models_root=str(tmp_path), require_local_checkpoints=True)
    with pytest.raises(FileNotFoundError, match="Local checkpoint required"):
        _load_model(config)
