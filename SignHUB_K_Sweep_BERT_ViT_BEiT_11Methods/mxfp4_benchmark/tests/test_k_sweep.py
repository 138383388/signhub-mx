from pathlib import Path
import json

import pandas as pd
import pytest
import torch

from mxfp4_benchmark.cli import build_parser
from mxfp4_benchmark.k_sweep import (
    K_SWEEP_METHODS, BASELINES, _validate_config, collect_summary,
    write_tables, run_from_config,
)
from mxfp4_benchmark.quantizers.hub_mxfp4 import HUBMXFP4ActivationQuantizer, HUBMXFP4WeightQuantizer
from mxfp4_benchmark.method_catalog import method_info
from mxfp4_benchmark.scheme_registry import build_scheme


def test_k_matrix_exact_11_and_4_ks():
    assert len(K_SWEEP_METHODS) == 11
    assert len(set(K_SWEEP_METHODS)) == 11
    x = torch.randn(2, 64)
    for k in (4, 8, 16, 32):
        for method in K_SWEEP_METHODS:
            s = build_scheme(method, subgroup_size=k)
            for kind, q in (("activation", s.activation_quantizer),("weight",s.weight_quantizer)):
                if q is None:
                    continue
                assert q.block_size == 32
                if isinstance(q, (HUBMXFP4ActivationQuantizer, HUBMXFP4WeightQuantizer)):
                    assert q.subgroup_size == k
                else:
                    assert q.subgroup_size == 8  # standard MXFP4 has no K-dependent metadata
                result = q.quantize(x,kind=kind)
                assert result.tensor.shape == x.shape
                assert torch.isfinite(result.tensor).all()
                meta_key = "subgroup_state" if kind == "activation" else "subgroup_mode"
                if meta_key in result.metadata:
                    assert result.metadata[meta_key].shape == (2,2,32//k)


def test_activation_hub_only_has_no_k_effect():
    x = torch.randn(2,64)
    a = build_scheme("ablation-a-hub",subgroup_size=4).activation_quantizer.quantize(x,kind="activation").tensor
    b = build_scheme("ablation-a-hub",subgroup_size=32).activation_quantizer.quantize(x,kind="activation").tensor
    assert torch.equal(a,b)


def test_budget_changes_with_k_and_baselines_do_not():
    for k in (4,8,16,32):
        w = method_info("signhub-w4a4-full",subgroup_size=k)
        assert abs(w["w_nominal_bits"]-(4.25+2/k))<1e-8
        assert abs(w["a_nominal_bits"]-(4.25+2/k))<1e-8
        assert method_info("mxfp4-w4a4",subgroup_size=k)["a_nominal_bits"]==4.25
        assert method_info("ablation-a-hub",subgroup_size=k)["a_nominal_bits"]==4.25
    with pytest.raises(ValueError):build_scheme("signhub-w-only",subgroup_size=3)


def test_cli_parses_k_sweep():
    args=build_parser().parse_args(["k-sweep","--config","configs/k_sweep_bert_vit_beit.json","--dry-run"])
    assert args.command=="k-sweep" and args.dry_run
    other=build_parser().parse_args(["glue-eval","--checkpoint","tmp","--task","sst2","--subgroup-size","16"])
    assert other.subgroup_size==16


def test_dry_run_never_attempts_model_load(tmp_path:Path,capsys):
    cfg={"models":[{"name":"BERT-test","kind":"glue","checkpoint":"/unavailable","task":"sst2"}],"K_values":[4,8,16,32]}
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps(cfg))
    run_from_config(manifest,dry_run=True)
    out=capsys.readouterr().out
    assert "46 个方法级评测" in out
    assert "K=32" in out


def test_synthetic_results_wide_and_baseline_deltas(tmp_path:Path):
    # No invented model accuracy: values are test fixtures, not reported science.
    entry={"name":"BERT-test", "kind":"glue", "checkpoint":"/test", "task":"sst2"}
    methods=["ablation-a-hub","signhub-w4a4-full"]
    for k in (4,8):
        folder=tmp_path/"BERT-test"/f"K{k}"
        folder.mkdir(parents=True)
        names=methods+(BASELINES if k==4 else [])
        acc={"fp32":0.93,"mxfp4-w4a4":0.86,"ablation-a-hub":0.87,"signhub-w4a4-full":0.90 if k==4 else 0.91}
        pd.DataFrame([{"scheme":m,"task":"sst2","split":"validation","subgroup_size":k,"accuracy":acc[m]} for m in names]).to_csv(folder/"sst2__results.csv",index=False)
    frame=collect_summary(tmp_path,[entry],[4,8],methods,True)
    assert len(frame)==6
    write_tables(frame,tmp_path,methods,[4,8],True)
    wide=pd.read_csv(tmp_path/"k_sweep_wide.csv")
    assert wide["FP32"].tolist()==[93.0,93.0]
    assert wide["MXFP4(32)"].tolist()==[86.0,86.0]
    assert wide["SignHUB W4A4"].tolist()==[90.0,91.0]
    delta=pd.read_csv(tmp_path/"k_sweep_delta_vs_baselines.csv")
    assert delta.loc[(delta.K==8)&(delta.scheme=="signhub-w4a4-full"),"delta_vs_FP32_points"].iloc[0]==pytest.approx(-2.0)
