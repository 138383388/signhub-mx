from pathlib import Path

import torch

from mxfp4_benchmark.vision_imagenet import _extract_logits, _resolve_val_dir


def test_extract_logits_tensor_and_hf_like():
    x = torch.randn(2, 5)
    assert _extract_logits(x) is x

    class Output:
        logits = x

    assert _extract_logits(Output()) is x


def test_extract_logits_conformer_sums_two_heads():
    a = torch.tensor([[1.0, 2.0]])
    b = torch.tensor([[3.0, 4.0]])
    result = _extract_logits([a, b])
    assert torch.equal(result, a + b)


def test_resolve_val_dir_prefers_validation(tmp_path: Path):
    (tmp_path / "val" / "n0002").mkdir(parents=True)
    (tmp_path / "validation" / "n0001").mkdir(parents=True)
    assert _resolve_val_dir(str(tmp_path)) == (tmp_path / "validation").resolve()
