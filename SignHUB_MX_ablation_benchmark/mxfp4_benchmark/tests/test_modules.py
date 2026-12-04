import torch
import torch.nn as nn

from mxfp4_benchmark.modules import FakeQuantLinear, apply_fake_quantization
from mxfp4_benchmark.scheme_registry import build_scheme


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(10, 8)
        self.block = nn.Sequential(nn.ReLU(), nn.Linear(8, 4))

    def forward(self, x):
        return self.block(self.first(x))


def test_linear_replacement_and_forward():
    model = TinyModel().eval()
    scheme = build_scheme("proposed-w4a4", collect_stats=True)
    applied = apply_fake_quantization(model, scheme)
    assert len(applied.wrapped_modules) == 2
    assert isinstance(model.first, FakeQuantLinear)
    y = model(torch.randn(2, 10))
    assert y.shape == (2, 4)
    assert torch.isfinite(y).all()


def test_exclusion_pattern():
    model = TinyModel().eval()
    scheme = build_scheme("mxfp4-w4a4")
    applied = apply_fake_quantization(model, scheme, exclude_patterns=[r"block\.1"])
    assert applied.wrapped_modules == ("first",)
    assert isinstance(model.first, FakeQuantLinear)
    assert isinstance(model.block[1], nn.Linear)
