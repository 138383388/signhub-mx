"""Elementwise MXFP4 (E2M1 RTNE) vs HUB-style E2M1/truncate comparison.

No model forward pass is performed: these are *weight reconstruction errors*.
Both methods share a 32-element E8M0 power-of-two scale, chosen using P=4:
    X = 2**floor(log2(max(abs(block))/4))
Standard E2M1 magnitude grid: 0, .5, 1, 1.5, 2, 3, 4, 6.
HUB-style reconstruction grid: 0, .75, 1.25, 1.75, 2.5, 3.5, 5, 7.
The HUB index is obtained by truncating in ordinary E2M1 intervals.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

MX_BLOCK = 32
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
HUB_VALUES = (0.0, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0)
# Midpoint boundaries for standard round-to-nearest E2M1.
STD_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# Truncation thresholds for HUB-style codebook.
HUB_THRESHOLDS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass
class Counts:
    better: int = 0
    equal: int = 0
    worse: int = 0
    finite_elements: int = 0
    nonfinite_elements: int = 0
    standard_abs_error_sum: float = 0.0
    hub_abs_error_sum: float = 0.0
    standard_sq_error_sum: float = 0.0
    hub_sq_error_sum: float = 0.0

    def add(self, other: "Counts") -> None:
        for key in self.__dataclass_fields__:
            setattr(self, key, getattr(self, key) + getattr(other, key))

    def as_dict(self) -> Dict[str, float | int]:
        n = max(1, self.finite_elements)
        return {
            **{k: getattr(self, k) for k in self.__dataclass_fields__},
            "better_pct": 100.0 * self.better / n,
            "equal_pct": 100.0 * self.equal / n,
            "worse_pct": 100.0 * self.worse / n,
            "standard_mae": self.standard_abs_error_sum / n,
            "hub_mae": self.hub_abs_error_sum / n,
            "standard_mse": self.standard_sq_error_sum / n,
            "hub_mse": self.hub_sq_error_sum / n,
        }


def quantize_and_compare(
    values: torch.Tensor,
    *,
    block_size: int = MX_BLOCK,
    equal_rel_tol: float = 1e-6,
    equal_abs_tol: float = 0.0,
    return_reconstructions: bool = False,
):
    """Compare reconstructing each FP element using the same MX block scale.

    Shape: 1-D vectors treated as a continuous row. For higher dimensional
    tensors, the last dimension is the K dimension and rows are independent;
    incomplete K blocks are zero-padded *without counting padding elements*.

    The relative equality tolerance is measured against the shared MX scale X,
    rather than individual input values (which can be exactly zero).
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if equal_rel_tol < 0 or equal_abs_tol < 0:
        raise ValueError("Equality tolerances must be >= 0")
    if values.numel() == 0:
        return (Counts(), None, None) if return_reconstructions else Counts()

    x = values.detach().to(torch.float32)
    if x.ndim == 0:
        x = x.reshape(1)
    if x.ndim == 1:
        rows = x.reshape(1, -1)
    else:
        rows = x.reshape(-1, x.shape[-1])
    row_length = rows.shape[1]
    pad_per_row = (-row_length) % block_size
    valid = torch.isfinite(rows)
    clean = torch.where(valid, rows, torch.zeros_like(rows))

    if pad_per_row:
        clean = torch.nn.functional.pad(clean, (0, pad_per_row), value=0.0)
        valid = torch.nn.functional.pad(valid, (0, pad_per_row), value=False)

    blocks = clean.reshape(-1, block_size)
    valid_blocks = valid.reshape(-1, block_size)
    vmax = blocks.abs().amax(dim=1)
    # E8M0 exponent range; zero blocks choose X=1 and reconstruct as zero.
    log_exp = torch.floor(torch.log2(torch.where(vmax > 0, vmax / 4.0, torch.ones_like(vmax))))
    exp = log_exp.clamp(-127, 127)
    scale = torch.where(vmax > 0, torch.exp2(exp), torch.ones_like(vmax))
    y = blocks.abs() / scale.unsqueeze(1)

    std_bounds = torch.tensor(STD_MIDPOINTS, device=x.device, dtype=torch.float32)
    hub_bounds = torch.tensor(HUB_THRESHOLDS, device=x.device, dtype=torch.float32)
    std_levels = torch.tensor(E2M1_VALUES, device=x.device, dtype=torch.float32)
    hub_levels = torch.tensor(HUB_VALUES, device=x.device, dtype=torch.float32)

    std_idx = torch.bucketize(y.contiguous(), std_bounds, right=False)
    # Exact midpoint tie-to-even: codes 1,3,5 are odd and round to the upper code.
    tie_round_up = (y == 0.75) | (y == 1.75) | (y == 3.5)
    std_idx = std_idx + tie_round_up.to(std_idx.dtype)
    hub_idx = torch.bucketize(y.contiguous(), hub_bounds, right=True)

    std_x = torch.copysign(std_levels[std_idx] * scale.unsqueeze(1), blocks)
    hub_x = torch.copysign(hub_levels[hub_idx] * scale.unsqueeze(1), blocks)
    std_err = (blocks - std_x).abs()
    hub_err = (blocks - hub_x).abs()
    diff = hub_err - std_err
    tol = equal_abs_tol + equal_rel_tol * scale.unsqueeze(1)
    better = valid_blocks & (diff < -tol)
    worse = valid_blocks & (diff > tol)
    equal = valid_blocks & ~(better | worse)

    cnt = Counts(
        better=int(better.sum().item()),
        equal=int(equal.sum().item()),
        worse=int(worse.sum().item()),
        finite_elements=int(valid_blocks.sum().item()),
        nonfinite_elements=int(values.numel() - valid_blocks.sum().item()),
        standard_abs_error_sum=float(std_err[valid_blocks].double().sum().item()),
        hub_abs_error_sum=float(hub_err[valid_blocks].double().sum().item()),
        standard_sq_error_sum=float(std_err[valid_blocks].double().square().sum().item()),
        hub_sq_error_sum=float(hub_err[valid_blocks].double().square().sum().item()),
    )
    assert cnt.better + cnt.equal + cnt.worse == cnt.finite_elements

    if return_reconstructions:
        std_out = std_x.reshape(clean.shape)[:, :row_length].reshape(x.shape)
        hub_out = hub_x.reshape(clean.shape)[:, :row_length].reshape(x.shape)
        if values.ndim == 0:
            std_out, hub_out = std_out.reshape(()), hub_out.reshape(())
        return cnt, std_out, hub_out
    return cnt
