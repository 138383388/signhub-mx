from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class GroupedTensor:
    blocks: torch.Tensor
    original_shape: tuple[int, ...]
    padded_last_dim: int
    pad: int

    def restore(self, blocks: torch.Tensor) -> torch.Tensor:
        flat_rows = blocks.reshape(-1, self.padded_last_dim)
        if self.pad:
            flat_rows = flat_rows[:, : -self.pad]
        return flat_rows.reshape(self.original_shape)


def group_last_dim(x: torch.Tensor, block_size: int = 32) -> GroupedTensor:
    """Group each independent row along its last dimension.

    Leading dimensions are flattened only after row boundaries have been
    established, so neither activation tokens nor weight rows are mixed.
    """

    if x.ndim == 0:
        raise ValueError("A scalar cannot be grouped along a last dimension")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    original_shape = tuple(x.shape)
    last_dim = original_shape[-1]
    pad = (-last_dim) % block_size
    padded = F.pad(x, (0, pad)) if pad else x
    padded_last_dim = last_dim + pad
    blocks = padded.reshape(-1, padded_last_dim // block_size, block_size)
    return GroupedTensor(blocks, original_shape, padded_last_dim, pad)


def split_subgroups(blocks: torch.Tensor, subgroup_size: int = 8) -> torch.Tensor:
    if blocks.shape[-1] % subgroup_size:
        raise ValueError(
            f"block size {blocks.shape[-1]} is not divisible by subgroup size {subgroup_size}"
        )
    return blocks.reshape(*blocks.shape[:-1], blocks.shape[-1] // subgroup_size, subgroup_size)
