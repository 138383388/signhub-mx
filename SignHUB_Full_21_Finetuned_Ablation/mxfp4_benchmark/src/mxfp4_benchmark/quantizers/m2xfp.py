from __future__ import annotations

from dataclasses import dataclass

import torch

from ..formats import (
    E2M1,
    E2M3,
    compute_mx_scale,
    decode_minifloat_codes,
    quantize_minifloat,
)
from ..grouping import group_last_dim, split_subgroups
from ..types import QuantizationOutput, TensorKind
from .base import QuantizerBase


def _metadata_count_dict(values: torch.Tensor, prefix: str) -> dict[str, int]:
    counts = torch.bincount(values.to(torch.int64).reshape(-1), minlength=4)
    return {f"{prefix}_{index:02b}": int(counts[index].item()) for index in range(4)}


@dataclass
class M2XFPActivationQuantizer(QuantizerBase):
    """M2XFP Elem-EM top-1 activation fake quantization.

    The implementation follows the paper's FP4 -> FP6, +1, high-bit clamp,
    metadata extraction, and decode -1 procedure. Top-1 is selected from the
    baseline quantized FP4 magnitudes; ties choose the lowest address.
    """

    def quantize(
        self, x: torch.Tensor, *, name: str = "", kind: TensorKind
    ) -> QuantizationOutput:
        grouped = group_last_dim(x, self.block_size)
        blocks = grouped.blocks.to(torch.float32)
        scale, scale_exp, zero_block = compute_mx_scale(blocks, mode="floor")
        normalized = blocks / scale

        base_q, base_codes, base_clipped = quantize_minifloat(
            normalized, E2M1, rounding="rtne"
        )
        source_sg = split_subgroups(normalized, self.subgroup_size)
        q_sg = split_subgroups(base_q, self.subgroup_size).clone()
        code_sg = split_subgroups(base_codes, self.subgroup_size)
        clipped_sg = split_subgroups(base_clipped, self.subgroup_size).clone()

        base_mag = code_sg & ((1 << E2M1.magnitude_bits) - 1)
        top_idx = torch.argmax(base_mag, dim=-1, keepdim=True)
        top_source = torch.gather(source_sg, -1, top_idx).squeeze(-1)
        top_base_code = torch.gather(code_sg, -1, top_idx).squeeze(-1)
        top_base_mag = top_base_code & ((1 << E2M1.magnitude_bits) - 1)
        top_sign = (top_base_code >> E2M1.magnitude_bits) & 1

        _, top_fp6_codes, _ = quantize_minifloat(
            top_source, E2M3, rounding="rtne"
        )
        top_fp6_mag = top_fp6_codes & ((1 << E2M3.magnitude_bits) - 1)

        encoded = top_fp6_mag + 1
        range_min = top_base_mag << 2
        range_max = range_min | 0b11
        encoded = torch.maximum(torch.minimum(encoded, range_max), range_min)
        metadata = encoded & 0b11

        decoded_mag = torch.clamp(encoded - 1, min=0)
        decoded_full = decoded_mag | (top_sign << E2M3.magnitude_bits)
        top_decoded = decode_minifloat_codes(decoded_full, E2M3)
        # Exact zero remains zero even though the temporary encoded value is 1.
        top_decoded = torch.where(top_base_mag == 0, torch.zeros_like(top_decoded), top_decoded)

        q_sg.scatter_(-1, top_idx, top_decoded.unsqueeze(-1))
        top_clip = top_source.abs() > 7.5
        clipped_sg.scatter_(-1, top_idx, top_clip.unsqueeze(-1))

        q_blocks = q_sg.reshape_as(blocks) * scale
        q_blocks = torch.where(zero_block, torch.zeros_like(q_blocks), q_blocks)
        restored = grouped.restore(q_blocks).to(dtype=x.dtype)
        clipped_restored = grouped.restore(clipped_sg.reshape_as(blocks))

        metadata_counts = _metadata_count_dict(metadata, "m2_act_meta")
        self._record(
            name=name,
            kind=kind,
            original=x,
            quantized=restored,
            clipped=clipped_restored,
            metadata_counts=metadata_counts,
        )
        return QuantizationOutput(
            restored,
            metadata={
                "scale_exponent": scale_exp,
                "top_index": top_idx.squeeze(-1),
                "subgroup_metadata": metadata,
            },
        )


@dataclass
class M2XFPWeightQuantizer(QuantizerBase):
    """M2XFP Sg-EM weight quantization with hierarchical MSE search."""

    def quantize(
        self, x: torch.Tensor, *, name: str = "", kind: TensorKind
    ) -> QuantizationOutput:
        grouped = group_last_dim(x, self.block_size)
        blocks = grouped.blocks.to(torch.float32)
        base_scale, base_exp, zero_block = compute_mx_scale(blocks, mode="floor")
        source_sg = split_subgroups(blocks, self.subgroup_size)

        best_group_error = torch.full(
            source_sg.shape[:-2], float("inf"), device=blocks.device
        )
        best_q = torch.zeros_like(source_sg)
        best_clip = torch.zeros_like(source_sg, dtype=torch.bool)
        best_k = torch.zeros(source_sg.shape[:-1], device=blocks.device, dtype=torch.int64)
        best_b = torch.zeros(source_sg.shape[:-2], device=blocks.device, dtype=torch.int64)

        for exponent_bias in (-1, 0, 1):
            group_scale = base_scale.unsqueeze(-2) * (2.0**exponent_bias)
            subgroup_best_error = torch.full(
                source_sg.shape[:-1], float("inf"), device=blocks.device
            )
            subgroup_best_q = torch.zeros_like(source_sg)
            subgroup_best_clip = torch.zeros_like(source_sg, dtype=torch.bool)
            subgroup_best_k = torch.zeros(
                source_sg.shape[:-1], device=blocks.device, dtype=torch.int64
            )

            for k in range(4):
                local_scale = group_scale * (1.0 + k / 4.0)
                normalized = source_sg / local_scale
                q_norm, _, clipped = quantize_minifloat(
                    normalized, E2M1, rounding="rtne"
                )
                candidate = q_norm * local_scale
                error = torch.mean((candidate - source_sg) ** 2, dim=-1)
                improve = error < subgroup_best_error
                subgroup_best_error = torch.where(improve, error, subgroup_best_error)
                subgroup_best_q = torch.where(
                    improve.unsqueeze(-1), candidate, subgroup_best_q
                )
                subgroup_best_clip = torch.where(
                    improve.unsqueeze(-1), clipped, subgroup_best_clip
                )
                subgroup_best_k = torch.where(
                    improve, torch.full_like(subgroup_best_k, k), subgroup_best_k
                )

            group_error = subgroup_best_error.sum(dim=-1)
            improve_group = group_error < best_group_error
            best_group_error = torch.where(improve_group, group_error, best_group_error)
            best_q = torch.where(improve_group[..., None, None], subgroup_best_q, best_q)
            best_clip = torch.where(
                improve_group[..., None, None], subgroup_best_clip, best_clip
            )
            best_k = torch.where(improve_group[..., None], subgroup_best_k, best_k)
            best_b = torch.where(
                improve_group,
                torch.full_like(best_b, exponent_bias),
                best_b,
            )

        zero_group = zero_block.squeeze(-1)
        best_b = torch.where(zero_group, torch.zeros_like(best_b), best_b)
        best_q = torch.where(zero_block.unsqueeze(-2), torch.zeros_like(best_q), best_q)

        q_blocks = best_q.reshape_as(blocks)
        restored = grouped.restore(q_blocks).to(dtype=x.dtype)
        clipped_restored = grouped.restore(best_clip.reshape_as(blocks))

        metadata_counts = _metadata_count_dict(best_k, "m2_weight_sgem")
        for bias in (-1, 0, 1):
            metadata_counts[f"m2_weight_bias_{bias:+d}"] = int(
                torch.count_nonzero(best_b == bias).item()
            )
        self._record(
            name=name,
            kind=kind,
            original=x,
            quantized=restored,
            clipped=clipped_restored,
            metadata_counts=metadata_counts,
        )
        return QuantizationOutput(
            restored,
            metadata={
                "base_scale_exponent": base_exp,
                "group_exponent_bias": best_b,
                "subgroup_metadata": best_k,
            },
        )
