from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from ..formats import (
    E2M1,
    E2M2,
    ScaleMode,
    compute_mx_scale,
    decode_hub_codes,
    decode_minifloat_codes,
    quantize_hub,
    quantize_minifloat,
)
from ..grouping import group_last_dim, split_subgroups
from ..types import QuantizationOutput, TensorKind
from .base import QuantizerBase

ActivationVariant = Literal[
    "all_hub",
    "no_hub",
    "same_sign_hub",
    "top1_hub",
    "sign_reuse_only",
    "top1_only",
    "hub_only",
]


def _mode_counts(modes: torch.Tensor, prefix: str) -> dict[str, int]:
    counts = torch.bincount(modes.to(torch.int64).reshape(-1), minlength=4)
    return {f"{prefix}_{index:02b}": int(counts[index].item()) for index in range(4)}


def _decode_constrained_extra_bit(
    source: torch.Tensor,
    base_codes: torch.Tensor,
    *,
    use_hub: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create an E2M2 value whose high E2M1 bits equal ``base_codes``.

    Returns decoded values, E2M2 signed codes, b2 metadata, and a high-bit
    consistency mask. This is used for mixed-sign top-1 subgroups where the
    decoder re-identifies the enhanced element from unchanged base FP4 bits.
    """

    if use_hub:
        _, candidate_codes, _ = quantize_hub(source, E2M2)
    else:
        _, candidate_codes, _ = quantize_minifloat(source, E2M2, rounding="rtne")

    base_mag = base_codes & ((1 << E2M1.magnitude_bits) - 1)
    base_sign = (base_codes >> E2M1.magnitude_bits) & 1
    candidate_mag = candidate_codes & ((1 << E2M2.magnitude_bits) - 1)
    range_min = base_mag << 1
    range_max = range_min | 1
    constrained_mag = torch.maximum(torch.minimum(candidate_mag, range_max), range_min)
    constrained_full = constrained_mag | (base_sign << E2M2.magnitude_bits)

    if use_hub:
        decoded = decode_hub_codes(constrained_full, E2M2)
    else:
        decoded = decode_minifloat_codes(constrained_full, E2M2)
    decoded = torch.where(base_mag == 0, torch.zeros_like(decoded), decoded)
    b2 = constrained_mag & 1
    high_match = (constrained_mag >> 1) == base_mag
    return decoded, constrained_full, b2, high_match


@dataclass
class HUBMXFP4ActivationQuantizer(QuantizerBase):
    """Sign-reuse and HUB-augmented activation quantizer from the supplied plan."""

    variant: ActivationVariant = "all_hub"
    scale_mode: ScaleMode = "floor"

    def quantize(
        self, x: torch.Tensor, *, name: str = "", kind: TensorKind
    ) -> QuantizationOutput:
        grouped = group_last_dim(x, self.block_size)
        blocks = grouped.blocks.to(torch.float32)
        scale, scale_exp, zero_block = compute_mx_scale(
            blocks, mode=self.scale_mode
        )
        normalized = blocks / scale
        if self.variant in {"all_hub", "hub_only"}:
            base_q, base_codes, base_clipped = quantize_hub(normalized, E2M1)
        else:
            base_q, base_codes, base_clipped = quantize_minifloat(
                normalized, E2M1, rounding="rtne"
            )

        metadata = {"scale_exponent": scale_exp}
        if self.variant == "hub_only":
            restored = grouped.restore(base_q * scale).to(dtype=x.dtype)
            self._record(
                name=name,
                kind=kind,
                original=x,
                quantized=restored,
                clipped=grouped.restore(base_clipped),
            )
            return QuantizationOutput(restored, metadata)

        source_sg = split_subgroups(normalized, self.subgroup_size)
        q_sg = split_subgroups(base_q, self.subgroup_size)
        clipped_sg = split_subgroups(base_clipped, self.subgroup_size)
        all_nonnegative = torch.all(source_sg >= 0, dim=-1)
        # All-zero subgroups are deterministically assigned state 00.
        all_nonpositive = torch.all(source_sg <= 0, dim=-1) & ~all_nonnegative
        same_sign = all_nonnegative | all_nonpositive
        mixed = ~same_sign
        modes = all_nonpositive.to(torch.int64) + 2 * mixed.to(torch.int64)

        if self.variant != "top1_only":
            if self.variant in {"all_hub", "same_sign_hub"}:
                same_q, same_codes, same_clipped = quantize_hub(source_sg.abs(), E2M2)
            else:
                same_q, same_codes, same_clipped = quantize_minifloat(
                    source_sg.abs(), E2M2, rounding="rtne"
                )
            same_q = torch.where(source_sg < 0, -same_q, same_q)
            q_sg = torch.where(same_sign.unsqueeze(-1), same_q, q_sg)
            clipped_sg = torch.where(same_sign.unsqueeze(-1), same_clipped, clipped_sg)
            metadata["same_sign_e2m2_codes"] = same_codes

        scalar_metrics = {}
        if self.variant != "sign_reuse_only":
            base_code_sg = split_subgroups(base_codes, self.subgroup_size)
            base_mag = base_code_sg & ((1 << E2M1.magnitude_bits) - 1)
            # Encoder and decoder choose the first maximum of the stored E2M1
            # magnitude codes, so ties do not require a position index.
            top_idx = torch.argmax(base_mag, dim=-1, keepdim=True)
            top_source = torch.gather(source_sg, -1, top_idx).squeeze(-1)
            top_base_code = torch.gather(base_code_sg, -1, top_idx).squeeze(-1)
            top_uses_hub = self.variant in {"all_hub", "top1_hub"}
            top_decoded, top_codes, b2, high_match = _decode_constrained_extra_bit(
                top_source, top_base_code, use_hub=top_uses_hub
            )

            existing_top = torch.gather(q_sg, -1, top_idx).squeeze(-1)
            selected_top = torch.where(mixed, top_decoded, existing_top)
            q_sg = q_sg.scatter(-1, top_idx, selected_top.unsqueeze(-1))

            top_limit = 7.5 if top_uses_hub else 7.0
            existing_clip = torch.gather(clipped_sg, -1, top_idx).squeeze(-1)
            selected_clip = torch.where(mixed, top_source.abs() > top_limit, existing_clip)
            clipped_sg = clipped_sg.scatter(-1, top_idx, selected_clip.unsqueeze(-1))

            modes = torch.where(mixed, 2 + b2, modes)
            metadata.update(top_index=top_idx.squeeze(-1), top_e2m2_codes=top_codes)
            if self.collector.enabled:
                mixed_count = int(mixed.sum().item())
                matching_count = int((high_match & mixed).sum().item())
                scalar_metrics["top1_high_bit_consistency"] = (
                    matching_count / mixed_count if mixed_count else 1.0
                )

        q_blocks = q_sg.reshape_as(blocks) * scale
        q_blocks = torch.where(zero_block, torch.zeros_like(q_blocks), q_blocks)
        restored = grouped.restore(q_blocks).to(dtype=x.dtype)

        if self.collector.enabled:
            scalar_metrics["same_sign_subgroup_ratio"] = float(
                same_sign.to(torch.float32).mean().item()
            )
            self._record(
                name=name,
                kind=kind,
                original=x,
                quantized=restored,
                clipped=grouped.restore(clipped_sg.reshape_as(blocks)),
                metadata_counts=_mode_counts(modes, "proposed_act_state"),
                scalar_metrics=scalar_metrics,
            )
        metadata["subgroup_state"] = modes
        return QuantizationOutput(restored, metadata)


@dataclass
class HUBMXFP4WeightQuantizer(QuantizerBase):
    """Offline subgroup MSE search over the enabled scale and grid choices."""

    scale_mode: ScaleMode = "floor"
    enable_hub: bool = True
    enable_half_scale: bool = True

    def quantize(
        self, x: torch.Tensor, *, name: str = "", kind: TensorKind
    ) -> QuantizationOutput:
        grouped = group_last_dim(x, self.block_size)
        blocks = grouped.blocks.to(torch.float32)
        base_scale, base_exp, zero_block = compute_mx_scale(
            blocks, mode=self.scale_mode
        )
        source_sg = split_subgroups(blocks, self.subgroup_size)
        group_scale = base_scale.unsqueeze(-2)

        best_error = torch.full(
            source_sg.shape[:-1], float("inf"), device=blocks.device
        )
        best_q = torch.zeros_like(source_sg)
        best_clip = torch.zeros_like(source_sg, dtype=torch.bool)
        best_mode = torch.zeros(
            source_sg.shape[:-1], device=blocks.device, dtype=torch.int64
        )

        candidate_modes = [0]
        if self.enable_hub:
            candidate_modes.append(1)
        if self.enable_half_scale:
            candidate_modes.append(2)
        if self.enable_hub and self.enable_half_scale:
            candidate_modes.append(3)

        for mode in candidate_modes:
            use_half_scale = mode >= 2
            use_hub = (mode & 1) == 1
            local_scale = group_scale * (0.5 if use_half_scale else 1.0)
            normalized = source_sg / local_scale
            if use_hub:
                q_norm, _, clipped = quantize_hub(normalized, E2M1)
            else:
                q_norm, _, clipped = quantize_minifloat(
                    normalized, E2M1, rounding="rtne"
                )
            candidate = q_norm * local_scale
            error = torch.mean((candidate - source_sg) ** 2, dim=-1)
            improve = error < best_error
            best_error = torch.where(improve, error, best_error)
            best_q = torch.where(improve.unsqueeze(-1), candidate, best_q)
            best_clip = torch.where(improve.unsqueeze(-1), clipped, best_clip)
            best_mode = torch.where(
                improve, torch.full_like(best_mode, mode), best_mode
            )

        best_q = torch.where(zero_block.unsqueeze(-2), torch.zeros_like(best_q), best_q)
        q_blocks = best_q.reshape_as(blocks)
        restored = grouped.restore(q_blocks).to(dtype=x.dtype)
        if self.collector.enabled:
            self._record(
                name=name,
                kind=kind,
                original=x,
                quantized=restored,
                clipped=grouped.restore(best_clip.reshape_as(blocks)),
                metadata_counts=_mode_counts(best_mode, "proposed_weight_mode"),
            )
        return QuantizationOutput(
            restored,
            metadata={
                "base_scale_exponent": base_exp,
                "subgroup_mode": best_mode,
            },
        )
