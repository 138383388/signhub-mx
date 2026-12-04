import torch

from mxfp4_benchmark.formats import (
    E2M1,
    E2M2,
    compute_mx_scale,
    decode_hub_codes,
    decode_minifloat_codes,
    quantize_hub,
    quantize_minifloat,
)


def test_e2m1_codebook_exact():
    codes = torch.arange(8, dtype=torch.int64)
    values = decode_minifloat_codes(codes, E2M1)
    expected = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    torch.testing.assert_close(values, expected)


def test_e2m1_negative_codes():
    codes = torch.arange(8, dtype=torch.int64) | (1 << E2M1.magnitude_bits)
    values = decode_minifloat_codes(codes, E2M1)
    expected = -torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    torch.testing.assert_close(values, expected)


def test_rtne_tie_goes_to_even_code():
    # Halfway between E2M1 codes 2 (1.0, even) and 3 (1.5, odd).
    q, codes, _ = quantize_minifloat(torch.tensor([1.25]), E2M1, rounding="rtne")
    assert int(codes.item()) == 2
    assert float(q.item()) == 1.0


def test_hub_grid_and_zero_special_case():
    codes = torch.arange(8, dtype=torch.int64)
    values = decode_hub_codes(codes, E2M1)
    expected = torch.tensor([0.0, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0])
    torch.testing.assert_close(values, expected)
    q, _, _ = quantize_hub(torch.tensor([0.0, 0.49, 0.51, 1.2]), E2M1)
    torch.testing.assert_close(q, torch.tensor([0.0, 0.0, 0.75, 1.25]))


def test_e2m2_hub_max():
    max_code = torch.tensor([(1 << E2M2.magnitude_bits) - 1])
    assert float(decode_hub_codes(max_code, E2M2).item()) == 7.5


def test_scale_rules():
    blocks = torch.tensor([[[6.1] + [0.0] * 31, [5.9] + [0.0] * 31]])
    floor_scale, _, _ = compute_mx_scale(blocks, mode="floor")
    ceil_scale, _, _ = compute_mx_scale(blocks, mode="ceil")
    # OCP P=4: 6.1/4 lies in [1,2), so floor scale is 1.
    assert float(floor_scale[0, 0, 0]) == 1.0
    # Destination max=6: 6.1 needs scale 2, while 5.9 fits scale 1.
    assert float(ceil_scale[0, 0, 0]) == 2.0
    assert float(ceil_scale[0, 1, 0]) == 1.0
