"""Tests do NOT require downloading any large model weights."""
import unittest
import torch
from hub_quant import quantize_and_compare


class HubVsMXFP4Tests(unittest.TestCase):
    def test_exact_reconstructions_known_scale(self):
        # A maximum of 4 causes X=1 (floor(log2(4/4))=0).
        x = torch.tensor([0.0, 0.5, 0.6, 0.8, 1.1, 1.4, 2.2, 3.2, 4.0] + [0.0]*23)
        c, std, hub = quantize_and_compare(x, return_reconstructions=True,
                                          equal_rel_tol=0.0)
        expected_std = [0, 0.5, 0.5, 1.0, 1.0, 1.5, 2.0, 3.0, 4.0]
        expected_hub = [0, 0.75, 0.75, 0.75, 1.25, 1.25, 2.5, 3.5, 5.0]
        self.assertTrue(torch.allclose(std[:9], torch.tensor(expected_std)))
        self.assertTrue(torch.allclose(hub[:9], torch.tensor(expected_hub)))
        self.assertEqual(c.finite_elements, 32)
        self.assertEqual(c.better + c.equal + c.worse, 32)

    def test_zero_and_negatives(self):
        x = torch.zeros(2, 36)
        c = quantize_and_compare(x)
        self.assertEqual(c.equal, 72)
        self.assertEqual(c.better, 0)
        self.assertEqual(c.worse, 0)
        self.assertEqual(c.finite_elements, 72)  # row padding must not count
        vals = torch.tensor([-4., -0.6, -0.0, 4.] + [0.0]*28)
        _, s, h = quantize_and_compare(vals, return_reconstructions=True)
        self.assertLess(h[1].item(), 0)
        self.assertLess(s[1].item(), 0)

    def test_nonfinite_ignored(self):
        x = torch.randn(64)
        x[5] = float('nan')
        x[22] = float('inf')
        c = quantize_and_compare(x)
        self.assertEqual(c.finite_elements, 62)
        self.assertEqual(c.nonfinite_elements, 2)
        self.assertEqual(c.better + c.equal + c.worse, 62)

    def test_row_k_blocks_independent(self):
        x = torch.ones(2, 33)
        x[0, 0] = 4
        x[1, 0] = 1.0
        c = quantize_and_compare(x)
        self.assertEqual(c.finite_elements, 66)
        self.assertEqual(c.better + c.equal + c.worse, 66)

    def test_rtne_midpoints(self):
        x = torch.tensor([0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 4.0] + [0.0]*25)
        _, std, _ = quantize_and_compare(x, return_reconstructions=True)
        # scale=1, E2M1 even-code ties at 0.75->1, 1.25->1, ...
        self.assertTrue(torch.equal(std[:6], torch.tensor([1.0, 1.0, 2.0, 2.0, 4.0, 4.0])))


if __name__ == '__main__':
    unittest.main()
