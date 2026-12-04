import csv
import tempfile
import unittest
from pathlib import Path

import torch

from llm_benchmark import build_parser
from llm_experiments.model_quant import WEIGHT_QUANTIZERS, quantize_weight_in_place
from llm_experiments.protocol import HUB_SWEEP_METHODS, hub_configuration
from llm_experiments.reporting import summarize, write_json
from mxfp4_benchmark.formats import E2M1, compute_mx_scale, quantize_hub, quantize_minifloat
from mxfp4_benchmark.grouping import group_last_dim, split_subgroups
from mxfp4_benchmark.quantizers.hub_mxfp4 import HUBOnlyWeightQuantizer
from mxfp4_benchmark.stats import StatsCollector


class HubGroupSweepTests(unittest.TestCase):
    def test_each_k_uses_its_own_grid_selection_and_the_same_32_element_scale(self):
        generator = torch.Generator().manual_seed(71)
        source = torch.randn(5, 67, generator=generator)
        source[:, 31] = 12.0
        source[-1].zero_()
        grouped = group_last_dim(source, 32)
        scale, exponent, _ = compute_mx_scale(grouped.blocks)
        outputs = {}
        for k, method in HUB_SWEEP_METHODS.items():
            with self.subTest(k=k):
                quantizer = WEIGHT_QUANTIZERS[method](StatsCollector())
                result = quantizer.quantize(source, kind="weight")
                original = split_subgroups(grouped.blocks, k)
                normalized = original / scale.unsqueeze(-2)
                std = quantize_minifloat(normalized, E2M1)[0] * scale.unsqueeze(-2)
                hub = quantize_hub(normalized, E2M1)[0] * scale.unsqueeze(-2)
                prefer_hub = ((hub - original)**2).sum(-1) < ((std - original)**2).sum(-1)
                expected = torch.where(prefer_hub.unsqueeze(-1), hub, std)
                torch.testing.assert_close(result.tensor, grouped.restore(expected.reshape_as(grouped.blocks)),
                                           rtol=0, atol=0)
                torch.testing.assert_close(result.metadata["base_scale_exponent"], exponent, rtol=0, atol=0)
                self.assertTrue(torch.isin(result.metadata["subgroup_mode"], torch.tensor([0, 1])).all())
                self.assertFalse(quantizer.enable_half_scale)
                self.assertEqual(quantizer.subgroup_size, k)
                chunked = source.clone()
                quantize_weight_in_place(chunked, quantizer, chunk_elements=80, name="projection")
                torch.testing.assert_close(chunked, result.tensor, rtol=0, atol=0)
                self.assertEqual(hub_configuration(method)["equivalent_weight_bits"], 4.25 + 1 / k)
                outputs[k] = result.tensor
        self.assertFalse(torch.equal(outputs[4], outputs[32]))
        for smaller, larger in zip((4, 8, 16), (8, 16, 32)):
            self.assertLessEqual(float(((outputs[smaller] - source)**2).sum()),
                                 float(((outputs[larger] - source)**2).sum()) + 1e-5)
        legacy = HUBOnlyWeightQuantizer(StatsCollector()).quantize(source, kind="weight")
        torch.testing.assert_close(outputs[8], legacy.tensor, rtol=0, atol=0)

    def test_default_cli_exposes_four_hub_only_sizes(self):
        args = build_parser().parse_args(["run"])
        self.assertEqual(args.hub_group_sizes, [4, 8, 16, 32])
        self.assertIsNone(args.methods)
        self.assertEqual(args.tracks, ["weight-only"])

    def test_sweep_table_keeps_sizes_tracks_and_runs_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for run_id, track, k, score in (
                ("abc", "weight-only", 4, 6.0),
                ("abc", "weight-only", 8, 6.2),
                ("abc", "w4a4", 4, 8.0),
                ("xyz", "weight-only", 4, 9.0),
            ):
                method = HUB_SWEEP_METHODS[k]
                write_json(root / "runs" / run_id / track / method / "c4.json", {
                    "model": "test", "run_id": run_id, "track": track, "method": method,
                    "task": "c4", "primary_metric": "ppl", "metrics": {"ppl": score},
                })
            self.assertEqual(summarize(root), 4)
            with (root / "hub_group_sweep.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            actual = {(row["run_id"], row["track"], int(row["hub_group_size"])): float(row["c4_ppl"])
                      for row in rows}
            self.assertEqual(actual, {
                ("abc", "weight-only", 4): 6.0, ("abc", "weight-only", 8): 6.2,
                ("abc", "w4a4", 4): 8.0, ("xyz", "weight-only", 4): 9.0,
            })


if __name__ == "__main__":
    unittest.main()
