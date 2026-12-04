import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_experiments.evaluation import causal_windows, evaluate_ppl
from llm_experiments.model_quant import (
    WEIGHT_QUANTIZERS, apply_llm_quantization, quantize_weight_in_place,
)
from llm_experiments.reporting import summarize, write_json
from mxfp4_benchmark.quantizers.ocp import MXFP4Quantizer
from mxfp4_benchmark.stats import StatsCollector


class BenchmarkTests(unittest.TestCase):
    def test_chunked_weights_equal_full_matrix_for_all_formats(self):
        rng = torch.Generator().manual_seed(42)
        original = torch.randn(7, 67, generator=rng).half()
        original[0] *= 100
        original[-1] /= 100
        for method, factory in WEIGHT_QUANTIZERS.items():
            if factory is None:
                continue
            with self.subTest(method=method):
                quantizer = factory(StatsCollector())
                expected = quantizer.quantize(original, kind="weight").tensor
                chunked = original.clone()
                quantize_weight_in_place(
                    chunked, quantizer, chunk_elements=150, name="projection"
                )
                torch.testing.assert_close(chunked, expected, rtol=0, atol=0)

    def test_weight_only_and_shared_mxfp4_activation(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(16, 32)
                self.proj = nn.Linear(32, 32, bias=False)
                self.lm_head = nn.Linear(32, 16, bias=False)
                self.lm_head.weight = self.embed.weight

            def get_input_embeddings(self):
                return self.embed

            def get_output_embeddings(self):
                return self.lm_head

        torch.manual_seed(42)
        x = torch.randn(2, 4, 32).half()
        model = Model().half()
        original_projection = model.proj.weight.detach().clone()
        original_head = model.lm_head.weight.detach().clone()
        info = apply_llm_quantization(
            model, method="m2xfp", track="weight-only", chunk_elements=64
        )
        self.assertEqual(info["eligible_linear_layers"], ["proj"])
        self.assertEqual(info["quantized_activation_layers"], 0)
        self.assertFalse(torch.equal(model.proj.weight, original_projection))
        torch.testing.assert_close(model.proj(x), F.linear(x, model.proj.weight))
        torch.testing.assert_close(model.lm_head.weight, original_head)

        model = Model().half()
        original_projection = model.proj.weight.detach().clone()
        info = apply_llm_quantization(model, method="fp16", track="w4a4", chunk_elements=64)
        self.assertEqual(info["quantized_weight_matrices"], 0)
        self.assertEqual(info["quantized_activation_layers"], 1)
        x_q = MXFP4Quantizer(StatsCollector()).quantize(x, kind="activation").tensor
        torch.testing.assert_close(model.proj(input=x), F.linear(x_q, original_projection))

    def test_ppl_scores_all_targets_once_and_uses_previous_logit(self):
        class Model(nn.Module):
            def forward(self, input_ids, use_cache):
                return SimpleNamespace(
                    logits=F.one_hot((input_ids + 1) % 7, num_classes=7).float() * 3
                )

        tokens = torch.arange(21) % 7
        for stride in (1, 3, 6):
            with self.subTest(stride=stride):
                windows = list(causal_windows(tokens.numel(), 7, stride))
                scored = [i for _, end, first in windows for i in range(first, end)]
                self.assertEqual(scored, list(range(1, tokens.numel())))
                result = evaluate_ppl(
                    Model(), tokens, device=torch.device("cpu"), context_length=7, stride=stride
                )
                self.assertEqual(result["scored_tokens"], tokens.numel() - 1)
                self.assertAlmostEqual(
                    result["ppl"], float(1 + 6 * torch.exp(torch.tensor(-3.0))), places=5
                )

    def test_report_compares_only_within_the_same_track_and_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for run_id, track, method, score in (
                ("abc", "weight-only", "fp16", 5.0),
                ("abc", "weight-only", "nvfp4", 5.5),
                ("abc", "w4a4", "fp16", 8.0),
                ("abc", "w4a4", "nvfp4", 10.0),
                ("abc", "w4a4", "signhub", 9.0),
                ("xyz", "w4a4", "nvfp4", 14.0),
            ):
                write_json(root / "runs" / run_id / track / method / "c4.json", {
                    "model": run_id, "run_id": run_id, "track": track, "method": method,
                    "task": "c4", "primary_metric": "ppl", "metrics": {"ppl": score},
                })
            self.assertEqual(summarize(root), 6)
            with (root / "weight-only.csv").open() as handle:
                w_only = list(csv.DictReader(handle))
            with (root / "w4a4.csv").open() as handle:
                w4a4 = list(csv.DictReader(handle))
            self.assertAlmostEqual(float(w_only[1]["change_vs_reference"]), 10)
            self.assertAlmostEqual(float(w4a4[1]["change_vs_reference"]), 25)
            self.assertAlmostEqual(float(w4a4[2]["change_vs_nvfp4"]), -10)
            self.assertEqual(w4a4[3]["change_vs_reference"], "")


if __name__ == "__main__":
    unittest.main()
