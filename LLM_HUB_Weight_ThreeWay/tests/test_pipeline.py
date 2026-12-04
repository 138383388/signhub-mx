"""A tiny local safetensors checkpoint tests loading, chunking, resume & CSVs."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import run_weight_hub_stats as run


class PipelineTests(unittest.TestCase):
    def test_local_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            shard = path / 'model-00001-of-00001.safetensors'
            save_file({
                'model.layers.0.self_attn.q_proj.weight': torch.randn(71, 37),
                'model.layers.0.mlp.gate_proj.weight': torch.randn(128, 64),
                'model.layers.0.input_layernorm.weight': torch.randn(47),
                'non_floating_metadata': torch.tensor([1, 2, 3], dtype=torch.int64),
            }, str(shard))
            opts = SimpleNamespace(revision='main', cache_dir=None, offline=False,
                output_dir=path / 'results', block_size=32, equal_rel_tol=1e-6,
                equal_abs_tol=0.0, include='all', device='cpu', chunk_elements=128,
                max_tensors=1)
            with patch.object(run, 'select_files', return_value=('abc123', [shard], str(path))):
                run.analyze_model('qwen', opts)
                stat = run.export_summaries(opts.output_dir)
                self.assertEqual(len(stat), 1)
                self.assertEqual((opts.output_dir / 'qwen' / 'run_status.json').exists(), True)
                self.assertEqual(__import__('json').loads((opts.output_dir / 'qwen' / 'run_status.json').read_text())['complete'], False)
                opts.max_tensors = 0
                run.analyze_model('qwen', opts)
                stat = run.export_summaries(opts.output_dir)
                self.assertEqual(len(stat), 1)
                self.assertTrue(__import__('json').loads((opts.output_dir / 'qwen' / 'run_status.json').read_text())['complete'])
                n = sum((71 * 37, 128 * 64, 47))
                self.assertEqual(int(stat[0]['finite_elements']), n)
                self.assertEqual(int(stat[0]['better'])+int(stat[0]['equal'])+int(stat[0]['worse']), n)
                self.assertTrue((opts.output_dir / 'figures' / 'hub_weight_overall.pdf').exists())


if __name__ == '__main__':
    unittest.main()
