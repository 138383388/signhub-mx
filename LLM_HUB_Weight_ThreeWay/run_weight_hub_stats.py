"""Download Qwen2.5-7B / Mistral-7B-v0.3 / GPT-J-6B and compare MXFP4 vs HUB.

Usage:
    python run_weight_hub_stats.py --models all
    python run_weight_hub_stats.py --models qwen --device cuda --max-tensors 12

Safetensors are read lazily by file and tensor; do NOT call from_pretrained().
Model weights are cached in Hugging Face's DEFAULT directory unless --cache-dir.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open
from tqdm import tqdm

from hub_quant import Counts, quantize_and_compare
from plot_results import render

MODELS = {
    'qwen': ('Qwen2.5-7B', 'Qwen/Qwen2.5-7B'),
    'mistral': ('Mistral-7B-v0.3', 'mistralai/Mistral-7B-v0.3'),
    'gptj': ('GPT-J-6B', 'EleutherAI/gpt-j-6b'),
}
COUNTS_KEYS = tuple(Counts.__dataclass_fields__)
TENSOR_COLUMNS = ['model', 'repository', 'revision', 'tensor', 'group', 'layer', 'shape', 'dtype',
                  'better', 'equal', 'worse', 'finite_elements', 'nonfinite_elements',
                  'standard_abs_error_sum', 'hub_abs_error_sum',
                  'standard_sq_error_sum', 'hub_sq_error_sum']
SUMMARY_COLUMNS = ['model', 'group', 'layer', 'better', 'equal', 'worse',
                   'finite_elements', 'nonfinite_elements', 'better_pct', 'equal_pct',
                   'worse_pct', 'standard_mae', 'hub_mae', 'standard_mse', 'hub_mse',
                   'mae_change_pct', 'mse_change_pct']


def group_of(name: str) -> str:
    n = name.lower()
    if re.search(r'(embed_tokens|embed_in|word_embeddings|\.wte\.|tok_embeddings)', n):
        return 'Token Embedding'
    if 'lm_head' in n or 'embed_out' in n:
        return 'Output Head'
    if re.search(r'(layernorm|layer_norm|\.norm\.|\.norm$|\.ln_[0-9f]+\.|\.ln_f\.|rms_norm)', n):
        return 'Normalization'
    for regex, category in [
        (r'(q_proj|query_proj|\.query\.)', 'Attention Q'),
        (r'(k_proj|key_proj|\.key\.)', 'Attention K'),
        (r'(v_proj|value_proj|\.value\.)', 'Attention V'),
        (r'(o_proj|out_proj|attention\.dense|attn\.c_proj)', 'Attention O'),
        (r'(gate_proj|\.w1\.)', 'FFN Gate'),
        (r'(up_proj|fc_in|\.w3\.|mlp\.c_fc)', 'FFN Up'),
        (r'(down_proj|fc_out|\.w2\.|mlp\.c_proj)', 'FFN Down'),
    ]:
        if re.search(regex, n):
            return category
    if 'mlp' in n or 'ffn' in n:
        return 'FFN Other'
    return 'Other'


def layer_of(name: str) -> str:
    for pattern in (r'(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)\.',):
        m = re.search(pattern, name)
        if m:
            return f'Layer {int(m.group(1)):02d}'
    return 'Non-layer'


def select_files(repo, revision, cache_dir, offline):
    """Prefer HF Transformers safetensors shards, avoiding redundant consolidated formats."""
    api = HfApi()
    if offline:
        # In offline mode reuse exact already-cached snapshot, without listing remote files.
        root = Path(snapshot_download(repo_id=repo, revision=revision,
                                      cache_dir=cache_dir, local_files_only=True))
        names = [str(p.relative_to(root)).replace('\\', '/') for p in root.rglob('*.safetensors')]
        resolved_revision = root.name
    else:
        info = api.model_info(repo, revision=revision)
        resolved_revision = info.sha
        names = [s.rfilename for s in info.siblings if s.rfilename.endswith('.safetensors')]

    sharded = sorted(n for n in names if re.fullmatch(r'model-\d+-of-\d+\.safetensors', Path(n).name))
    if sharded:
        selected = sharded
    else:
        exact = [n for n in names if Path(n).name == 'model.safetensors']
        if exact:
            selected = exact
        elif len(names) == 1:
            selected = names
        else:
            # E.g. a model may use nonstandard safetensors shard names.
            # Explicit failure prevents accidentally double-counting duplicates.
            raise RuntimeError(f'{repo}: cannot choose a unique safetensors layout: {names}')
    if not selected:
        raise RuntimeError(f'{repo} has no safetensors weights. This program intentionally avoids .bin files.')

    if offline:
        root = Path(snapshot_download(repo_id=repo, revision=revision,
                                      cache_dir=cache_dir, local_files_only=True))
    else:
        print(f'  Downloading {len(selected)} safetensors files to the standard HF cache ...', flush=True)
        root = Path(snapshot_download(repo_id=repo, revision=resolved_revision,
                                      allow_patterns=selected + ['config.json', '*.index.json'],
                                      cache_dir=cache_dir, max_workers=3))
    missing = [n for n in selected if not (root / n).is_file()]
    if missing:
        raise FileNotFoundError(f'Files not downloaded in {root}: {missing}')
    return resolved_revision, [(root / n) for n in selected], str(root)


def iter_tensor_chunks(sl, shape, chunk_elements):
    """Yield per-K-row chunks. Slice safetensors only along the 1st axis.

    A single huge first-axis slice may exceed chunk_elements if its remaining
    dimensions are larger than the requested chunk size; this is unusual in LLMs.
    """
    if len(shape) == 0:
        yield sl[:]
    elif len(shape) == 1:
        step = max(32, (chunk_elements // 32) * 32)
        for start in range(0, shape[0], step):
            yield sl[start:start + step]
    else:
        elements_per_first_slice = math.prod(shape[1:])
        step = max(1, chunk_elements // max(1, elements_per_first_slice))
        for start in range(0, shape[0], step):
            yield sl[start:start + step]


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def load_tensor_progress(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def aggregate(rows):
    accum = defaultdict(Counts)
    for row in rows:
        c = Counts(**{k: (int(row[k]) if k in ('better', 'equal', 'worse',
                       'finite_elements', 'nonfinite_elements') else float(row[k]))
                      for k in COUNTS_KEYS})
        key = (row['model'], row['group'], row['layer'])
        for k in [(key[0], '', ''), (key[0], key[1], ''), (key[0], '', key[2])]:
            accum[k].add(c)
    summaries = {}
    for key, c in accum.items():
        record = {'model': key[0], 'group': key[1], 'layer': key[2], **c.as_dict()}
        record['mae_change_pct'] = (100 * (record['hub_mae']/record['standard_mae'] - 1)
                                    if record['standard_mae'] else float('nan'))
        record['mse_change_pct'] = (100 * (record['hub_mse']/record['standard_mse'] - 1)
                                    if record['standard_mse'] else float('nan'))
        summaries[key] = record
    return summaries


def export_summaries(output):
    rows = []
    for subdir in output.iterdir() if output.exists() else []:
        if subdir.is_dir() and subdir.name in MODELS:
            rows += load_tensor_progress(subdir / 'per_tensor.csv')
    agg = aggregate(rows)
    overall = [r for k, r in agg.items() if not k[1] and not k[2]]
    groups = [r for k, r in agg.items() if k[1] and not k[2]]
    layers = [r for k, r in agg.items() if not k[1] and k[2]]
    order = {v[0]: i for i, v in enumerate(MODELS.values())}
    overall.sort(key=lambda r: order.get(r['model'], 999))
    groups.sort(key=lambda r: (order.get(r['model'], 999), r['group']))
    layers.sort(key=lambda r: (order.get(r['model'], 999), r['layer']))
    write_csv(output / 'overall_summary.csv', overall, SUMMARY_COLUMNS)
    write_csv(output / 'group_summary.csv', groups, SUMMARY_COLUMNS)
    write_csv(output / 'layer_summary.csv', layers, SUMMARY_COLUMNS)
    render(output)
    return overall


def analyze_model(key, args):
    model_label, repo = MODELS[key]
    print(f'\n===== {model_label} ({repo}) =====', flush=True)
    revision, paths, cache_path = select_files(repo, args.revision, args.cache_dir, args.offline)
    model_out = args.output_dir / key
    model_out.mkdir(parents=True, exist_ok=True)

    settings = {
        'repo': repo, 'revision': revision, 'block_size': args.block_size,
        'equal_rel_tol': args.equal_rel_tol, 'equal_abs_tol': args.equal_abs_tol,
        'include': args.include,
        'protocol': 'MXFP4-E2M1-RTNE_vs_HUB-E2M1-trunc_scale_floor-v1',
    }
    manifest_path = model_out / 'run_config.json'
    progress_path = model_out / 'per_tensor.csv'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['settings'] != settings:
            raise RuntimeError(f'Existing results use different settings: {manifest_path}. '
                               f'Use another --output-dir or remove the model results folder.')
    else:
        if progress_path.exists():
            raise RuntimeError(f'Found result CSV without run_config.json: {progress_path}')
        manifest_path.write_text(json.dumps({'settings': settings, 'cache_path': cache_path},
                                            indent=2), encoding='utf-8')

    existing = load_tensor_progress(progress_path)
    done = {r['tensor'] for r in existing}
    if len(done) != len(existing):
        raise RuntimeError(f'Duplicate tensor names in {progress_path}')
    num_new = 0
    n_expected = 0
    device = torch.device(args.device)

    with progress_path.open('a', newline='', encoding='utf-8-sig' if not progress_path.exists() else 'utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=TENSOR_COLUMNS)
        if f.tell() == 0:
            writer.writeheader()
        for path in paths:
            print(f'  Shard: {path.name}', flush=True)
            with safe_open(str(path), framework='pt', device='cpu') as sf:
                for name in sorted(sf.keys()):
                    sl = sf.get_slice(name)
                    shape = tuple(sl.get_shape())
                    # Checkpoint containers can include integer/bool metadata.
                    # Only real-valued floating weights are meaningful here.
                    source_dtype = sl.get_dtype()
                    if not (source_dtype.startswith('F') or source_dtype.startswith('BF')):
                        continue
                    if args.include == 'matrix' and len(shape) < 2:
                        continue
                    if not shape or math.prod(shape) == 0:
                        continue
                    n_expected += 1
                    if name in done:
                        continue
                    if args.max_tensors and num_new >= args.max_tensors:
                        continue
                    counts = Counts()
                    dtype_name = ''
                    steps = 0
                    for raw in iter_tensor_chunks(sl, shape, args.chunk_elements):
                        dtype_name = str(raw.dtype)
                        raw = raw.to(device=device, dtype=torch.float32)
                        c = quantize_and_compare(raw, block_size=args.block_size,
                                                equal_rel_tol=args.equal_rel_tol,
                                                equal_abs_tol=args.equal_abs_tol)
                        counts.add(c)
                        steps += 1
                        del raw
                    record = {
                        'model': model_label, 'repository': repo, 'revision': revision,
                        'tensor': name, 'group': group_of(name), 'layer': layer_of(name),
                        'shape': 'x'.join(map(str, shape)), 'dtype': dtype_name,
                        **asdict(counts),
                    }
                    writer.writerow(record)
                    f.flush()  # Crash-safe progress per finished tensor
                    done.add(name)
                    num_new += 1
                    print(f'  [{len(done)}/{n_expected}+] {name}  '
                          f'Better={100 * counts.better/max(1,counts.finite_elements):.2f}%  '
                          f'Equal={100 * counts.equal/max(1,counts.finite_elements):.2f}%  '
                          f'Worse={100 * counts.worse/max(1,counts.finite_elements):.2f}%',
                          flush=True)

    completed = len(done) == n_expected
    (model_out / 'run_status.json').write_text(json.dumps({
        'model': model_label, 'expected_tensors': n_expected,
        'completed_tensors': len(done), 'complete': completed,
        'cache_path': cache_path,
    }, indent=2), encoding='utf-8')
    print(f'  {model_label}: {len(done)}/{n_expected} tensors; '
          f'{"COMPLETE" if completed else "PARTIAL"}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', nargs='+', choices=['all', *MODELS], default=['all'],
                   help='Default: all three models')
    p.add_argument('--device', default='cpu', help='cpu (default) or cuda (if installed)')
    p.add_argument('--revision', default='main', help='HF model revision (default main)')
    p.add_argument('--cache-dir', default=None, help='Default: standard Hugging Face cache')
    p.add_argument('--output-dir', type=Path, default=Path('results'))
    p.add_argument('--chunk-elements', type=int, default=524288,
                   help='Elements per processing chunk (default: 524288)')
    p.add_argument('--block-size', type=int, default=32)
    p.add_argument('--equal-rel-tol', type=float, default=1e-6)
    p.add_argument('--equal-abs-tol', type=float, default=0.0)
    p.add_argument('--include', choices=['all', 'matrix'], default='all',
                   help='all = all floating tensors including embedding/norm; matrix = ndim >= 2')
    p.add_argument('--max-tensors', type=int, default=0,
                   help='Analyze only N NEW tensors per model for a smoke test; 0=all')
    p.add_argument('--offline', action='store_true', help='Only use already-cached model snapshots')
    args = p.parse_args()
    if args.chunk_elements < 32:
        p.error('--chunk-elements must be >= 32')
    if args.block_size != 32:
        p.error('This comparison is defined for OCP-style 32-element MX blocks; use --block-size 32')
    if args.max_tensors < 0:
        p.error('--max-tensors must be >=0')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA is unavailable; use --device cpu')
    models = list(MODELS) if 'all' in args.models else list(dict.fromkeys(args.models))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for m in models:
        try:
            analyze_model(m, args)
            overall = export_summaries(args.output_dir)
            for row in overall:
                print(f'  AGGREGATE {row["model"]}: '
                      f'{row["better_pct"]:.2f}% better, '
                      f'{row["equal_pct"]:.2f}% equal, '
                      f'{row["worse_pct"]:.2f}% worse; '
                      f'Hub MAE change={row["mae_change_pct"]:+.3f}%', flush=True)
        except Exception as exc:
            print(f'ERROR for {m}: {exc}', file=sys.stderr)
            raise
    print(f'\nDone. CSV and PNG/PDF figures in {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
