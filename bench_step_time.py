#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Micro-benchmark: per-step wall-clock time of one CSA training / inference run.

Only timing is measured -- training quality is irrelevant (the model is freshly
initialised unless --checkpoint is given).  For each invocation it:

  1. Builds the exact same config / dataset / tokenizer / model as ``main.py``
     (same flags, same config merging, same seed).
  2. Runs ``--bench_warmup`` warm-up steps to stabilise CUDA kernels / allocator.
  3. Times ``--bench_train_steps`` training steps:
        zero_grad -> forward (loss) -> backward -> clip_grad -> optimizer.step
     with ``torch.cuda.synchronize()`` around each step.
  4. Times ``--bench_eval_steps`` inference steps:
        model.eval() + torch.no_grad() + model.generate(batch, topk-max)
     using the eval dataloader (test split by default).
  5. Prints one ``BENCH_RESULT | ...`` line (mean / median / std ms per step)
     and optionally dumps a JSON file (--bench_json).

All flags not consumed by this script (e.g. ``--use_mlora=false``,
``--use_user_sid_tokens=false``, ``--use_crowd_cluster=false``,
``--user_group_token_num=3``) are forwarded to the model config exactly like
``main.py`` does, so a variant is defined purely by its command line.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Dict, Iterable, List

import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from genrec.pipeline import Pipeline  # noqa: E402
from genrec.utils import parse_command_line_args  # noqa: E402


def _str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() not in ('false', '0', 'no', 'off', 'none')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Benchmark per-step training / inference time (timing only).')
    parser.add_argument('--model', type=str, default='CSA')
    parser.add_argument('--dataset', type=str, default='AmazonReviews2014')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--cache_dir', type=str, default=None)
    parser.add_argument('--text_embedding_dim', type=int, default=None)
    parser.add_argument('--use_mlora', type=_str2bool, default=None)
    parser.add_argument('--use_user_kv', type=_str2bool, default=None)
    parser.add_argument('--use_crowd_cluster', type=_str2bool, default=None)
    parser.add_argument('--use_user_vec_global', type=_str2bool, default=None)
    parser.add_argument('--use_group_vec_global', type=_str2bool, default=None)

    parser.add_argument('--bench_train_steps', type=int, default=100)
    parser.add_argument('--bench_eval_steps', type=int, default=100)
    parser.add_argument('--bench_warmup', type=int, default=10,
                        help='Warm-up steps for BOTH train and inference.')
    parser.add_argument('--bench_split', type=str, default='test',
                        choices=['val', 'test'])
    parser.add_argument('--bench_skip_train', type=_str2bool, default=False)
    parser.add_argument('--bench_skip_infer', type=_str2bool, default=False)
    parser.add_argument('--bench_n_return', type=int, default=None,
                        help='n_return_sequences for generate (default: max(topk)).')
    parser.add_argument('--bench_tag', type=str, default='run')
    parser.add_argument('--bench_json', type=str, default=None)
    return parser.parse_known_args()


def _sync(device: torch.device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _move(batch: Dict, device: torch.device) -> Dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def _endless(loader: DataLoader) -> Iterable:
    """Re-iterate the dataloader without caching batches in memory."""
    while True:
        for batch in loader:
            yield batch


def _summarize(times: List[float], batch_size: int) -> Dict[str, float]:
    """Times are in seconds."""
    ms = [t * 1000.0 for t in times]
    n = len(ms)
    return {
        'n_steps': n,
        'batch_size': batch_size,
        'mean_ms': sum(ms) / n,
        'median_ms': statistics.median(ms),
        'std_ms': statistics.stdev(ms) if n > 1 else 0.0,
        'min_ms': min(ms),
        'max_ms': max(ms),
        'p90_ms': sorted(ms)[int(0.9 * (n - 1))],
        'mean_ms_per_sample': (sum(ms) / n) / max(1, batch_size),
    }


def bench_train(model, loader, config, device, n_steps, warmup):
    optimizer = AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay'],
    )
    max_grad_norm = config.get('max_grad_norm')
    model.train()
    it = _endless(loader)

    def one_step():
        batch = _move(next(it), device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch)
        loss = outputs.loss
        loss.backward()
        if max_grad_norm is not None:
            clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

    print(f'[BENCH] train warm-up: {warmup} steps')
    for _ in range(warmup):
        one_step()
    _sync(device)

    times = []
    for i in range(n_steps):
        _sync(device)
        t0 = time.perf_counter()
        one_step()
        _sync(device)
        times.append(time.perf_counter() - t0)
        if (i + 1) % 20 == 0 or i == n_steps - 1:
            print(f'[BENCH] train step {i + 1}/{n_steps}: '
                  f'{times[-1] * 1000:.2f} ms')
    return times


def bench_infer(model, loader, device, n_steps, warmup, n_return):
    model.eval()
    it = _endless(loader)

    def one_step():
        with torch.no_grad():
            batch = _move(next(it), device)
            _ = model.generate(batch, n_return_sequences=n_return)

    print(f'[BENCH] infer warm-up: {warmup} steps')
    for _ in range(warmup):
        one_step()
    _sync(device)

    times = []
    for i in range(n_steps):
        _sync(device)
        t0 = time.perf_counter()
        one_step()
        _sync(device)
        times.append(time.perf_counter() - t0)
        if (i + 1) % 20 == 0 or i == n_steps - 1:
            print(f'[BENCH] infer step {i + 1}/{n_steps}: '
                  f'{times[-1] * 1000:.2f} ms')
    return times


def main():
    args, unparsed_args = parse_args()
    command_line_configs = parse_command_line_args(unparsed_args)

    if args.cache_dir:
        command_line_configs['cache_dir'] = args.cache_dir
    if args.text_embedding_dim:
        command_line_configs['text_embedding_dim'] = args.text_embedding_dim
    if args.use_mlora is not None:
        command_line_configs['use_mlora'] = args.use_mlora
    if args.use_user_kv is not None:
        command_line_configs['use_user_kv'] = args.use_user_kv
    if args.use_crowd_cluster is not None:
        command_line_configs['use_crowd_cluster'] = args.use_crowd_cluster
    if args.use_user_vec_global is not None:
        command_line_configs['use_user_vec_global'] = args.use_user_vec_global
    if args.use_group_vec_global is not None:
        command_line_configs['use_group_vec_global'] = args.use_group_vec_global

    # Build the exact same pipeline as main.py (everything but run()).
    pipeline = Pipeline(
        model_name=args.model,
        dataset_name=args.dataset,
        checkpoint_path=args.checkpoint,
        config_dict=command_line_configs,
    )
    config = pipeline.config
    device = config['device']
    tokenizer = pipeline.tokenizer
    model = pipeline.model.to(device)

    flags = {}
    for key in ('use_mlora', 'use_user_kv', 'use_user_sid_tokens',
                'use_crowd_cluster', 'use_user_vec_global',
                'use_group_vec_global', 'user_group_token_num',
                'n_layer', 'train_batch_size', 'eval_batch_size'):
        if key in config:
            flags[key] = config[key]

    print(f'[BENCH] tag={args.bench_tag}  device={device}  '
          f'model={args.model}  category={config.get("category")}')
    print(f'[BENCH] flags: {json.dumps(flags, default=str, sort_keys=True)}')

    train_loader = DataLoader(
        pipeline.tokenized_datasets['train'],
        batch_size=config['train_batch_size'],
        shuffle=True,
        collate_fn=tokenizer.collate_fn['train'],
    )
    split = args.bench_split
    eval_loader = DataLoader(
        pipeline.tokenized_datasets[split],
        batch_size=config['eval_batch_size'],
        shuffle=False,
        collate_fn=tokenizer.collate_fn[split],
    )

    result = {
        'tag': args.bench_tag,
        'category': config.get('category'),
        'model': args.model,
        'flags': flags,
        'device': str(device),
        'gpu_name': (torch.cuda.get_device_name(device)
                     if device.type == 'cuda' else None),
    }

    if not args.bench_skip_train:
        times = bench_train(
            model, train_loader, config, device,
            args.bench_train_steps, args.bench_warmup)
        result['train'] = _summarize(times, config['train_batch_size'])

    if not args.bench_skip_infer:
        n_return = args.bench_n_return
        if n_return is None:
            n_return = max(config.get('topk', [10]))
        times = bench_infer(
            model, eval_loader, device,
            args.bench_eval_steps, args.bench_warmup, n_return)
        result['infer'] = _summarize(times, config['eval_batch_size'])
        result['infer']['split'] = split
        result['infer']['n_return_sequences'] = n_return

    parts = []
    if 'train' in result:
        tr = result['train']
        parts += [
            f"train_ms_per_step={tr['mean_ms']:.3f}",
            f"train_median_ms={tr['median_ms']:.3f}",
            f"train_std_ms={tr['std_ms']:.3f}",
        ]
    if 'infer' in result:
        inf = result['infer']
        parts += [
            f"infer_ms_per_step={inf['mean_ms']:.3f}",
            f"infer_median_ms={inf['median_ms']:.3f}",
            f"infer_std_ms={inf['std_ms']:.3f}",
        ]
    parts += [
        f"train_batch={config['train_batch_size']}",
        f"eval_batch={config['eval_batch_size']}",
    ]
    print('BENCH_RESULT | ' + ' | '.join(parts))

    if args.bench_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.bench_json)),
                    exist_ok=True)
        with open(args.bench_json, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
        print(f'[BENCH] json -> {args.bench_json}')


if __name__ == '__main__':
    main()
