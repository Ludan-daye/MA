#!/usr/bin/env python3
"""
RQ6: Single-Layer Activation Scan (Top-K Recovery)

This experiment is the REVERSE of RQ2a: instead of disabling all MLPs to show
MAs disappear, we disable all MLPs EXCEPT one, and measure how much MA that
single layer recovers on its own.

Interpretation:
  - Single early layer (L_origin) alone recovers > 50% of MA
      => CONCENTRATED single-source generation
  - No single layer reaches 50% but some reach 20-50%
      => Partial single-source; likely multi-layer contribution
  - No single layer exceeds 20%
      => DISPERSED multi-source; no layer independently generates MAs

Combined with RQ2b (single-layer disable), this distinguishes:
  * Concentrated single-source  (disable 1 kills MA, enable 1 recovers it)
  * Redundant multi-source      (disable 1 does nothing, enable 1 recovers)
  * Truly dispersed             (neither disable nor enable a single layer suffices)

Output: best_recovery_pct = max per-layer recovery rate used in paper Table 1 (RQ6 column).

PASS criterion (RQ6, tier-aware):
  CONCENTRATED models: best_recovery_pct >= 30%
  FEW-SOURCE / DISPERSED: consistency with predicted low recovery
"""

import os
import sys
import argparse
import torch
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime

# code/interventions/ -> code/  (code/lib/ lives there)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import lib
import monkey_patch as mp


class MLPZeroHook:
    """Zero out the MLP output for all layers except the enabled one."""
    def __call__(self, module, input, output):
        if isinstance(output, tuple):
            return (torch.zeros_like(output[0]),) + output[1:]
        return torch.zeros_like(output)


def run_single_layer_config(args, keep_layer_id, layers, model, tokenizer,
                             device, seq_len):
    """
    Forward pass with only layer `keep_layer_id`'s MLP active; all others zeroed.

    Returns dict with top1_mean, top1_max, top1_list.
    """
    hooks = []
    for lid in range(len(layers)):
        if lid == keep_layer_id:
            continue
        mlp = getattr(layers[lid], 'mlp', None)
        if mlp is None:
            continue
        hooks.append(mlp.register_forward_hook(MLPZeroHook()))

    testseq_list = lib.get_data(tokenizer, nsamples=args.nsamples,
                                seqlen=seq_len, device=device)
    top1_list = []
    with torch.no_grad():
        for seq in testseq_list:
            model(seq.to(device))
            peak = 0.0
            for lid in range(len(layers)):
                feat = getattr(layers[lid], 'feat', None)
                if feat is not None:
                    val = feat.detach().abs().max().item()
                    if val > peak:
                        peak = val
            top1_list.append(peak)

    for h in hooks:
        h.remove()

    return {
        'keep_layer': keep_layer_id,
        'top1_mean':  float(np.mean(top1_list)),
        'top1_max':   float(np.max(top1_list)),
        'top1_list':  [float(x) for x in top1_list],
    }


def run_baseline(args, layers, model, tokenizer, device, seq_len):
    """All MLPs enabled."""
    testseq_list = lib.get_data(tokenizer, nsamples=args.nsamples,
                                seqlen=seq_len, device=device)
    top1_list = []
    with torch.no_grad():
        for seq in testseq_list:
            model(seq.to(device))
            peak = 0.0
            for lid in range(len(layers)):
                feat = getattr(layers[lid], 'feat', None)
                if feat is not None:
                    val = feat.detach().abs().max().item()
                    if val > peak:
                        peak = val
            top1_list.append(peak)
    return {
        'top1_mean': float(np.mean(top1_list)),
        'top1_max':  float(np.max(top1_list)),
    }


def run_all_disabled(args, layers, model, tokenizer, device, seq_len):
    """Reference floor: all MLPs disabled."""
    hooks = []
    for lid in range(len(layers)):
        mlp = getattr(layers[lid], 'mlp', None)
        if mlp is None:
            continue
        hooks.append(mlp.register_forward_hook(MLPZeroHook()))

    testseq_list = lib.get_data(tokenizer, nsamples=args.nsamples,
                                seqlen=seq_len, device=device)
    top1_list = []
    with torch.no_grad():
        for seq in testseq_list:
            model(seq.to(device))
            peak = 0.0
            for lid in range(len(layers)):
                feat = getattr(layers[lid], 'feat', None)
                if feat is not None:
                    val = feat.detach().abs().max().item()
                    if val > peak:
                        peak = val
            top1_list.append(peak)

    for h in hooks:
        h.remove()

    return {
        'top1_mean': float(np.mean(top1_list)),
        'top1_max':  float(np.max(top1_list)),
    }


def main():
    parser = argparse.ArgumentParser(
        description='RQ6: Single-layer activation scan (top-K recovery)'
    )
    parser.add_argument('--model',          type=str, required=True)
    parser.add_argument('--nsamples',       type=int, default=30)
    parser.add_argument('--seqlen',         type=int, default=1024)
    parser.add_argument('--savedir',        type=str, required=True)
    parser.add_argument('--access_token',   type=str, default='')
    parser.add_argument('--revision',       type=str, default='main')
    parser.add_argument('--layers_to_scan', type=str, default='all',
                        help='Comma-separated layer ids or "all"')

    args = parser.parse_args()
    os.makedirs(args.savedir, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"RQ6: SINGLE-LAYER ACTIVATION SCAN - {args.model}")
    print(f"{'='*80}\n")

    model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
    model.eval()

    # Enable feature capture on all layers.
    for lid in range(len(layers)):
        lib.enable_custom_block(args.model, layers[lid], lid)

    n_layers = len(layers)
    print(f"Model has {n_layers} layers")

    scan_layers = (
        list(range(n_layers))
        if args.layers_to_scan == 'all'
        else [int(x.strip()) for x in args.layers_to_scan.split(',')]
    )

    # Step 1: Baseline.
    print("\n[1/3] Running baseline (all MLPs enabled)...")
    baseline = run_baseline(args, layers, model, tokenizer, device, seq_len)
    print(f"  Baseline Top1 MA: mean={baseline['top1_mean']:.1f}, "
          f"max={baseline['top1_max']:.1f}")

    # Step 2: Floor (all disabled).
    print("\n[2/3] Running all-MLPs-disabled (floor)...")
    floor = run_all_disabled(args, layers, model, tokenizer, device, seq_len)
    print(f"  Floor Top1 MA: mean={floor['top1_mean']:.1f}, "
          f"max={floor['top1_max']:.1f}")

    # Step 3: Single-layer scan.
    print(f"\n[3/3] Scanning {len(scan_layers)} layers (single-layer activation)...")
    per_layer = {}
    for lid in tqdm(scan_layers, desc='Layer scan'):
        result = run_single_layer_config(
            args, lid, layers, model, tokenizer, device, seq_len
        )
        per_layer[lid] = result

    # Compute recovery rate = (MA - floor) / (baseline - floor).
    denom = baseline['top1_mean'] - floor['top1_mean']
    recovery_rate = {}
    print(f"\n{'='*80}")
    print("PER-LAYER RECOVERY RESULTS")
    print(f"{'='*80}")
    print(f"{'Layer':>6} | {'Top1 (mean)':>12} | {'Recovery%':>10}")
    print('-' * 36)

    for lid in scan_layers:
        t        = per_layer[lid]['top1_mean']
        recovery = ((t - floor['top1_mean']) / denom * 100) if denom > 1e-6 else 0.0
        recovery_rate[lid] = float(recovery)
        print(f"{lid:>6} | {t:>12.1f} | {recovery:>9.1f}%")

    best_lid      = max(scan_layers, key=lambda l: per_layer[l]['top1_mean'])
    best_recovery = recovery_rate[best_lid]

    print(f"\n>>> Best single layer: L{best_lid} recovers {best_recovery:.1f}% of MA")
    if best_recovery > 50:
        print(">>> VERDICT: CONCENTRATED single-source generation")
    elif best_recovery > 20:
        print(">>> VERDICT: PARTIAL single-source; multi-layer contribution likely")
    else:
        print(">>> VERDICT: DISPERSED multi-source (no single layer suffices)")

    summary = {
        'model':             args.model,
        'n_layers':          n_layers,
        'timestamp':         datetime.now().isoformat(),
        'baseline':          baseline,
        'floor_all_disabled': floor,
        'per_layer':         per_layer,
        'recovery_rate':     recovery_rate,
        'best_single_layer': int(best_lid),
        'best_recovery_pct': float(best_recovery),
    }

    out_path = os.path.join(args.savedir, f'{args.model}_rq6_results.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to: {out_path}")


if __name__ == '__main__':
    main()
