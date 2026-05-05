#!/usr/bin/env python3
"""
RQ2c / RQ6.4: Progressive Greedy MLP Ablation

Greedy algorithm:
    S = {}                     # set of disabled MLP layers
    while top1 > threshold:
        for each layer L not in S:
            measure top1 with S union {L} disabled
        add to S the L that yields the largest top1 drop
    return S, trajectory of top1 vs |S|

This distinguishes three generation modes:
  CONCENTRATED   |S| = 1 already drops MA to floor
  FEW-SOURCE     |S| = 2-3 needed; each removal causes a large drop
  DISPERSED      |S| many; each removal causes only a small drop

Output fields used downstream:
  l_origin_from_step1  -- first layer added (the single strongest contributor)
  final_disabled_set   -- full set needed to suppress MA
  category             -- CONCENTRATED / FEW-SOURCE / DISPERSED
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from tqdm import tqdm
from datetime import datetime

# code/interventions/ -> code/  (code/lib/ lives there)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import lib
import monkey_patch as mp


class MLPZeroHook:
    """Zero-out hook for a single MLP block."""
    def __call__(self, module, input, output):
        if isinstance(output, tuple):
            return (torch.zeros_like(output[0]),) + output[1:]
        return torch.zeros_like(output)


def measure_top1(args, layers, model, tokenizer, device, seq_len, disabled_set):
    """Forward pass with given MLP layers zeroed; return mean peak top-1 activation."""
    hooks = []
    for lid in disabled_set:
        mlp = getattr(layers[lid], 'mlp', None)
        if mlp is not None:
            h = mlp.register_forward_hook(MLPZeroHook())
            hooks.append(h)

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

    return float(np.mean(top1_list))


def main():
    parser = argparse.ArgumentParser(
        description='RQ2c/RQ6.4: Progressive greedy MLP ablation'
    )
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--nsamples', type=int, default=10,
                        help='Small sample count keeps greedy fast')
    parser.add_argument('--seqlen', type=int, default=1024)
    parser.add_argument('--savedir', type=str, required=True)
    parser.add_argument('--access_token', type=str, default='')
    parser.add_argument('--revision', type=str, default='main')
    parser.add_argument('--threshold_pct', type=float, default=10.0,
                        help='Stop when top1 drops below this fraction of '
                             'the MA range above floor (e.g., 10 means 10%%)')
    parser.add_argument('--max_steps', type=int, default=20,
                        help='Hard cap on greedy iterations')
    args = parser.parse_args()

    os.makedirs(args.savedir, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"RQ2c: PROGRESSIVE GREEDY ABLATION - {args.model}")
    print(f"{'='*80}")

    model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
    model.eval()
    for lid in range(len(layers)):
        lib.enable_custom_block(args.model, layers[lid], lid)
    n_layers = len(layers)
    print(f"\nModel has {n_layers} layers")

    # Step 1: Baseline.
    print("\n[1] Baseline (no MLP disabled)...")
    baseline_top1 = measure_top1(args, layers, model, tokenizer, device, seq_len, [])
    print(f"  baseline top1 = {baseline_top1:.1f}")

    # Step 2: Floor (all MLPs disabled).
    print("\n[2] Floor (all MLPs disabled)...")
    floor_top1 = measure_top1(
        args, layers, model, tokenizer, device, seq_len, list(range(n_layers))
    )
    print(f"  floor top1    = {floor_top1:.1f}")
    print(f"  total room    = {baseline_top1 - floor_top1:.1f}")

    threshold = floor_top1 + (baseline_top1 - floor_top1) * (args.threshold_pct / 100)
    print(f"  stop threshold = {threshold:.1f} ({args.threshold_pct}% above floor)")

    # Step 3: Greedy selection.
    print(f"\n[3] Greedy progressive ablation (max {args.max_steps} steps)...")
    disabled = []
    trajectory = [{
        'step': 0,
        'disabled': [],
        'top1': baseline_top1,
        'remaining_pct': 100.0,
    }]
    current_top1 = baseline_top1
    candidates = set(range(n_layers))

    for step in range(1, args.max_steps + 1):
        if not candidates:
            print(f"\n  All {n_layers} layers disabled — stopping.")
            break
        if current_top1 <= threshold:
            print(f"\n  top1 ({current_top1:.1f}) reached threshold ({threshold:.1f}) — done.")
            break

        print(f"\n  Step {step}: testing {len(candidates)} candidates "
              f"(currently disabled: {disabled})")

        best_lid = None
        best_top1 = float('inf')
        per_candidate = {}

        for lid in tqdm(sorted(candidates), desc=f'Step {step}'):
            t = measure_top1(
                args, layers, model, tokenizer, device, seq_len, disabled + [lid]
            )
            per_candidate[lid] = t
            if t < best_top1:
                best_top1 = t
                best_lid = lid

        disabled.append(best_lid)
        candidates.remove(best_lid)
        current_top1 = best_top1
        remaining_pct = (
            (current_top1 - floor_top1) / (baseline_top1 - floor_top1) * 100
            if baseline_top1 > floor_top1 else 0
        )
        delta_pct = (1 - current_top1 / baseline_top1) * 100

        print(f"\n  >>> Step {step}: added L{best_lid}, "
              f"top1={current_top1:.1f}, remaining={remaining_pct:.1f}%, "
              f"total drop={delta_pct:.1f}%")

        trajectory.append({
            'step': step,
            'disabled': list(disabled),
            'added_layer': int(best_lid),
            'top1': current_top1,
            'remaining_pct': remaining_pct,
            'total_drop_pct': delta_pct,
            'per_candidate': {int(k): float(v) for k, v in per_candidate.items()},
        })

    # Classify generation mode.
    n_disabled = len(disabled)
    if n_disabled == 1:
        category = 'CONCENTRATED'
    elif n_disabled <= 3:
        category = 'FEW-SOURCE'
    else:
        category = 'DISPERSED'

    out = {
        'model': args.model,
        'n_layers': n_layers,
        'timestamp': datetime.now().isoformat(),
        'baseline_top1': baseline_top1,
        'floor_top1': floor_top1,
        'threshold': threshold,
        'final_disabled_set': list(disabled),
        'l_origin_from_step1': int(disabled[0]) if disabled else None,
        'final_top1': current_top1,
        'steps_to_kill': n_disabled,
        'category': category,
        'trajectory': trajectory,
    }

    out_path = os.path.join(args.savedir, f'{args.model}_rq2c_progressive.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)

    print(f"\n{'='*80}")
    print(f"SUMMARY: {args.model}")
    print(f"{'='*80}")
    print(f"  Steps to drop MA below threshold: {n_disabled}")
    print(f"  Disabled layers (in order):        {disabled}")
    print(f"  Final top1: {current_top1:.1f} (baseline {baseline_top1:.1f})")
    print(f"  Category:   {category}")
    print(f"\n  Saved to: {out_path}")


if __name__ == '__main__':
    main()
