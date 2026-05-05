#!/usr/bin/env python3
"""
RQ5 (Macro version): Multi-layer macro-v1 projection-out ablation.

For models with dispersed multi-layer MA generation (e.g., GPT-2, OPT,
Qwen3-32B, Qwen3.5-27B), a single-layer V-ablation has little effect because
sigma_1/sigma_2 is weak per layer. However, aggregating the hidden-state
change across origin layers via SVD reveals a strong macro direction.

Algorithm:
  1. Forward pass; hook captures:
         Delta_h = h_after_last_origin_layer - h_before_first_origin_layer
  2. SVD(Delta_h) -> macro_v1 (shape [hidden_dim]), the dominant write direction.
  3. For every layer in origin_layers, project macro_v1 out of W_down:
         W_down_ablated = (I - v v^T) W_down
     This prevents each layer from writing along the macro direction.
  4. Second forward pass; measure MA change.

Expected result for dispersed models: DeltaMA <= -80%.

Difference from rq5_v_ablation.py (single-layer version):
  - Single-layer: replaces V with a random orthogonal matrix in ONE layer.
  - Macro version: projects out the macro direction from W_down in MULTIPLE layers.
"""

import os
import sys
import argparse
import json
from datetime import datetime
from typing import List

import torch
import numpy as np
from tqdm import tqdm

# code/interventions/ -> code/  (code/lib/ lives there)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import lib


def get_blocks(model, model_name: str):
    """Return transformer layer list (consistent with exp6_macro_svd_full naming)."""
    nl = model_name.lower()
    if 'gpt2' in nl or 'gptj' in nl or 'gpt_j' in nl:
        return list(model.transformer.h)
    if 'opt'    in nl:
        return list(model.model.decoder.layers)
    if 'bloom'  in nl:
        return list(model.transformer.h)
    if 'falcon' in nl:
        return list(model.transformer.h)
    return list(model.model.layers)


def measure_ma(model, tokenizer, device, layers, layer_id_for_capture,
               hidden_size, seq_len, model_name, nsamples, seed=0):
    """Measure MA statistics; mirrors rq5_v_ablation.measure_ma."""
    data  = lib.get_data(tokenizer, nsamples=nsamples, seqlen=seq_len, device=device)
    layer = layers[layer_id_for_capture]
    top1_values    = []
    ma_dims        = None
    per_dim_values = {}

    with torch.no_grad():
        for seq in tqdm(data, desc="Measuring MA"):
            _ = model(seq)
            if not hasattr(layer, 'feat') or layer.feat is None:
                continue
            feat     = layer.feat
            feat_abs = feat.abs()
            if ma_dims is None:
                detected = lib.detect_ma_dimensions(feat, top_k=2)
                ma_dims  = [d[0] for d in detected]
                for d in ma_dims:
                    per_dim_values[d] = []
            top1_values.append(feat_abs.max().item())
            feat_flat = (feat_abs.view(-1, feat_abs.shape[-1])
                         if feat_abs.dim() == 3 else feat_abs)
            for d in ma_dims:
                if d < feat_flat.shape[-1]:
                    per_dim_values[d].append(feat_flat[:, d].max().item())

    return {
        'top1_values': top1_values,
        'top1_mean':   float(np.mean(top1_values)) if top1_values else 0.0,
        'top1_max':    float(np.max(top1_values))  if top1_values else 0.0,
        'ma_dims':     ma_dims,
        'per_dim_max': {int(d): float(np.max(v))
                        for d, v in per_dim_values.items()} if per_dim_values else {},
    }


def compute_macro_v1(model, tokenizer, device, origin_layers, model_name,
                     nsamples, seqlen):
    """
    Compute macro_v1 via SVD of Delta_h across origin layers.

    Delta_h = h_after_last_origin_layer - h_before_first_origin_layer,
    stacked over all tokens in the forward pass.

    Returns:
        v1     : [hidden_dim] tensor (CPU).
        sigma1 : largest singular value.
        eta    : sigma1 / sigma2 ratio.
    """
    blocks  = get_blocks(model, model_name)
    L_first = min(origin_layers)
    L_last  = max(origin_layers)

    pre_buf, post_buf = [], []

    def pre_hook(m, args, kwargs):
        x = (args[0] if args and len(args) > 0
             else kwargs.get('hidden_states'))
        if x is None:
            raise RuntimeError("Cannot find hidden_states in pre_hook")
        pre_buf.append(x.detach().cpu().float().clone())

    def post_hook(m, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        post_buf.append(o.detach().cpu().float().clone())

    pre_h  = blocks[L_first].register_forward_pre_hook(pre_hook,  with_kwargs=True)
    post_h = blocks[L_last ].register_forward_hook(post_hook)

    testseq_list = lib.get_data(tokenizer, nsamples=nsamples,
                                seqlen=seqlen, device=device)
    with torch.inference_mode():
        for seq in testseq_list:
            _ = model(seq.to(device))

    pre_h.remove()
    post_h.remove()

    H_in   = torch.cat([t.view(-1, t.shape[-1]) for t in pre_buf],  dim=0)
    H_out  = torch.cat([t.view(-1, t.shape[-1]) for t in post_buf], dim=0)
    Delta  = H_out - H_in

    U_m, S_m, Vh_m = torch.linalg.svd(Delta, full_matrices=False)
    v1  = Vh_m[0].clone()
    eta = float(S_m[0] / S_m[1]) if len(S_m) > 1 else float('inf')

    return v1, float(S_m[0].item()), eta


def main():
    parser = argparse.ArgumentParser(
        description='RQ5 (macro): Multi-layer macro-v1 projection-out ablation'
    )
    parser.add_argument('--model',         type=str, required=True)
    parser.add_argument('--origin_layers', type=str, required=True,
                        help='Comma-separated list of origin layer indices, '
                             'e.g. "0,1,2,3,4"')
    parser.add_argument('--capture_layer', type=int, default=None,
                        help='Layer at which MA is measured; '
                             'defaults to max(origin_layers)')
    parser.add_argument('--nsamples',      type=int, default=30)
    parser.add_argument('--seqlen',        type=int, default=None,
                        help='Sequence length; defaults to model seq_len')
    parser.add_argument('--seed',          type=int, default=0)
    parser.add_argument('--access_token',  type=str, default='')
    parser.add_argument('--revision',      type=str, default='main')
    parser.add_argument('--savedir',       type=str,
                        default='results/rq5_macro_v_ablation/')
    parser.add_argument('--force_fp32',    action='store_true',
                        help='Load model in float32 (recommended for GLM-4 series)')

    args = parser.parse_args()
    os.makedirs(args.savedir, exist_ok=True)

    origin        = [int(x) for x in args.origin_layers.split(',')]
    capture_layer = args.capture_layer if args.capture_layer is not None else max(origin)

    print("\n" + "=" * 80)
    print("RQ5 (MACRO): MULTI-LAYER MACRO-V1 PROJECTION-OUT ABLATION")
    print("=" * 80)
    print(f"\nModel: {args.model}")
    print(f"Origin layers: {origin}")
    print(f"MA capture layer: {capture_layer}")
    print(f"Samples: {args.nsamples}")

    # Step 1: Load model.
    print("\n[1/6] Loading model...")
    model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
    model.eval()
    seqlen = args.seqlen if args.seqlen is not None else seq_len

    # Step 2: Enable feature capture on the MA measurement layer.
    lib.enable_custom_block(args.model, layers[capture_layer], capture_layer)

    # Step 3: Baseline MA.
    print("\n[2/6] Measuring baseline MA...")
    baseline = measure_ma(model, tokenizer, device, layers, capture_layer,
                          hidden_size, seqlen, args.model, args.nsamples, args.seed)
    print(f"  baseline top1_mean = {baseline['top1_mean']:.2f}")
    print(f"  ma_dims = {baseline['ma_dims']}")

    # Step 4: Compute macro v1.
    print("\n[3/6] Computing macro v1 via Delta_h SVD...")
    v1_macro, sigma1_macro, eta_macro = compute_macro_v1(
        model, tokenizer, device, origin, args.model, args.nsamples, seqlen
    )
    print(f"  macro sigma1 = {sigma1_macro:.3f}")
    print(f"  macro eta (sigma1/sigma2) = {eta_macro:.3f}")
    print(f"  macro v1 shape = {tuple(v1_macro.shape)}")

    # Step 5: Project macro_v1 out of W_down for each origin layer.
    # Dense models:   W' = (I - v v^T) W_down (applied once).
    # MoE models:     (I - v v^T) applied independently to every expert's W_down,
    #                 preserving per-expert diversity.
    # Both cases are handled transparently by lib.project_out_mlp_down_proj.
    print(f"\n[4/6] Projecting out macro v1 from W_down of layers {origin}...")
    W_originals = {}
    for lid in origin:
        W_orig_saved = lib.project_out_mlp_down_proj(args.model, layers[lid], v1_macro)
        W_originals[lid] = W_orig_saved
        if lib._is_moe_layer(layers[lid]):
            print(f"  L{lid}: MoE — (I - vv^T) applied per-expert")
        else:
            print(f"  L{lid}: dense W_down {tuple(W_orig_saved.shape)} ablated")

    # Step 6: Ablated MA.
    print("\n[5/6] Measuring ablated MA...")
    ablated = measure_ma(model, tokenizer, device, layers, capture_layer,
                         hidden_size, seqlen, args.model, args.nsamples, args.seed)
    print(f"  ablated top1_mean = {ablated['top1_mean']:.2f}")

    # Step 7: Restore original weights.
    print("\n[6/6] Restoring original weights...")
    for lid in origin:
        lib.restore_mlp_down_proj(args.model, layers[lid], W_originals[lid])

    # Compute DeltaMA.
    base = baseline['top1_mean']
    abl  = ablated['top1_mean']
    delta_mean = (abl - base) / base * 100 if base > 0 else 0.0
    delta_max  = (
        (ablated['top1_max'] - baseline['top1_max']) / baseline['top1_max'] * 100
        if baseline['top1_max'] > 0 else 0.0
    )
    delta_per_dim = {}
    for d in (baseline['ma_dims'] or []):
        bv = baseline['per_dim_max'].get(int(d), 0.0)
        av = ablated['per_dim_max'].get(int(d), 0.0)
        delta_per_dim[int(d)] = (av - bv) / bv * 100 if bv > 0 else 0.0

    results = {
        'model':         args.model,
        'origin_layers': origin,
        'capture_layer': capture_layer,
        'nsamples':      args.nsamples,
        'seqlen':        seqlen,
        'seed':          args.seed,
        'timestamp':     datetime.now().isoformat(),
        'macro_svd': {
            'sigma1': sigma1_macro,
            'eta':    eta_macro,
        },
        'baseline': {
            'top1_mean': baseline['top1_mean'],
            'top1_max':  baseline['top1_max'],
            'ma_dims':   [int(d) for d in (baseline['ma_dims'] or [])],
            'per_dim_max': {str(k): v for k, v in baseline['per_dim_max'].items()},
        },
        'ablated': {
            'top1_mean': ablated['top1_mean'],
            'top1_max':  ablated['top1_max'],
            'per_dim_max': {str(k): v for k, v in ablated['per_dim_max'].items()},
        },
        'delta_ma': {
            'top1_mean_pct': delta_mean,
            'top1_max_pct':  delta_max,
            'per_dim_pct':   {str(k): v for k, v in delta_per_dim.items()},
        },
    }

    out_path = os.path.join(args.savedir, f'{args.model}_macro_v_ablation_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"  Baseline MA:      {baseline['top1_mean']:.2f}")
    print(f"  Ablated  MA:      {ablated['top1_mean']:.2f}")
    print(f"  DeltaMA (mean):   {delta_mean:+.1f}%")
    print(f"  DeltaMA (max):    {delta_max:+.1f}%")
    print(f"  Macro eta:        {eta_macro:.3f}")
    verdict = 'PASS' if abs(delta_mean) >= 80 else 'PARTIAL'
    print(f"  Verdict:          {verdict} (threshold: -80%)")
    print(f"\n  Saved: {out_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
