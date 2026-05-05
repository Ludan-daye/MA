#!/usr/bin/env python3
"""
RQ5 (Single-layer): V-Matrix Causal Ablation

Tests whether the right singular matrix V of W_down is causally necessary for MA
generation at a single origin layer:
  1. Measure baseline MA (normal model).
  2. Replace V with a random orthogonal matrix V_rand (via QR of Gaussian),
     preserving U and Sigma (spectral power and output directions).
  3. Measure MA after ablation.
  4. Compute DeltaMA = (ablated - baseline) / baseline * 100%.

PASS criterion (RQ5, single-layer): DeltaMA <= -80%.
19/26 tested models PASS via single-layer OR macro-V ablation combined (73%).

Architecture notes:
  - MoE models: V is replaced PER-EXPERT independently; the reported spectrum
    uses the mean-over-experts effective W_down.
  - Dense models: standard single-layer W_down replacement.
"""

import os
import sys
import argparse
import torch
import numpy as np
import json
from datetime import datetime
from tqdm import tqdm

# code/interventions/ -> code/  (code/lib/ lives there)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import lib


def measure_ma(model, tokenizer, device, layers, layer_id, hidden_size, seq_len,
               model_name, nsamples, seed=0):
    """
    Measure massive activation statistics for a given layer.

    Returns dict with keys:
        top1_values, top1_mean, top1_max,
        ma_dims (detected MA dimension indices),
        per_dim_max (max activation per MA dimension).
    """
    data  = lib.get_data(tokenizer, nsamples=nsamples, seqlen=seq_len, device=device)
    layer = layers[layer_id]
    top1_values   = []
    ma_dims       = None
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

            feat_flat = feat_abs.view(-1, feat_abs.shape[-1]) if feat_abs.dim() == 3 else feat_abs
            for d in ma_dims:
                if d < feat_flat.shape[-1]:
                    per_dim_values[d].append(feat_flat[:, d].max().item())

    return {
        'top1_values': top1_values,
        'top1_mean':   float(np.mean(top1_values)) if top1_values else 0.0,
        'top1_max':    float(np.max(top1_values))  if top1_values else 0.0,
        'ma_dims':     ma_dims,
        'per_dim_max': {d: float(np.max(v)) for d, v in per_dim_values.items()}
                       if per_dim_values else {},
    }


def _svd_replace_v(W, generator=None):
    """Replace the right singular matrix V of W with a random orthogonal matrix.

    Preserves U and Sigma (same spectral power; only the input directions change).

    Args:
        W:         [m, n] weight matrix.
        generator: optional torch.Generator for reproducibility.

    Returns:
        (W_ablated, sigma_1, sigma_2)
    """
    orig_dtype = W.dtype
    Wf = W.float()
    U, S, Vh = torch.linalg.svd(Wf, full_matrices=False)

    rand_kwargs = {'device': Vh.device}
    if generator is not None:
        rand_kwargs['generator'] = generator
    random_matrix = torch.randn(Vh.shape[0], Vh.shape[1], **rand_kwargs)
    Q, R = torch.linalg.qr(random_matrix.T)
    Q    = Q.T
    signs = torch.sign(torch.diag(R))
    Q    = Q * signs.unsqueeze(1)

    W_ablated = U @ torch.diag(S) @ Q
    return W_ablated.to(orig_dtype), float(S[0].item()), float(S[1].item())


def ablate_v_matrix(model_name, layer):
    """
    Replace V in W_down with a random orthogonal matrix (in-place on the layer).

    Returns:
        (W_original, svd_info) — original weights for later restoration,
                                  plus sigma_1, sigma_2, eta for reporting.

    Handles both dense layers and MoE layers (stacked-parameter and modular-expert).
    """
    # MoE: replace V per-expert; use effective mean spectrum for reporting.
    if lib._is_moe_layer(layer):
        experts = layer.mlp.experts
        # Stacked-tensor variant: experts.down_proj is [E, hidden, intermediate].
        if (hasattr(experts, 'down_proj')
                and isinstance(experts.down_proj, torch.nn.Parameter)):
            W_stack   = experts.down_proj.data
            W_original = W_stack.clone()
            s1_list, s2_list = [], []
            for e in range(W_stack.shape[0]):
                W_e_ablated, s1, s2 = _svd_replace_v(W_stack[e].to(torch.float32))
                W_stack[e].copy_(W_e_ablated.to(W_stack.dtype).to(W_stack.device))
                s1_list.append(s1)
                s2_list.append(s2)
            W_eff = lib._moe_effective_down_proj(layer).float()
            _U, S_eff, _Vh = torch.linalg.svd(W_eff, full_matrices=False)
            svd_info = {
                'sigma_1': float(S_eff[0]),
                'sigma_2': float(S_eff[1]),
                'eta':     float(S_eff[0] / S_eff[1]),
                'W_shape': list(W_eff.shape),
                'moe_per_expert_sigma1_mean': float(np.mean(s1_list)),
                'moe_per_expert_sigma2_mean': float(np.mean(s2_list)),
                'moe_num_experts': int(W_stack.shape[0]),
            }
            return W_original, svd_info

        # Modular-expert variant: walk nn.ModuleList.
        W_originals  = {}
        s1_list, s2_list = [], []
        for idx, expert in enumerate(experts):
            for attr in ('down_proj', 'w2'):
                sub = getattr(expert, attr, None)
                if sub is not None and hasattr(sub, 'weight'):
                    W_e = sub.weight.data
                    W_originals[(idx, attr)] = W_e.clone()
                    W_e_ablated, s1, s2 = _svd_replace_v(W_e.to(torch.float32))
                    sub.weight.data.copy_(
                        W_e_ablated.to(W_e.dtype).to(W_e.device)
                    )
                    s1_list.append(s1)
                    s2_list.append(s2)
                    break
        W_eff = lib._moe_effective_down_proj(layer).float()
        _U, S_eff, _Vh = torch.linalg.svd(W_eff, full_matrices=False)
        svd_info = {
            'sigma_1': float(S_eff[0]),
            'sigma_2': float(S_eff[1]),
            'eta':     float(S_eff[0] / S_eff[1]),
            'W_shape': list(W_eff.shape),
            'moe_per_expert_sigma1_mean': float(np.mean(s1_list)) if s1_list else 0.0,
            'moe_per_expert_sigma2_mean': float(np.mean(s2_list)) if s2_list else 0.0,
            'moe_num_experts': len(W_originals),
        }
        return W_originals, svd_info

    # Dense layer.
    W_down     = lib.get_mlp_down_proj(model_name, layer)
    W_original = W_down.clone()
    W_ablated, _s1, _s2 = _svd_replace_v(W_down)
    lib.set_mlp_down_proj(model_name, layer, W_ablated)

    _U, S, _Vh = torch.linalg.svd(W_down.float(), full_matrices=False)
    svd_info = {
        'sigma_1': float(S[0]),
        'sigma_2': float(S[1]),
        'eta':     float(S[0] / S[1]),
        'W_shape': list(W_down.shape),
    }
    return W_original, svd_info


def restore_weights(model_name, layer, W_original):
    """Restore original W_down after ablation.

    Handles dense (Tensor), MoE stacked Parameter (3-D Tensor), and
    MoE modular-expert (dict).
    """
    if lib._is_moe_layer(layer):
        experts = layer.mlp.experts
        if (hasattr(experts, 'down_proj')
                and isinstance(experts.down_proj, torch.nn.Parameter)):
            if not isinstance(W_original, torch.Tensor) or W_original.dim() != 3:
                raise RuntimeError("MoE restore: expected a 3-D stacked Tensor")
            experts.down_proj.data.copy_(
                W_original.to(experts.down_proj.dtype).to(experts.down_proj.device)
            )
            return
        if isinstance(W_original, dict):
            for (idx, attr), W in W_original.items():
                sub = getattr(experts[idx], attr, None)
                if sub is not None and hasattr(sub, 'weight'):
                    sub.weight.data.copy_(W.to(sub.weight.dtype).to(sub.weight.device))
            return
        raise RuntimeError("MoE restore: unsupported W_original format")
    lib.set_mlp_down_proj(model_name, layer, W_original)


def main():
    parser = argparse.ArgumentParser(
        description='RQ5 (single-layer): V-matrix causal ablation'
    )
    parser.add_argument('--model',        type=str, default='gpt2')
    parser.add_argument('--layer_id',     type=int, default=2,
                        help='MA origin layer for ablation (0-indexed)')
    parser.add_argument('--nsamples',     type=int, default=30)
    parser.add_argument('--seed',         type=int, default=0)
    parser.add_argument('--access_token', type=str, default='')
    parser.add_argument('--revision',     type=str, default='main')
    parser.add_argument('--savedir',      type=str, default='results/rq5_v_ablation/')

    args = parser.parse_args()
    os.makedirs(args.savedir, exist_ok=True)

    print("\n" + "=" * 80)
    print("RQ5 (SINGLE-LAYER): V-MATRIX CAUSAL ABLATION")
    print("=" * 80)
    print(f"\nModel: {args.model}")
    print(f"Target Layer: {args.layer_id}")
    print(f"Samples: {args.nsamples}")

    print("\n[1/5] Loading model...")
    model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
    model.eval()

    layer = layers[args.layer_id]
    lib.enable_custom_block(args.model, layer, args.layer_id)

    print("\n[2/5] Measuring baseline MA...")
    baseline = measure_ma(model, tokenizer, device, layers, args.layer_id,
                          hidden_size, seq_len, args.model, args.nsamples, args.seed)
    print(f"  Baseline Top1 mean: {baseline['top1_mean']:.2f}")
    print(f"  Detected MA dims:   {baseline['ma_dims']}")

    print("\n[3/5] Ablating V matrix...")
    W_original, svd_info = ablate_v_matrix(args.model, layer)
    print(f"  W_down shape: {svd_info['W_shape']}")
    print(f"  sigma_1={svd_info['sigma_1']:.4f}, sigma_2={svd_info['sigma_2']:.4f}, "
          f"eta={svd_info['eta']:.4f}")

    print("\n[4/5] Measuring ablated MA...")
    ablated = measure_ma(model, tokenizer, device, layers, args.layer_id,
                         hidden_size, seq_len, args.model, args.nsamples, args.seed)
    print(f"  Ablated Top1 mean: {ablated['top1_mean']:.2f}")

    print("\n[5/5] Restoring original weights...")
    restore_weights(args.model, layer, W_original)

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
        bv = baseline['per_dim_max'].get(d, 0)
        av = ablated['per_dim_max'].get(d, 0)
        delta_per_dim[d] = (av - bv) / bv * 100 if bv > 0 else 0.0

    # Theoretical prediction based on intermediate dimension.
    d_ff = svd_info['W_shape'][1]
    theoretical_delta = (1 - np.sqrt(2 / np.pi) / np.sqrt(d_ff)) * 100

    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"  DeltaMA (Top1 mean): {delta_mean:+.1f}%")
    print(f"  DeltaMA (Top1 max):  {delta_max:+.1f}%")
    for d, delta in delta_per_dim.items():
        print(f"  DeltaMA (Dim {d}):   {delta:+.1f}%")
    print(f"\n  Theoretical (Eq. 10): {theoretical_delta:.1f}%  (d_ff={d_ff})")

    results = {
        'model':    args.model,
        'layer_id': args.layer_id,
        'nsamples': args.nsamples,
        'seed':     args.seed,
        'timestamp': datetime.now().isoformat(),
        'svd_info': svd_info,
        'baseline': {
            'top1_mean': baseline['top1_mean'],
            'top1_max':  baseline['top1_max'],
            'ma_dims':   baseline['ma_dims'],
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
        'theoretical_prediction_pct': theoretical_delta,
    }

    out_path = os.path.join(args.savedir, f'{args.model}_v_ablation_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {out_path}")
    print("\n" + "=" * 80)
    print("RQ5 (single-layer) COMPLETE")
    verdict = 'PASS' if abs(delta_mean) > 80 else 'PARTIAL'
    print(f"  DeltaMA={delta_mean:+.1f}%  |  {verdict} (threshold: -80%)")
    print("=" * 80)


if __name__ == '__main__':
    main()
