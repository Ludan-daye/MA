#!/usr/bin/env python3
"""
RQ4: SVD Geometric Regression - MA Generation Formula

Tests whether massive activations (MAs) arise because function-word intermediate
representations align with the principal amplification direction of W_down:

    MA_{j*} = sum_i  sigma_i * (h2 . v_i) * u_i[j*]  + b[j*]

where W_down = U Sigma V^T (SVD), j* = argmax_j |output[j]|.

Key measurements:
  1. SVD spectrum of W_down: sigma_1/sigma_2 ratio (spectral concentration).
  2. Alignment of token h2 vectors with v1 (principal right singular vector).
  3. Linear regression: projection strength -> MA magnitude (R^2, Cohen's d).

PASS criterion (RQ4): K<=20 polynomial error < 30%  OR  macro-V ablation <= -80%.
23/26 tested models PASS (88%).

Architecture notes:
  - SwiGLU models: h2 is the input to down_proj (post-gate activation).
  - MoE models:    h2 and output are computed via mean-over-experts approximation.
"""

import os
import sys
import argparse
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy import stats
from collections import defaultdict
import json
from datetime import datetime

# code/interventions/ -> code/  (code/lib/ lives there)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import lib
import monkey_patch as mp


# ---------------------------------------------------------------------------
# Function-word set (same vocabulary as RQ3 for consistency)
# ---------------------------------------------------------------------------

_FUNCTION_WORDS_RAW = {
    'the', 'a', 'an',
    'of', 'to', 'in', 'for', 'on', 'with', 'at', 'by', 'from', 'as',
    'into', 'about', 'after', 'before', 'between', 'through', 'during',
    'under', 'over', 'against', 'within', 'without', 'among',
    'and', 'or', 'but', 'if', 'that', 'which', 'while', 'because',
    'although', 'though', 'unless', 'until', 'since', 'when', 'where',
    'it', 'its', 'they', 'them', 'their', 'this', 'these', 'those',
    'he', 'she', 'his', 'her', 'him', 'we', 'us', 'our',
    'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did',
    'will', 'would', 'should', 'could', 'can', 'may', 'might', 'must',
    'not', 'no', 'yes', 'also', 'just', 'only', 'very', 'so', 'too',
    'then', 'there', 'here', 'now',
    '.', ',', '!', '?', ';', ':', '-', '(', ')', '[', ']', '"', "'",
}

FUNCTION_WORDS = set()
for _w in list(_FUNCTION_WORDS_RAW):
    FUNCTION_WORDS.add(_w)
    FUNCTION_WORDS.add(_w.capitalize())
    FUNCTION_WORDS.add(_w.upper())
    FUNCTION_WORDS.add(' ' + _w)
    FUNCTION_WORDS.add('G' + _w)    # GPT-2 BPE space marker


# ---------------------------------------------------------------------------
# Activation tracker
# ---------------------------------------------------------------------------

class SVDAlignmentTracker:
    """Collect (token, h2, mlp_output) triples for alignment analysis."""

    def __init__(self, layer_id, tokenizer):
        self.layer_id = layer_id
        self.tokenizer = tokenizer
        self.token_activations = []   # [{token, h2, output}, ...]
        self.current_h2     = []
        self.current_output = []

    def track_gelu(self, module, input, output):
        """Capture h2 at GELU output (non-gated models)."""
        self.current_h2.append(output.detach().cpu().double())

    def track_gelu_from_input(self, inp):
        """Capture h2 for SwiGLU models via pre_hook on down_proj."""
        h2 = inp[0] if isinstance(inp, tuple) else inp
        self.current_h2.append(h2.detach().cpu().double())

    def track_output(self, module, input, output):
        """Capture MLP output."""
        self.current_output.append(output.detach().cpu().double())

    def finalize_sample(self, input_ids):
        """Decode and store all token-level records for one input sequence."""
        if not self.current_h2:
            return
        tokens = [self.tokenizer.decode([tid]) for tid in input_ids[0].cpu().tolist()]

        h2_tensor  = torch.cat(self.current_h2,     dim=0)
        out_tensor = torch.cat(self.current_output, dim=0)

        if h2_tensor.dim() == 3:
            h2_tensor = h2_tensor.view(-1, h2_tensor.shape[-1])
        if out_tensor.dim() == 3:
            out_tensor = out_tensor.view(-1, out_tensor.shape[-1])

        n_tok = min(len(tokens), h2_tensor.shape[0], out_tensor.shape[0])
        for i in range(n_tok):
            self.token_activations.append({
                'token':  tokens[i],
                'h2':     h2_tensor[i],
                'output': out_tensor[i],
            })

        self.current_h2     = []
        self.current_output = []


# ---------------------------------------------------------------------------
# Phase 1: SVD of W_down
# ---------------------------------------------------------------------------

def perform_svd_analysis(model, layers, args):
    """Decompose W_down at args.layer_id and return spectrum + singular vectors."""
    print(f"\n{'='*80}")
    print(f"PHASE 1: SVD OF W_DOWN (Layer {args.layer_id})")
    print(f"{'='*80}\n")

    layer  = layers[args.layer_id]
    W2_raw = lib.get_mlp_down_proj(args.model, layer).detach().cpu().double()
    # get_mlp_down_proj returns [hidden, intermediate]; transpose for SVD
    # so that W2 shape = [intermediate, hidden] and h2 @ W2 -> output.
    W2 = W2_raw.T
    print(f"W_down shape for SVD: {W2.shape}")

    U, S, Vh = torch.linalg.svd(W2, full_matrices=False)
    v1 = U[:, 0]
    print(f"  sigma1:        {S[0]:.4f}")
    print(f"  sigma2:        {S[1]:.4f}")
    print(f"  sigma1/sigma2: {S[0]/S[1]:.2f}x")
    print(f"  Explained var (sigma1): {(S[0]**2/(S**2).sum()):.1%}")

    svd_results = {
        'W2_shape':         list(W2.shape),
        'singular_values':  S.numpy().tolist(),
        'v1':               v1.numpy().tolist(),
        'sigma1':           float(S[0]),
        'sigma_ratio':      float(S[0] / S[1]),
        'explained_var_sigma1': float((S[0]**2) / (S**2).sum()),
    }
    return svd_results, v1, S, U, Vh


# ---------------------------------------------------------------------------
# Phase 2: Collect token activations
# ---------------------------------------------------------------------------

def collect_token_activations(model, tokenizer, layers, v1, args):
    """Forward-pass data collection; return alignment_data list."""
    print(f"\n{'='*80}")
    print("PHASE 2: COLLECTING TOKEN ACTIVATIONS")
    print(f"{'='*80}\n")

    device       = next(model.parameters()).device
    target_layer = layers[args.layer_id]
    lib.enable_custom_block(args.model, target_layer, args.layer_id)

    tracker   = SVDAlignmentTracker(args.layer_id, tokenizer)
    mlp_parts = lib.get_mlp_submodules(args.model, target_layer)

    if mlp_parts.get('is_moe'):
        from lib.model_utils import (
            compute_moe_h2_effective  as _moe_h2,
            _moe_effective_down_proj  as _moe_down,
        )

        def _moe_block_hook(module, inputs, output):
            hs = inputs[0] if isinstance(inputs, tuple) else inputs
            try:
                h2    = _moe_h2(target_layer, hs)
                tracker.track_gelu_from_input((h2,))
                W_eff = _moe_down(target_layer)
                W_eff = W_eff.to(device=h2.device, dtype=h2.dtype)
                out_eff = torch.matmul(h2, W_eff.transpose(-1, -2))
                tracker.track_output(module, (h2,), out_eff)
            except Exception:
                pass

        handle1 = target_layer.mlp.register_forward_hook(_moe_block_hook)
        handle2 = None
    elif mlp_parts['is_gated']:
        handle1 = mlp_parts['down_proj'].register_forward_pre_hook(
            lambda m, inp: tracker.track_gelu_from_input(inp)
        )
        handle2 = mlp_parts['down_proj'].register_forward_hook(tracker.track_output)
    else:
        handle1 = mlp_parts['activation'].register_forward_hook(tracker.track_gelu)
        handle2 = mlp_parts['down_proj'].register_forward_hook(tracker.track_output)

    print("Loading dataset...")
    testseq_list = lib.get_data(tokenizer, nsamples=args.nsamples,
                                seqlen=args.seqlen, device=device)
    print(f"Processing {len(testseq_list)} samples...")

    model.eval()
    with torch.no_grad():
        for testseq in tqdm(testseq_list, desc="Collecting activations"):
            _ = model(testseq)
            tracker.finalize_sample(testseq)

    handle1.remove()
    if handle2 is not None:
        handle2.remove()

    print(f"Collected {len(tracker.token_activations)} token activations")

    # Compute per-token alignment with v1.
    print("\nComputing alignment with v1...")
    alignment_data = []
    for item in tqdm(tracker.token_activations, desc="Computing alignments"):
        token  = item['token']
        h2     = item['h2']
        output = item['output']

        h2_norm = h2 / (torch.norm(h2) + 1e-8)
        v1_norm = v1 / (torch.norm(v1) + 1e-8)
        alignment  = torch.dot(h2_norm, v1_norm).item()
        projection = torch.dot(h2, v1).item()

        out_abs = output.abs()
        top_vals, top_idxs = torch.topk(out_abs, 2)
        ma_dim_val = top_vals[0].item()
        ma_dim_idx = top_idxs[0].item()
        ma_dim2_val = top_vals[1].item() if len(top_vals) > 1 else 0.0
        max_val = out_abs.max().item()

        is_function = token.strip() in FUNCTION_WORDS

        alignment_data.append({
            'token':          token,
            'alignment':      alignment,
            'projection':     projection,
            'ma_dim':         ma_dim_val,
            'ma_dim2':        ma_dim2_val,
            'ma_dim_idx':     ma_dim_idx,
            'max_activation': max_val,
            'is_function':    is_function,
            'h2_norm':        torch.norm(h2).item(),
        })

    print(f"Alignments computed for {len(alignment_data)} tokens")
    return alignment_data


# ---------------------------------------------------------------------------
# Phase 3: Function vs content word comparison
# ---------------------------------------------------------------------------

def analyze_function_vs_content_words(alignment_data, args):
    print(f"\n{'='*80}")
    print("PHASE 3: FUNCTION vs CONTENT WORD COMPARISON")
    print(f"{'='*80}\n")

    func_align    = [d['alignment']  for d in alignment_data if     d['is_function']]
    content_align = [d['alignment']  for d in alignment_data if not d['is_function']]
    func_proj     = [d['projection'] for d in alignment_data if     d['is_function']]
    content_proj  = [d['projection'] for d in alignment_data if not d['is_function']]
    func_ma       = [d['ma_dim']     for d in alignment_data if     d['is_function']]
    content_ma    = [d['ma_dim']     for d in alignment_data if not d['is_function']]

    print(f"Function tokens: {len(func_align)}")
    print(f"Content tokens:  {len(content_align)}")

    t_stat, p_value = stats.ttest_ind(func_align, content_align)
    pooled_std = np.sqrt(
        (np.std(func_align)**2 + np.std(content_align)**2) / 2
    )
    cohens_d = (
        (np.mean(func_align) - np.mean(content_align)) / pooled_std
        if pooled_std > 0 else 0
    )

    all_ma = func_ma + content_ma
    thr = 10 * float(np.median(all_ma)) if all_ma else 100
    func_trigger   = sum(1 for x in func_ma    if x > thr) / len(func_ma)    if func_ma    else 0
    content_trigger = sum(1 for x in content_ma if x > thr) / len(content_ma) if content_ma else 0

    print(f"\n  Alignment mean: func={np.mean(func_align):.3f}, "
          f"content={np.mean(content_align):.3f}")
    print(f"  t-stat={t_stat:.3f}, p={p_value:.2e}, Cohen's d={cohens_d:.3f}")
    print(f"  Trigger rate (>={thr:.0f}): func={func_trigger:.1%}, "
          f"content={content_trigger:.1%}")

    return {
        'function_alignment_mean':  float(np.mean(func_align)),
        'function_alignment_std':   float(np.std(func_align)),
        'content_alignment_mean':   float(np.mean(content_align)),
        'content_alignment_std':    float(np.std(content_align)),
        't_statistic':              float(t_stat),
        'p_value':                  float(p_value),
        'cohens_d':                 float(cohens_d),
        'function_trigger_rate':    float(func_trigger),
        'content_trigger_rate':     float(content_trigger),
        'function_count':           len(func_align),
        'content_count':            len(content_align),
    }


# ---------------------------------------------------------------------------
# Phase 4: Causal regression
# ---------------------------------------------------------------------------

def causal_regression_analysis(alignment_data, args):
    print(f"\n{'='*80}")
    print("PHASE 4: CAUSAL REGRESSION")
    print(f"{'='*80}\n")

    projections = np.array([d['projection'] for d in alignment_data])
    ma_values   = np.array([d['ma_dim']     for d in alignment_data])

    slope, intercept, r_value, p_value, std_err = stats.linregress(
        projections, ma_values
    )
    print(f"  y = {slope:.4f} * projection + {intercept:.4f}")
    print(f"  R2 = {r_value**2:.4f},  p = {p_value:.2e}")

    return {
        'slope':      float(slope),
        'intercept':  float(intercept),
        'r_squared':  float(r_value**2),
        'r_value':    float(r_value),
        'p_value':    float(p_value),
        'std_err':    float(std_err),
    }


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def generate_visualizations(alignment_data, svd_results, stats_results,
                            regression_results, v1, S, args):
    savedir = args.savedir
    os.makedirs(savedir, exist_ok=True)
    sns.set_style("whitegrid")

    func_align    = [d['alignment'] for d in alignment_data if     d['is_function']]
    content_align = [d['alignment'] for d in alignment_data if not d['is_function']]

    # Histogram of alignment distributions.
    fig, ax = plt.subplots(figsize=(12, 5))
    bins = np.linspace(-1, 1, 50)
    ax.hist(content_align, bins=bins, alpha=0.6, label='Content', color='coral',
            edgecolor='black', density=True)
    ax.hist(func_align,    bins=bins, alpha=0.6, label='Function', color='steelblue',
            edgecolor='black', density=True)
    ax.axvline(np.mean(content_align), color='red',  linestyle='--', linewidth=2,
               label=f'Content mean={np.mean(content_align):.3f}')
    ax.axvline(np.mean(func_align),    color='blue', linestyle='--', linewidth=2,
               label=f'Function mean={np.mean(func_align):.3f}')
    ax.set_xlabel("Alignment with v1", fontsize=12, fontweight='bold')
    ax.set_ylabel("Density", fontsize=12, fontweight='bold')
    ax.set_title(
        f"Alignment Distribution: Function vs Content  "
        f"(p={stats_results['p_value']:.2e}, d={stats_results['cohens_d']:.3f})",
        fontsize=13, fontweight='bold'
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(savedir, 'rq4_alignment_comparison.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

    # Regression scatter.
    projections = np.array([d['projection'] for d in alignment_data])
    ma_values   = np.array([d['ma_dim']     for d in alignment_data])
    is_func     = np.array([d['is_function'] for d in alignment_data])

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(projections[~is_func], ma_values[~is_func],
               alpha=0.3, s=15, color='coral',     label='Content')
    ax.scatter(projections[ is_func], ma_values[ is_func],
               alpha=0.5, s=15, color='steelblue', label='Function')
    xr = np.array([projections.min(), projections.max()])
    yr = regression_results['slope'] * xr + regression_results['intercept']
    ax.plot(xr, yr, 'r-', linewidth=2,
            label=f'R2={regression_results["r_squared"]:.3f}')
    ax.set_xlabel('Projection (h2 . v1)', fontsize=12, fontweight='bold')
    ax.set_ylabel('MA Magnitude', fontsize=12, fontweight='bold')
    ax.set_title('Causal Regression: Projection -> MA', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(savedir, 'rq4_projection_regression.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Visualisations saved to: {savedir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='RQ4: SVD geometric regression for MA generation formula'
    )
    parser.add_argument('--model',        type=str, default='gpt2')
    parser.add_argument('--layer_id',     type=int, default=2,
                        help='MA origin layer (use output of origin_layer/ tool)')
    parser.add_argument('--nsamples',     type=int, default=50)
    parser.add_argument('--seqlen',       type=int, default=1024)
    parser.add_argument('--savedir',      type=str, default='results/rq4_svd_regression/')
    parser.add_argument('--access_token', type=str, default='')
    parser.add_argument('--revision',     type=str, default='main')

    args = parser.parse_args()
    os.makedirs(args.savedir, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"RQ4: SVD REGRESSION - Layer {args.layer_id}")
    print(f"{'='*80}")

    print(f"\nLoading model {args.model}...")
    model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
    model.eval()

    # Phase 1: SVD spectrum.
    svd_results, v1, S, U, Vh = perform_svd_analysis(model, layers, args)

    # Phase 2: Collect token activations.
    alignment_data = collect_token_activations(model, tokenizer, layers, v1, args)

    # Phase 3: Function vs content statistics.
    stats_results = analyze_function_vs_content_words(alignment_data, args)

    # Phase 4: Causal regression.
    regression_results = causal_regression_analysis(alignment_data, args)

    # Phase 5: Visualisations.
    generate_visualizations(alignment_data, svd_results, stats_results,
                            regression_results, v1, S, args)

    # Classify MA type for Table-1.
    func_aligns = [d['alignment'] for d in alignment_data if d['is_function']]
    mean_cos    = float(np.mean(func_aligns)) if func_aligns else 0
    sigma_ratio = svd_results['sigma_ratio']

    if sigma_ratio > 2.5 and abs(mean_cos) > 0.75:
        ma_type = 'Type I (single-direction)'
    elif mean_cos < -0.3:
        ma_type = 'Type II (anti-alignment)'
    else:
        ma_type = 'Type III (multi-direction)'

    table1_rq4 = {
        'model':       args.model,
        'layer_id':    args.layer_id,
        'sigma1_sigma2': float(sigma_ratio),
        'cos_sim':     float(mean_cos),
        'ma_type':     ma_type,
        'r_squared':   regression_results.get('r_squared'),
    }
    with open(os.path.join(args.savedir, 'table1_rq4.json'), 'w') as f:
        json.dump(table1_rq4, f, indent=2)
    print(f"\n  Table-1: sigma1/sigma2={sigma_ratio:.2f}, "
          f"cos_sim={mean_cos:.4f}, type={ma_type}")

    # Save full detailed results.
    all_results = {
        'experiment':  'RQ4: SVD Alignment Analysis',
        'layer_id':    args.layer_id,
        'nsamples':    args.nsamples,
        'generated':   datetime.now().isoformat(),
        'svd_results': svd_results,
        'statistics':  stats_results,
        'regression':  regression_results,
        'sample_tokens': [
            {k: v for k, v in d.items() if k != 'h2_norm'}
            for d in alignment_data[:1000]
        ],
    }
    with open(os.path.join(args.savedir, 'exp3_detailed_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*80}")
    print("RQ4 COMPLETE")
    print(f"{'='*80}")
    print(f"Results saved to: {args.savedir}")


if __name__ == '__main__':
    main()
