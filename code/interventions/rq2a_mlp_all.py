#!/usr/bin/env python3
"""
RQ2a: MLP Feasibility Test - Do MLP Layers Generate Massive Activations?

Tests whether MLP layers are the source of massive activations (MAs) by comparing:
  1. Baseline:          Normal model (all components active).
  2. All MLP Disabled:  Every MLP block zeroed out.

PASS criterion (RQ2a): retain% = disabled_top1 / baseline_top1 * 100 <= 10%.
22/26 tested models PASS (85%), confirming MLP as the primary MA source.

Architecture note: OPT's decoder layers have no '.mlp' attribute; the down-
projection is '.fc2'. The hook helper lib.get_mlp_module_for_hook() handles this.
"""

import os
import sys
import argparse
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime

# code/interventions/ -> code/  (code/lib/ lives there)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import lib
import monkey_patch as mp


class MLPDisableHook:
    """
    Forward hook that zeros out the MLP output for one layer.

    Handles both plain-tensor and tuple outputs:
      - Plain tensor:  typical for llama/qwen/... and OPT's fc2.
      - Tuple:         some wrappers and MoE SparseMoeBlock, which returns
                       (hidden_states, router_logits). Only hidden_states is zeroed;
                       the rest of the tuple is returned unchanged.
    """
    def __call__(self, module, input, output):
        if isinstance(output, tuple):
            if len(output) == 0:
                return output
            zeroed = (
                torch.zeros_like(output[0])
                if torch.is_tensor(output[0])
                else output[0]
            )
            return (zeroed,) + tuple(output[1:])
        return torch.zeros_like(output)


def run_experiment(args, mode='baseline'):
    """
    Run one experimental configuration.

    Args:
        args: CLI arguments namespace.
        mode: 'baseline' or 'all_mlp_disabled'.

    Returns:
        Tuple (results_dict, layer_stats_dict).
    """
    print(f"\n{'='*80}")
    print(f"Running Experiment: {mode.upper()}")
    print(f"{'='*80}\n")

    model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
    model.eval()

    print("Enabling feature capture for all layers...")
    for layer_id in range(len(layers)):
        lib.enable_custom_block(args.model, layers[layer_id], layer_id)

    # Register MLP-disabling hooks for non-baseline runs.
    hooks = []
    if mode == 'all_mlp_disabled':
        print("\nRegistering MLP-disable hooks...")
        for layer_id in range(len(layers)):
            layer = layers[layer_id]
            hook = MLPDisableHook()
            print(f"  Layer {layer_id}: disabling MLP")
            # lib.get_mlp_module_for_hook returns layer.fc2 for OPT and
            # layer.mlp for all other architectures.
            mlp_mod = lib.get_mlp_module_for_hook(args.model, layer)
            handle = mlp_mod.register_forward_hook(hook)
            hooks.append(handle)

    # Optional: capture MLP and attention output maxima for ratio reporting
    # (baseline only — gives MLP-vs-attention comparison statistics).
    mlp_output_store = {}
    attn_output_store = {}

    def make_output_hook(store, lid):
        def hook_fn(module, input, output):
            out = output[0] if isinstance(output, tuple) else output
            store[lid] = out.detach().abs().max().item()
        return hook_fn

    ratio_hooks = []
    if mode == 'baseline':
        for layer_id in range(len(layers)):
            layer = layers[layer_id]
            try:
                mlp_module = lib.get_mlp_module_for_hook(args.model, layer)
            except AttributeError:
                mlp_module = None
            if mlp_module is not None:
                h = mlp_module.register_forward_hook(
                    make_output_hook(mlp_output_store, layer_id)
                )
                ratio_hooks.append(h)
            attn_module = (
                getattr(layer, 'attn', None)
                or getattr(layer, 'self_attn', None)
                or getattr(layer, 'attention', None)
            )
            if attn_module:
                h = attn_module.register_forward_hook(
                    make_output_hook(attn_output_store, layer_id)
                )
                ratio_hooks.append(h)

    print("\nLoading dataset...")
    testseq_list = lib.get_data(tokenizer, nsamples=args.nsamples,
                                seqlen=seq_len, device=device)

    n_layers = len(layers)
    layer_stats = {}
    ma_dims = None

    for layer_id in range(n_layers):
        layer_stats[layer_id] = {
            'top1': [], 'top2': [], 'top3': [], 'median': [],
            'ma_dim0': [], 'ma_dim1': [],
            'mlp_max': [], 'attn_max': [],
        }

    print(f"\nProcessing {len(testseq_list)} samples...")

    with torch.no_grad():
        for idx, testseq in enumerate(tqdm(testseq_list, desc=f"Processing ({mode})")):
            _ = model(testseq)

            for layer_id in range(n_layers):
                layer = layers[layer_id]
                if not hasattr(layer, 'feat') or layer.feat is None:
                    continue

                feat_abs = layer.feat.abs()
                if len(feat_abs.shape) == 3:
                    feat_abs = feat_abs.view(-1, feat_abs.shape[-1])

                sorted_vals, _ = torch.sort(feat_abs.flatten(), descending=True)
                layer_stats[layer_id]['top1'].append(sorted_vals[0].item())
                layer_stats[layer_id]['top2'].append(sorted_vals[1].item())
                layer_stats[layer_id]['top3'].append(sorted_vals[2].item())
                layer_stats[layer_id]['median'].append(torch.median(feat_abs).item())

                if ma_dims is None and layer_id == 0:
                    detected = lib.detect_ma_dimensions(layer.feat, top_k=2)
                    ma_dims = [d[0] for d in detected]
                    print(f"  Detected MA dimensions: {ma_dims}")

                if ma_dims and feat_abs.shape[1] > max(ma_dims):
                    layer_stats[layer_id]['ma_dim0'].append(
                        torch.max(feat_abs[:, ma_dims[0]]).item()
                    )
                    layer_stats[layer_id]['ma_dim1'].append(
                        torch.max(feat_abs[:, ma_dims[1]]).item()
                    )

                if layer_id in mlp_output_store:
                    layer_stats[layer_id]['mlp_max'].append(mlp_output_store[layer_id])
                if layer_id in attn_output_store:
                    layer_stats[layer_id]['attn_max'].append(attn_output_store[layer_id])

    for handle in hooks:
        handle.remove()
    for handle in ratio_hooks:
        handle.remove()

    print("\nComputing statistics...")
    results = {}
    for layer_id in range(n_layers):
        mlp_vals  = layer_stats[layer_id]['mlp_max']
        attn_vals = layer_stats[layer_id]['attn_max']
        mlp_mean  = float(np.mean(mlp_vals))  if mlp_vals  else 0.0
        attn_mean = float(np.mean(attn_vals)) if attn_vals else 0.0

        results[layer_id] = {
            'top1_mean':    np.mean(layer_stats[layer_id]['top1']),
            'top1_std':     np.std(layer_stats[layer_id]['top1']),
            'top2_mean':    np.mean(layer_stats[layer_id]['top2']),
            'top3_mean':    np.mean(layer_stats[layer_id]['top3']),
            'median_mean':  np.mean(layer_stats[layer_id]['median']),
            'ma_dim0_mean': np.mean(layer_stats[layer_id]['ma_dim0'])
                            if layer_stats[layer_id]['ma_dim0'] else 0,
            'ma_dim1_mean': np.mean(layer_stats[layer_id]['ma_dim1'])
                            if layer_stats[layer_id]['ma_dim1'] else 0,
            'ma_dim0_max':  np.max(layer_stats[layer_id]['ma_dim0'])
                            if layer_stats[layer_id]['ma_dim0'] else 0,
            'ma_dim1_max':  np.max(layer_stats[layer_id]['ma_dim1'])
                            if layer_stats[layer_id]['ma_dim1'] else 0,
            'mlp_output_mean':  mlp_mean,
            'attn_output_mean': attn_mean,
            'mlp_attn_ratio':   mlp_mean / attn_mean if attn_mean > 0 else 0,
        }

        key_layers = sorted(set([0, n_layers // 6, n_layers // 3, n_layers - 2, n_layers - 1]))
        if layer_id in key_layers:
            ratio_str = (
                f", MLP/Attn={results[layer_id]['mlp_attn_ratio']:.1f}x"
                if results[layer_id]['mlp_attn_ratio'] > 0 else ""
            )
            print(f"\nLayer {layer_id}:")
            print(f"  Top1: {results[layer_id]['top1_mean']:.2f} "
                  f"+/- {results[layer_id]['top1_std']:.2f}{ratio_str}")

    return results, layer_stats


def generate_visualizations(baseline_results, disabled_results,
                            baseline_stats, disabled_stats, savedir):
    """Generate comparison plots."""
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)

    n_layers = len(baseline_results)
    comparison_dir = os.path.join(savedir, 'comparison')
    os.makedirs(comparison_dir, exist_ok=True)

    layers = list(range(n_layers))
    baseline_top1 = [baseline_results[i]['top1_mean'] for i in layers]
    disabled_top1 = [disabled_results[i]['top1_mean'] for i in layers]

    fig, axes = plt.subplots(2, 2, figsize=(20, 16))

    ax = axes[0, 0]
    x = np.arange(n_layers)
    w = 0.35
    ax.bar(x - w/2, baseline_top1, w, label='Baseline', alpha=0.8, color='#2E86AB')
    ax.bar(x + w/2, disabled_top1, w, label='All MLP Disabled', alpha=0.8, color='#F18F01')
    ax.set_xlabel('Layer', fontsize=12, fontweight='bold')
    ax.set_ylabel('Top-1 Activation', fontsize=12, fontweight='bold')
    ax.set_title('Top-1 Activation: Baseline vs All MLP Disabled',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    diff = np.array(baseline_top1) - np.array(disabled_top1)
    colors = ['red' if d > 0 else 'green' for d in diff]
    ax.bar(layers, diff, color=colors, alpha=0.7)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax.set_xlabel('Layer', fontsize=12, fontweight='bold')
    ax.set_ylabel('Difference (Baseline - Disabled)', fontsize=12, fontweight='bold')
    ax.set_title('Absolute Difference', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    bl_ma1 = [baseline_results[i]['ma_dim1_mean'] for i in layers]
    di_ma1 = [disabled_results[i]['ma_dim1_mean'] for i in layers]
    ax.plot(layers, bl_ma1, 'o-', lw=3, ms=8, label='Baseline', color='#2E86AB')
    ax.plot(layers, di_ma1, 's-', lw=3, ms=8, label='All MLP Disabled', color='#F18F01')
    ax.set_xlabel('Layer', fontsize=12, fontweight='bold')
    ax.set_ylabel('MA Primary Dimension', fontsize=12, fontweight='bold')
    ax.set_title('MA Primary Dimension', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(layers)

    ax = axes[1, 1]
    bl_ma0 = [baseline_results[i]['ma_dim0_mean'] for i in layers]
    di_ma0 = [disabled_results[i]['ma_dim0_mean'] for i in layers]
    ax.plot(layers, bl_ma0, 'o-', lw=3, ms=8, label='Baseline', color='#2E86AB')
    ax.plot(layers, di_ma0, 's-', lw=3, ms=8, label='All MLP Disabled', color='#F18F01')
    ax.set_xlabel('Layer', fontsize=12, fontweight='bold')
    ax.set_ylabel('MA Secondary Dimension', fontsize=12, fontweight='bold')
    ax.set_title('MA Secondary Dimension', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(layers)

    plt.tight_layout()
    plt.savefig(os.path.join(comparison_dir, 'rq2a_top1_comparison.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Generated: rq2a_top1_comparison.png")

    # Percentage-change heatmap.
    fig, ax = plt.subplots(figsize=(16, 6))
    metrics = ['top1_mean', 'top2_mean', 'top3_mean', 'median_mean',
               'ma_dim0_mean', 'ma_dim1_mean']
    metric_labels = ['Top 1', 'Top 2', 'Top 3', 'Median', 'MA Dim 0', 'MA Dim 1']
    change_matrix = np.zeros((len(metrics), n_layers))
    for i, metric in enumerate(metrics):
        for lid in range(n_layers):
            bv = baseline_results[lid][metric]
            dv = disabled_results[lid][metric]
            change_matrix[i, lid] = 100 * (dv - bv) / bv if bv > 0 else 0
    sns.heatmap(change_matrix, annot=True, fmt='.1f', cmap='RdYlGn_r', center=0,
                xticklabels=layers, yticklabels=metric_labels,
                cbar_kws={'label': 'Percentage Change (%)'}, ax=ax)
    ax.set_xlabel('Layer', fontsize=12, fontweight='bold')
    ax.set_title('Percentage Change: (All MLP Disabled - Baseline) / Baseline x 100%',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(comparison_dir, 'rq2a_percentage_change_heatmap.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("Generated: rq2a_percentage_change_heatmap.png")

    print("\nAll visualizations generated.")


def generate_summary_report(baseline_results, disabled_results, savedir):
    """Write a text summary report."""
    n_layers = len(baseline_results)
    top1_base_peak = max(baseline_results[i]['top1_mean'] for i in range(n_layers))
    top1_dis_peak  = max(disabled_results[i]['top1_mean'] for i in range(n_layers))
    delta = (
        100 * (top1_dis_peak - top1_base_peak) / top1_base_peak
        if top1_base_peak > 0 else 0
    )
    retain_pct = top1_dis_peak / top1_base_peak * 100 if top1_base_peak > 0 else 0

    lines = [
        "=" * 80,
        "RQ2a: MLP FEASIBILITY TEST - SUMMARY REPORT",
        "=" * 80,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"Baseline peak Top-1: {top1_base_peak:.2f}",
        f"All-MLP-disabled peak Top-1: {top1_dis_peak:.2f}",
        f"Delta: {delta:+.1f}%",
        f"Retain%: {retain_pct:.1f}%  (PASS criterion: <= 10%)",
        "",
        "LAYER-WISE BREAKDOWN",
        f"{'Layer':<7} {'Base Top1':<15} {'Dis Top1':<15} {'Delta%':<12}",
        "-" * 55,
    ]
    for lid in range(n_layers):
        bv = baseline_results[lid]['top1_mean']
        dv = disabled_results[lid]['top1_mean']
        pct = 100 * (dv - bv) / bv if bv > 0 else 0
        lines.append(f"{lid:<7} {bv:<15.2f} {dv:<15.2f} {pct:<12.2f}%")
    lines.append("=" * 80)

    report_text = '\n'.join(lines)
    report_path = os.path.join(savedir, 'comparison', 'RQ2A_SUMMARY.txt')
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w') as f:
        f.write(report_text)
    print(report_text)
    print(f"\nReport saved to: {report_path}")


def main():
    parser = argparse.ArgumentParser(
        description='RQ2a: Test if MLP layers generate massive activations'
    )
    parser.add_argument('--model', type=str, default='gpt2')
    parser.add_argument('--access_token', type=str, default='',
                        help='HuggingFace access token (optional)')
    parser.add_argument('--dataset', type=str, default='wikitext',
                        choices=['wikitext', 'c4', 'RedPajama'])
    parser.add_argument('--nsamples', type=int, default=30)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--savedir', type=str, default='results/rq2a_mlp_all/')

    args = parser.parse_args()

    os.makedirs(args.savedir, exist_ok=True)
    os.makedirs(os.path.join(args.savedir, 'baseline'), exist_ok=True)
    os.makedirs(os.path.join(args.savedir, 'all_mlp_disabled'), exist_ok=True)
    os.makedirs(os.path.join(args.savedir, 'comparison'), exist_ok=True)

    print("\n" + "=" * 80)
    print("RQ2a: MLP FEASIBILITY TEST")
    print("=" * 80)

    print("\n[Phase 1] Running baseline...")
    baseline_results, baseline_stats = run_experiment(args, mode='baseline')
    with open(os.path.join(args.savedir, 'baseline', 'results.json'), 'w') as f:
        json.dump(
            {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                 for kk, vv in v.items()}
             for k, v in baseline_results.items()},
            f, indent=2
        )

    print("\n[Phase 2] Running all-MLP-disabled...")
    disabled_results, disabled_stats = run_experiment(args, mode='all_mlp_disabled')
    with open(os.path.join(args.savedir, 'all_mlp_disabled', 'results.json'), 'w') as f:
        json.dump(
            {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                 for kk, vv in v.items()}
             for k, v in disabled_results.items()},
            f, indent=2
        )

    print("\n[Phase 3] Generating visualizations...")
    generate_visualizations(baseline_results, disabled_results,
                            baseline_stats, disabled_stats, args.savedir)

    print("\n[Phase 4] Generating summary report...")
    generate_summary_report(baseline_results, disabled_results, args.savedir)

    print("\n" + "=" * 80)
    print("RQ2a COMPLETE")
    print("=" * 80)
    print(f"\nResults saved to: {args.savedir}")


if __name__ == '__main__':
    main()
