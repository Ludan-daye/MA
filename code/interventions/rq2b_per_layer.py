#!/usr/bin/env python3
"""
RQ2b: MLP Layer-wise Ablation - Which individual MLP layer contributes most to MAs?

Method:
  1. Baseline:  all MLP layers active; record per-layer hidden-state max activation.
  2. For each layer L: disable *only* layer L's MLP and measure the same statistics.
  3. The layer whose removal causes the largest activation drop is the critical layer.

Output directory layout:
  <savedir>/
    baseline.json
    layer_0_disabled.json
    layer_1_disabled.json
    ...
    summary.json
"""

import os
import sys
import argparse
import torch
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor
import gc

# code/interventions/ -> code/  (code/lib/ lives there)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)

# Clear proxy environment variables that can interfere with model downloads.
for _key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
    os.environ.pop(_key, None)

import lib


class MLPLayerDisableHook:
    """Hook that zeros out the MLP output for a single specified layer."""

    def __init__(self, target_layer_id):
        self.target_layer_id = target_layer_id

    def __call__(self, module, input, output):
        return torch.zeros_like(output)


def get_mlp_modules(model_name, layer):
    """Return the list of MLP sub-modules to hook for a given layer.

    OPT uses separate fc1/fc2; all other architectures use a unified .mlp block.
    """
    if 'opt' in model_name.lower():
        return [layer.fc1, layer.fc2]
    return [layer.mlp]


def run_single_layer_experiment(args, disabled_layer_id=None):
    """
    Forward pass with one MLP layer optionally disabled.

    Args:
        disabled_layer_id: Layer index whose MLP is zeroed. None = baseline.

    Returns:
        Dict mapping str(layer_id) -> {'mean', 'max', 'min', 'std', 'n_samples'}.
    """
    gc.collect()
    torch.cuda.empty_cache()

    model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
    model.eval()
    n_layers = len(layers)

    hooks = []
    if disabled_layer_id is not None:
        target_layer = layers[disabled_layer_id]
        mlp_modules = get_mlp_modules(args.model, target_layer)
        hook = MLPLayerDisableHook(disabled_layer_id)
        for mlp_mod in mlp_modules:
            handle = mlp_mod.register_forward_hook(hook)
            hooks.append(handle)

    # Keep data on CPU; move to device per sample to reduce peak VRAM.
    print("Loading data to CPU...")
    testseq_list = lib.get_data(
        tokenizer=tokenizer, nsamples=args.nsamples, seqlen=seq_len, device='cpu'
    )

    gc.collect()
    torch.cuda.empty_cache()

    # Abort early if reserved VRAM exceeds 70 GB (large-model safety net).
    VRAM_THRESHOLD_BYTES = 70 * 1024 * 1024 * 1024

    layer_activations = {i: [] for i in range(n_layers)}
    failed_samples = 0

    with torch.no_grad():
        for idx, testseq in enumerate(
            tqdm(testseq_list, desc=f"Layer {disabled_layer_id if disabled_layer_id is not None else 'baseline'}")
        ):
            if torch.cuda.is_available():
                if torch.cuda.memory_reserved(device) > VRAM_THRESHOLD_BYTES:
                    print(f"\nVRAM usage high "
                          f"({torch.cuda.memory_reserved(device)/1e9:.1f} GB), clearing cache...")
                    gc.collect()
                    torch.cuda.empty_cache()

            try:
                testseq = testseq.to(device)
                outputs = model(testseq, output_hidden_states=True)
                hidden_states = outputs.hidden_states

                for layer_id in range(n_layers):
                    # hidden_states[0] is the embedding output;
                    # hidden_states[layer_id + 1] is after transformer layer layer_id.
                    hidden = hidden_states[layer_id + 1]
                    max_activation = hidden.abs().max().item()
                    layer_activations[layer_id].append(max_activation)

                del outputs, hidden_states, testseq
                gc.collect()
                torch.cuda.empty_cache()

            except Exception as e:
                failed_samples += 1
                print(f"\nSample {idx} failed: {str(e)[:100]}")
                if 'testseq' in dir():
                    del testseq
                gc.collect()
                torch.cuda.empty_cache()
                continue

    for handle in hooks:
        handle.remove()

    if failed_samples > 0:
        print(f"{failed_samples}/{len(testseq_list)} samples failed and were skipped.")

    results = {}
    for layer_id in range(n_layers):
        activations = layer_activations[layer_id]
        if len(activations) == 0:
            raise RuntimeError(f"Layer {layer_id} has no valid samples!")
        results[layer_id] = {
            'mean':      float(np.mean(activations)),
            'max':       float(np.max(activations)),
            'min':       float(np.min(activations)),
            'std':       float(np.std(activations)),
            'n_samples': len(activations),
        }

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    return results


def run_experiment_wrapper(args_tuple):
    """Wrapper for ProcessPoolExecutor: unpacks (args, layer_id)."""
    args, layer_id = args_tuple
    try:
        results = run_single_layer_experiment(args, layer_id)
        return (layer_id, results, None)
    except Exception as e:
        return (layer_id, None, str(e))


def generate_summary_report(savedir, baseline_results, n_layers, model_name):
    """Aggregate per-layer ablation files into summary.json and print rankings."""

    summary = {
        'model': model_name,
        'baseline': {},
        'ablation': {},
        'contribution': {},
    }

    # Baseline per-layer max.
    for layer_id in range(n_layers):
        if str(layer_id) in baseline_results:
            summary['baseline'][layer_id] = baseline_results[str(layer_id)]['max']

    # Per-layer ablation results.
    for layer_id in range(n_layers):
        layer_file = os.path.join(savedir, f'layer_{layer_id}_disabled.json')
        if os.path.exists(layer_file):
            with open(layer_file) as f:
                data = json.load(f)
            max_layer_result = max(
                data['results'].items(), key=lambda x: x[1]['max']
            )
            summary['ablation'][layer_id] = max_layer_result[1]['max']

    # Contribution = baseline_max - ablated_max.
    for layer_id in range(n_layers):
        if layer_id in summary['baseline'] and layer_id in summary['ablation']:
            summary['contribution'][layer_id] = (
                summary['baseline'][layer_id] - summary['ablation'][layer_id]
            )

    summary_file = os.path.join(savedir, 'summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    if summary['contribution']:
        top_layer = max(summary['contribution'].items(), key=lambda x: x[1])
        top5 = sorted(summary['contribution'].items(), key=lambda x: x[1], reverse=True)[:5]

        print(f"\n{'='*60}")
        print("MLP LAYER CONTRIBUTION SUMMARY")
        print(f"{'='*60}")
        print(f"Critical layer: Layer {top_layer[0]}")
        print(f"  Activation drop when disabled: {top_layer[1]:.2f}")
        print(f"  Baseline activation:           "
              f"{summary['baseline'][top_layer[0]]:.2f}")
        print(f"  After disabling:               "
              f"{summary['ablation'][top_layer[0]]:.2f}")
        print("\nTop 5 contributing layers:")
        for rank, (lid, contrib) in enumerate(top5, 1):
            print(f"  {rank}. Layer {lid}: drop = {contrib:.2f}")

    print(f"\nSummary saved to: {summary_file}")


def main():
    parser = argparse.ArgumentParser(
        description='RQ2b: MLP layer-wise ablation to identify critical layers'
    )
    parser.add_argument('--model', type=str, required=True,
                        help='Model name (e.g. bloom_7b1, gpt2, llama2_13b)')
    parser.add_argument('--nsamples', type=int, default=10,
                        help='Number of test sequences')
    parser.add_argument('--savedir', type=str, default=None,
                        help='Output directory (default: results/models/<model>/rq2b_per_layer)')
    parser.add_argument('--n_jobs', type=int, default=1,
                        help='Parallel processes (caution: multiplies GPU memory usage)')
    parser.add_argument('--start_layer', type=int, default=0,
                        help='Resume from this layer index')

    args = parser.parse_args()

    if args.savedir is None:
        args.savedir = f'results/models/{args.model}/rq2b_per_layer'
    os.makedirs(args.savedir, exist_ok=True)

    print("=" * 80)
    print("RQ2b: MLP LAYER-WISE ABLATION")
    print("=" * 80)
    print(f"Model:       {args.model}")
    print(f"Samples:     {args.nsamples}")
    print(f"Parallel:    {args.n_jobs}")
    print(f"Save dir:    {args.savedir}")
    print("=" * 80)

    # Discover number of layers by loading model once.
    print("\nLoading model to discover layer count...")
    import argparse as _ap
    temp_args = _ap.Namespace(**vars(args))
    model, _, _, layers_ref, _, _ = lib.load_llm(temp_args)
    n_layers = len(layers_ref)
    print(f"Model has {n_layers} layers.")
    del model
    torch.cuda.empty_cache()

    # Step 1: Baseline.
    baseline_file = os.path.join(args.savedir, 'baseline.json')
    if os.path.exists(baseline_file):
        print(f"\nBaseline already exists; skipping.")
        with open(baseline_file) as f:
            baseline_results = json.load(f)
    else:
        print("\n[Step 1] Running baseline (all MLPs active)...")
        gc.collect()
        torch.cuda.empty_cache()
        baseline_results = run_single_layer_experiment(args, disabled_layer_id=None)
        with open(baseline_file, 'w') as f:
            json.dump({
                'experiment': 'rq2b_mlp_layer_ablation_baseline',
                'model': args.model,
                'date': datetime.now().isoformat(),
                'n_samples': args.nsamples,
                'results': baseline_results,
            }, f, indent=2)
        print(f"Baseline saved to: {baseline_file}")

    # Step 2: Layer-wise ablation.
    print(f"\n[Step 2] Layer-wise MLP ablation ({n_layers} experiments)...")

    completed_layers = [
        layer_id for layer_id in range(n_layers)
        if os.path.exists(os.path.join(args.savedir, f'layer_{layer_id}_disabled.json'))
    ]
    if completed_layers:
        print(f"Already completed: {len(completed_layers)} layers.")

    pending_layers = [
        i for i in range(args.start_layer, n_layers)
        if i not in completed_layers
    ]

    if not pending_layers:
        print("All layers already completed.")
    else:
        print(f"Remaining: {len(pending_layers)} layers.")

        if args.n_jobs > 1:
            print(f"\nUsing {args.n_jobs} parallel workers.")
            print("Warning: parallel execution multiplies GPU memory usage.")
            tasks = [(args, lid) for lid in pending_layers]
            with ProcessPoolExecutor(max_workers=args.n_jobs) as executor:
                for lid, results, error in executor.map(run_experiment_wrapper, tasks):
                    if error:
                        print(f"Layer {lid} FAILED: {error}")
                        continue
                    layer_file = os.path.join(args.savedir,
                                              f'layer_{lid}_disabled.json')
                    with open(layer_file, 'w') as f:
                        json.dump({
                            'experiment': 'rq2b_mlp_layer_ablation',
                            'model': args.model,
                            'disabled_layer': lid,
                            'date': datetime.now().isoformat(),
                            'n_samples': args.nsamples,
                            'results': results,
                        }, f, indent=2)
                    print(f"Layer {lid} saved.")
        else:
            for lid in tqdm(pending_layers, desc="Layer-wise ablation"):
                layer_file = os.path.join(args.savedir, f'layer_{lid}_disabled.json')
                print(f"\n{'─'*60}")
                print(f"Disabling Layer {lid}")

                gc.collect()
                torch.cuda.empty_cache()

                results = run_single_layer_experiment(args, disabled_layer_id=lid)

                with open(layer_file, 'w') as f:
                    json.dump({
                        'experiment': 'rq2b_mlp_layer_ablation',
                        'model': args.model,
                        'disabled_layer': lid,
                        'date': datetime.now().isoformat(),
                        'n_samples': args.nsamples,
                        'results': results,
                    }, f, indent=2)

                done = len(completed_layers) + (pending_layers.index(lid) + 1)
                print(f"Layer {lid} done. Progress: {done}/{n_layers} "
                      f"({done/n_layers*100:.1f}%)")

    # Step 3: Aggregate summary.
    print("\n[Step 3] Generating summary report...")
    generate_summary_report(args.savedir, baseline_results, n_layers, args.model)

    print("\n" + "=" * 80)
    print("RQ2b COMPLETE")
    print(f"Results saved to: {args.savedir}")
    print("=" * 80)


if __name__ == '__main__':
    main()
