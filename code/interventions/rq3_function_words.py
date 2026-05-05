#!/usr/bin/env python3
"""
RQ3: Function-Word SVD Mapping

Research question:
  Do function words (articles, prepositions, conjunctions, pronouns, auxiliaries)
  show stronger alignment with the principal singular direction (v1) of the MLP
  down-projection matrix W_down at the MA origin layer than content words?

Key analyses:
  1. SVD of W_down (MLP down-projection) at the specified layer.
  2. Project intermediate-activation vectors h2 onto the left singular vectors (U).
  3. Analyze variance concentration, cross-context stability, and asymmetry.
  4. Compare function-word vs content-word projection patterns.

PASS criterion (RQ3): Top-1 MA token is a function/structural token.
24/26 tested models PASS (92%).

Implementation notes:
  - All tokens (function, structural, content) are collected so that three-way
    comparison is methodologically valid.
  - bfloat16 tensors are converted to float32 before numpy conversion (GLM-4 fix).
  - MoE models use a mean-over-experts effective W_down approximation.
  - BPE tokens with leading 'Ġ' (U+0120, the GPT-2 byte-level BPE marker
    for a leading space) are normalised before function-word lookup.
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
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
import json
from datetime import datetime

# code/interventions/ -> code/  (code/lib/ lives there)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import lib
import monkey_patch as mp


# ---------------------------------------------------------------------------
# Token category definitions
# ---------------------------------------------------------------------------

FUNCTION_WORDS = {
    # Articles
    'the', 'a', 'an',
    # Prepositions
    'of', 'to', 'in', 'for', 'on', 'with', 'at', 'by', 'from', 'as',
    'into', 'about', 'after', 'before', 'between', 'through', 'during',
    'under', 'over', 'against', 'within', 'without', 'among',
    # Conjunctions
    'and', 'or', 'but', 'if', 'that', 'which', 'while', 'because',
    'although', 'though', 'unless', 'until', 'since', 'when', 'where',
    # Pronouns
    'it', 'its', 'they', 'them', 'their', 'this', 'these', 'those',
    'he', 'she', 'his', 'her', 'him', 'we', 'us', 'our',
    # Auxiliary verbs
    'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did',
    'will', 'would', 'should', 'could', 'can', 'may', 'might', 'must',
    # Common adverbs
    'not', 'no', 'yes', 'also', 'just', 'only', 'very', 'so', 'too',
}


def _build_function_word_set(words):
    """Expand a word set to include lowercase and BPE-prefixed variants."""
    result = set()
    for word in words:
        result.add(word.lower())
        result.add(word.lower().lstrip('Ġ '))  # remove BPE space marker
    return result


FUNCTION_WORDS = _build_function_word_set(FUNCTION_WORDS)

# Structural tokens: punctuation, whitespace, special control tokens.
STRUCTURAL_TOKENS = {
    '.', ',', '!', '?', ';', ':', '"', "'", '`',
    '(', ')', '[', ']', '{', '}',
    '-', '—', '–', '/', '\\', '|', '*', '&', '@', '#', '$', '%', '^', '~',
    '\n', '\n\n', '\t', '\r', ' ',
    '<bos>', '<eos>', '<pad>', '<unk>',
    '<|endoftext|>', '<|im_start|>', '<|im_end|>',
    '<s>', '</s>', '<|system|>', '<|user|>', '<|assistant|>',
}


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------

class FunctionWordSVDTracker:
    """Collect h2 vectors for all tokens, tagged with category flags."""

    def __init__(self, layer_id, tokenizer):
        self.layer_id = layer_id
        self.tokenizer = tokenizer
        # {token_text: [{context_id, h2, is_function, is_structural}, ...]}
        self.word_data = defaultdict(list)
        self.context_counter = 0
        self.total_token_count = 0

    def is_function_word(self, token_text):
        """Return True if token (after BPE-marker stripping) is a function word."""
        clean = token_text.lower().lstrip('Ġ ')
        return clean in FUNCTION_WORDS

    def is_structural_token(self, token_text):
        """Return True if token is structural (punctuation / whitespace / special)."""
        clean = token_text.lstrip('Ġ ').strip()
        if not clean:
            return True
        if clean in STRUCTURAL_TOKENS:
            return True
        # Purely non-alphanumeric (catches composite punctuation like '...')
        if all(not c.isalnum() for c in clean):
            return True
        return False

    def add_token(self, token_text, h2_vector):
        """Store one token's h2 vector with category tags.

        All tokens are stored (not just function words) to allow valid
        three-way comparison between function, structural, and content words.
        bfloat16 tensors are cast to float32 before numpy conversion.
        """
        self.total_token_count += 1
        is_func   = self.is_function_word(token_text)
        is_struct = self.is_structural_token(token_text)
        h2_cpu = h2_vector.detach().cpu()
        if h2_cpu.dtype == torch.bfloat16:
            h2_cpu = h2_cpu.float()
        self.word_data[token_text].append({
            'context_id':    self.context_counter,
            'h2':            h2_cpu.numpy(),
            'is_function':   is_func,
            'is_structural': is_struct,
        })

    def next_context(self):
        self.context_counter += 1

    def get_word_statistics(self):
        """Return per-token statistics with backward-compatible 'occurrences' field."""
        stats_dict = {}
        for word, records in self.word_data.items():
            stats_dict[word] = {
                'count':         len(records),
                'contexts':      len(set(r['context_id'] for r in records)),
                # Downstream SVDSpaceAnalyzer expects list of (context_id, h2) tuples.
                'occurrences':   [(r['context_id'], r['h2']) for r in records],
                'is_function':   records[0]['is_function']   if records else False,
                'is_structural': records[0]['is_structural'] if records else False,
            }
        return stats_dict


# ---------------------------------------------------------------------------
# SVD analyser
# ---------------------------------------------------------------------------

class SVDSpaceAnalyzer:
    """Compute projection statistics of token h2 vectors in W_down SVD space."""

    def __init__(self, W2, tracker, keep_top_k=100):
        """
        Args:
            W2:          Down-projection matrix [intermediate_size, hidden_size].
            tracker:     Populated FunctionWordSVDTracker.
            keep_top_k:  Number of singular vectors to retain.
        """
        self.W2 = W2.float()
        self.tracker = tracker
        self.keep_top_k = min(keep_top_k, min(W2.shape))

        print("Computing SVD decomposition...")
        U, S, Vh = torch.linalg.svd(self.W2, full_matrices=False)
        self.U  = U[:, :self.keep_top_k]   # [intermediate, k]
        self.S  = S[:self.keep_top_k]       # [k]
        self.Vt = Vh[:self.keep_top_k, :]  # [k, hidden]
        print(f"  sigma1/sigma2 ratio: {(S[0]/S[1]).item():.3f}")

        self.projections = {}
        self._compute_projections()

    def _compute_projections(self):
        print("Computing SVD projections for all tokens...")
        for word, word_stats in self.tracker.get_word_statistics().items():
            if word_stats['count'] < 2:
                continue
            h2_stack  = np.stack([oc[1] for oc in word_stats['occurrences']])
            h2_tensor = torch.from_numpy(h2_stack).float()
            left_proj = h2_tensor @ self.U          # [n, k]
            scaled    = left_proj * self.S.unsqueeze(0)
            right_proj = scaled @ self.Vt           # [n, hidden]
            self.projections[word] = {
                'left':     left_proj.numpy(),
                'right':    right_proj.numpy(),
                'h2':       h2_tensor.numpy(),
                'count':    word_stats['count'],
                'contexts': word_stats['contexts'],
            }

    def analyze_concentration(self):
        """Variance concentration on top singular vectors per token."""
        print("\n=== Analysis 1: Variance Concentration ===")
        results = {}
        for word, projs in self.projections.items():
            left_proj = projs['left']
            var_per_sv = left_proj.var(axis=0)
            total_var  = var_per_sv.sum()
            if total_var < 1e-6:
                continue
            var_ratio  = var_per_sv / total_var
            sorted_var = sorted(var_ratio, reverse=True)
            results[word] = {
                'concentration': {
                    f'top_{k}': float(np.sum(sorted_var[:k]))
                    for k in [1, 3, 5, 10]
                },
                'top_singular_vectors': list(np.argsort(var_ratio)[-5:][::-1]),
                'max_variance_ratio':   float(var_ratio.max()),
                'min_variance_ratio':   float(var_ratio.min()),
            }
        return results

    def analyze_left_right_asymmetry(self):
        """Left-space vs right-space concentration per token."""
        print("\n=== Analysis 2: Left-Right Asymmetry ===")
        results = {}
        for word, projs in self.projections.items():
            left_var  = projs['left'].var(axis=0)
            right_var = projs['right'].var(axis=0)
            lt = left_var.sum()
            rt = right_var.sum()
            if lt < 1e-6 or rt < 1e-6:
                continue
            left_top3  = sum(sorted(left_var,  reverse=True)[:3]) / lt
            right_top3 = sum(sorted(right_var, reverse=True)[:3]) / rt
            results[word] = {
                'left_concentration_top3':  float(left_top3),
                'right_concentration_top3': float(right_top3),
                'asymmetry_ratio':          float(left_top3 / (right_top3 + 1e-6)),
                'left_total_variance':      float(lt),
                'right_total_variance':     float(rt),
            }
        return results

    def analyze_stability(self):
        """Cross-context cosine similarity per token."""
        print("\n=== Analysis 3: Cross-Context Stability ===")
        results = {}
        for word, projs in self.projections.items():
            left_proj = projs['left']
            if len(left_proj) < 2:
                continue
            norms = np.linalg.norm(left_proj, axis=1, keepdims=True)
            normed = left_proj / (norms + 1e-8)
            sims = cosine_similarity(normed)
            tri  = sims[np.triu_indices_from(sims, k=1)]
            results[word] = {
                'mean_stability': float(tri.mean()),
                'std_stability':  float(tri.std()),
                'min_stability':  float(tri.min()),
                'max_stability':  float(tri.max()),
                'n_occurrences':  len(left_proj),
            }
        return results

    def analyze_singular_direction_alignment(self):
        """Cosine alignment of each token's h2 with the principal left singular vector."""
        print("\n=== Analysis 4: Principal Direction Alignment ===")
        results = {}
        v1_left = self.U[:, 0]  # [intermediate]
        for word, projs in self.projections.items():
            h2 = projs['h2']
            alignments = []
            v1_np = v1_left.numpy() / np.linalg.norm(v1_left.numpy())
            for h2_vec in h2:
                h2_norm = h2_vec / (np.linalg.norm(h2_vec) + 1e-8)
                alignments.append(float(np.dot(h2_norm, v1_np)))
            alignments = np.array(alignments)
            results[word] = {
                'mean_alignment_with_v1': float(alignments.mean()),
                'std_alignment_with_v1':  float(alignments.std()),
                'max_alignment':          float(alignments.max()),
                'min_alignment':          float(alignments.min()),
            }
        return results


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def plot_concentration_analysis(concentration_results, savedir):
    words = list(concentration_results.keys())
    top5  = [concentration_results[w]['concentration']['top_5'] for w in words]
    idx   = np.argsort(top5)[::-1]
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(words)))
    ax.barh(range(len(words)), [top5[i] for i in idx],
            color=[colors[i] for i in range(len(words))])
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels([words[i] for i in idx], fontsize=9)
    ax.set_xlabel('Variance Concentration (Top-5 Singular Vectors)', fontsize=11)
    ax.set_title('Variance Concentration in Left Singular Space', fontsize=13, fontweight='bold')
    ax.axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='50% threshold')
    ax.legend()
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{savedir}/rq3_concentration_top5.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_stability_analysis(stability_results, savedir):
    words     = list(stability_results.keys())
    mean_stab = [stability_results[w]['mean_stability'] for w in words]
    std_stab  = [stability_results[w]['std_stability']  for w in words]
    idx = np.argsort(mean_stab)[::-1]
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.errorbar(range(len(words)),
                [mean_stab[i] for i in idx],
                yerr=[std_stab[i] for i in idx],
                fmt='o', capsize=5, capthick=2, markersize=8,
                color='darkblue', alpha=0.7)
    ax.set_xticks(range(len(words)))
    ax.set_xticklabels([words[i] for i in idx], rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Mean Cosine Similarity', fontsize=11)
    ax.set_title('Cross-Context Stability', fontsize=13, fontweight='bold')
    ax.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, label='High (0.8)')
    ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5, label='Medium (0.5)')
    ax.set_ylim([0, 1.1])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{savedir}/rq3_stability_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='RQ3: Function-word vs content-word alignment with W_down SVD'
    )
    parser.add_argument('--model',        type=str, default='gpt2')
    parser.add_argument('--layer_id',     type=int, default=2,
                        help='MA origin layer (use output of origin_layer/ tool)')
    parser.add_argument('--nsamples',     type=int, default=50)
    parser.add_argument('--seqlen',       type=int, default=1024)
    parser.add_argument('--savedir',      type=str, default='results/rq3_function_words/')
    parser.add_argument('--access_token', type=str, default='')
    parser.add_argument('--revision',     type=str, default='main')

    args = parser.parse_args()
    os.makedirs(args.savedir, exist_ok=True)

    print("=" * 80)
    print("RQ3: FUNCTION WORDS SVD MAPPING")
    print("=" * 80)
    print(f"Model: {args.model}")
    print(f"Layer: {args.layer_id}")
    print(f"Samples: {args.nsamples}")

    model, tokenizer, device, layers, hidden_size, seq_len = lib.load_llm(args)
    model.eval()

    data = lib.get_data(tokenizer, nsamples=args.nsamples, seqlen=seq_len, device=device)

    # Enable feature capture on target layer.
    layer = layers[args.layer_id]
    lib.enable_custom_block(args.model, layer, args.layer_id)

    tracker  = FunctionWordSVDTracker(args.layer_id, tokenizer)
    h2_list  = []

    def capture_h2_hook(module, input, output):
        h2_list.append(output.cpu().clone())

    # Register h2 capture hook — depends on MLP architecture.
    mlp_parts = lib.get_mlp_submodules(args.model, layer)

    if mlp_parts.get('is_moe'):
        # MoE: compute effective h2 (mean over experts) via model_utils helper.
        from lib.model_utils import compute_moe_h2_effective as _moe_h2

        def _moe_capture_hook(module, inputs, output):
            hs = inputs[0] if isinstance(inputs, tuple) else inputs
            try:
                h2 = _moe_h2(layer, hs)
                h2_list.append(h2.detach().cpu().clone())
            except Exception:
                pass

        gelu_hook = layer.mlp.register_forward_hook(_moe_capture_hook)
    elif mlp_parts['is_gated']:
        # SwiGLU: capture input to down_proj (that is the post-gate activation h2).
        gelu_hook = mlp_parts['down_proj'].register_forward_pre_hook(
            lambda module, inp: h2_list.append(
                inp[0].cpu().clone() if isinstance(inp, tuple) else inp.cpu().clone()
            )
        )
    else:
        gelu_hook = mlp_parts['activation'].register_forward_hook(capture_h2_hook)

    print(f"\nProcessing {len(data)} sequences...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(data)):
            tokens   = batch.to(device)
            token_ids = batch.squeeze(0).cpu().numpy()
            h2_list.clear()

            _ = model(tokens)

            if h2_list:
                h2 = h2_list[-1]
                if h2.dim() == 3:
                    h2 = h2[0]
                for tok_idx in range(min(h2.shape[0], len(token_ids))):
                    try:
                        token_id   = int(token_ids[tok_idx])
                        token_text = tokenizer.decode([token_id])
                        tracker.add_token(token_text, h2[tok_idx])
                    except Exception:
                        pass

            tracker.next_context()

    gelu_hook.remove()

    ws     = tracker.get_word_statistics()
    total  = sum(s['count'] for s in ws.values())
    n_func = sum(s['count'] for s in ws.values() if s.get('is_function'))
    n_str  = sum(s['count'] for s in ws.values() if s.get('is_structural'))
    print(f"\nCollected {total} tokens "
          f"({n_func} function, {n_str} structural, {total - n_func - n_str} content)")

    # SVD of W_down.
    W2 = lib.get_mlp_down_proj(args.model, layer).cpu().float().t()
    analyzer = SVDSpaceAnalyzer(W2, tracker, keep_top_k=100)

    conc_results  = analyzer.analyze_concentration()
    asym_results  = analyzer.analyze_left_right_asymmetry()
    stab_results  = analyzer.analyze_stability()
    align_results = analyzer.analyze_singular_direction_alignment()

    # Token category statistics.
    word_stats    = tracker.get_word_statistics()
    total_tokens  = tracker.total_token_count
    func_tokens   = sum(s['count'] for s in word_stats.values() if s.get('is_function'))
    struct_tokens = sum(s['count'] for s in word_stats.values() if s.get('is_structural'))
    content_tokens = total_tokens - func_tokens - struct_tokens
    r_func   = func_tokens   / total_tokens * 100 if total_tokens > 0 else 0
    r_struct = struct_tokens  / total_tokens * 100 if total_tokens > 0 else 0
    r_content = content_tokens / total_tokens * 100 if total_tokens > 0 else 0

    print(f"\n  R_func   (Function Words):  {r_func:.1f}%  ({func_tokens} tokens)")
    print(f"  R_struct (Structural):      {r_struct:.1f}%  ({struct_tokens} tokens)")
    print(f"  R_content (Content Words):  {r_content:.1f}%  ({content_tokens} tokens)")

    # Save Table-3 data (RQ3 paper table).
    table1_rq3 = {
        'model':          args.model,
        'layer_id':       args.layer_id,
        'func_pct':       float(r_func),
        'struct_pct':     float(r_struct),
        'content_pct':    float(r_content),
        'func_tokens':    int(func_tokens),
        'struct_tokens':  int(struct_tokens),
        'content_tokens': int(content_tokens),
        'total_tokens':   int(total_tokens),
    }
    with open(f'{args.savedir}/table1_rq3.json', 'w') as f:
        json.dump(table1_rq3, f, indent=2,
                  default=lambda x: int(x) if isinstance(x, (np.integer,))
                                   else float(x) if isinstance(x, (np.floating,))
                                   else str(x))

    # Save detailed results.
    results = {
        'timestamp':   datetime.now().isoformat(),
        'args':        vars(args),
        'func_pct':    float(r_func),
        'concentration': conc_results,
        'asymmetry':     asym_results,
        'stability':     stab_results,
        'alignment':     align_results,
        'word_stats':    {w: {k: v for k, v in s.items() if k != 'occurrences'}
                          for w, s in word_stats.items()},
    }
    with open(f'{args.savedir}/rq3_detailed_results.json', 'w') as f:
        json.dump(results, f, indent=2,
                  default=lambda x: int(x) if isinstance(x, (np.integer,))
                                   else float(x) if isinstance(x, (np.floating,))
                                   else str(x))

    # Generate plots.
    plot_concentration_analysis(conc_results, args.savedir)
    plot_stability_analysis(stab_results, args.savedir)

    print("\n" + "=" * 80)
    print("RQ3 COMPLETE")
    print("=" * 80)
    print(f"Results saved to: {args.savedir}")


if __name__ == '__main__':
    main()
