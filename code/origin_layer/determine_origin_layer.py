#!/usr/bin/env python3
"""
determine_origin_layer.py

Automatically derives the correct origin layer (or origin-layer set) for each
model from the ``exp2c`` field of the aggregated experiment summary JSON
(``ALL_EXPERIMENTS_SUMMARY_v2.json``).  The results are written as:

* ``L_ORIGIN.json``            -- single origin layer per model (int)
* ``L_ORIGIN.sh``              -- same as a Bash associative array
* ``ORIGIN_LAYERS_MACRO.json`` -- multi-layer origin set per model (list[int])
* ``ORIGIN_LAYERS_MACRO.sh``   -- same as a Bash associative array
* ``compare_v1_vs_v2.txt``     -- diff against the legacy L_ORIGIN values
* ``SUMMARY.md``               -- human-readable summary report

Background
----------
The legacy ``run_rq345_origin_layer.sh`` derived ``L_ORIGIN`` from the v1
JSON field ``exp2.critical_layer`` (the single layer whose ablation reduces MA
the most).  For CONCENTRATED/FEW-SOURCE models that is adequate, but for
DISPERSED models it produces badly wrong layer numbers -- e.g. a model where
the greedy ablation kills 78% of MA in step 1 (layer 1) was previously
assigned layer 17 from ``critical_layer``.  Running RQ3/4/5 at the wrong
layer completely misses the true origin.

This script derives two layer tables automatically:

* Single-layer experiments (RQ3 / RQ4 / RQ5-single):
    use ``exp2c.l_origin_from_step1``
* Macro experiments (RQ5b / RQ6-macro):
    use ``exp2c.final_disabled_set`` (first 50% for DISPERSED models)

Usage
-----
    python determine_origin_layer.py                # pretty-print to stdout
    python determine_origin_layer.py --json         # JSON output
    python determine_origin_layer.py --bash         # Bash associative arrays only
    python determine_origin_layer.py --compare      # diff old vs new L_ORIGIN

    python determine_origin_layer.py --bash > /tmp/L_ORIGIN_v2.sh
    # paste the output into run_rq345_origin_layer.sh to replace the old L_ORIGIN
"""

import os
import re
import json
import argparse
from typing import Optional

# Default input JSON path: relative to this script's location.
#
# Note: this script regenerates trigger-layer assignments from the *full*
# experiment-summary JSON, which is large and not shipped with the repo.
# For most users, the precomputed authoritative trigger layers are at
# data/trigger_layers.json -- consume that directly.
#
# This script is provided for users who have re-run the full pipeline
# (Layer i, see docs/reproducibility.md) and want to re-derive trigger
# layers from their own ALL_EXPERIMENTS_SUMMARY_v2.json. Pass the path
# explicitly via --json-path.
DEFAULT_JSON = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', '..', 'data', 'ALL_EXPERIMENTS_SUMMARY_v2.json'
)

# Default output directory (code/origin_layer/output/)
DEFAULT_OUTDIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'output'
)

# Legacy L_ORIGIN values derived from v1 exp2.critical_layer, kept here for
# comparison only (--compare mode).
OLD_L_ORIGIN = {
    'bloom_7b1': 3, 'falcon_7b': 3, 'gptj_6b': 2,
    'llama3.1_8b': 1, 'qwen2.5_0.5b': 0, 'qwen2.5_7b': 3,
    'qwen2_7b': 3, 'qwen3_0.6b': 2, 'qwen3_1.7b': 2,
    'yi_9b': 1, 'mistral_7b_v03': 1, 'qwen1.5_14b': 2,
    'qwen3_4b': 5, 'qwen3_8b': 6, 'qwen3_14b': 6,
    'qwen3.5_9b': 26, 'glm4_9b': 17, 'qwen3_30b_a3b': 2,
    'gpt2': 3, 'opt_6.7b': 1, 'qwen3_32b': 43,
    'qwen3.5_27b': 54, 'qwen3.5_35b_a3b': 39,
}


def load_v2(path: str) -> dict:
    """Load the v2 JSON, normalizing NaN/Infinity tokens that are invalid JSON."""
    with open(path) as f:
        text = f.read()
    text = re.sub(r'\bNaN\b', 'null', text)
    text = re.sub(r'\bInfinity\b', 'null', text)
    text = re.sub(r'\b-Infinity\b', 'null', text)
    return json.loads(text)


def derive_single_layer(model: str, entry: dict) -> Optional[int]:
    """
    Derive the single origin layer for a model.

    Priority:
      1. exp2c.l_origin_from_step1  -- most accurate (step-1 of greedy ablation)
      2. exp2.critical_layer        -- v1 fallback
      3. None                       -- no usable data
    """
    e2c = entry.get('exp2c')
    if e2c and e2c.get('l_origin_from_step1') is not None:
        return int(e2c['l_origin_from_step1'])
    e2 = entry.get('exp2')
    if e2 and e2.get('critical_layer') is not None:
        return int(e2['critical_layer'])
    return None


def derive_macro_layers(model: str, entry: dict) -> Optional[list]:
    """
    Derive the multi-layer origin set for macro experiments.

    Priority:
      1. exp2c.final_disabled_set  -- full greedy ablation set
           DISPERSED models: take first 50% (avoids weak-contribution layers)
           others:           take all
      2. Fallback heuristic from exp2.critical_layer L:
           L <= 5:  [0..5]    (early-origin model, cover the whole early segment)
           L > 5:   [L-2..L+2] (deep-origin model, 5-layer window around L)
         This heuristic lets users bootstrap macro experiments without exp2c data.
      3. None -- no usable data at all

    Note: DISPERSED models tend to give weaker RQ5b results with the full
    final_disabled_set; taking the first half is conservative and more reliable.
    """
    e2c = entry.get('exp2c')
    if e2c:
        fset = e2c.get('final_disabled_set') or []
        if fset:
            category = e2c.get('category', '')
            if category == 'DISPERSED':
                n = max(1, len(fset) // 2)
                return sorted(set(fset[:n]))
            return sorted(set(fset))

    # Fallback: derive a reasonable window from v1 critical_layer
    e2 = entry.get('exp2')
    if e2 and e2.get('critical_layer') is not None:
        L = int(e2['critical_layer'])
        n_layers = e2.get('num_layers_tested')
        if L <= 5:
            # Early origin: cover L0 through L5
            return list(range(0, 6))
        # Deep origin: 5-layer window [L-2, L+2]
        lo = max(0, L - 2)
        hi = L + 2
        if n_layers is not None:
            hi = min(hi, int(n_layers) - 1)
        return list(range(lo, hi + 1))

    return None


def macro_source(entry: dict) -> str:
    """Return a label indicating the source used for macro_layers (for reporting)."""
    e2c = entry.get('exp2c')
    if e2c and e2c.get('final_disabled_set'):
        return 'exp2c'
    e2 = entry.get('exp2')
    if e2 and e2.get('critical_layer') is not None:
        return 'fallback_window'
    return 'none'


def build_table(data: dict) -> dict:
    """Compute single-layer and macro-layer origin for every model in ``data``."""
    out = {}
    for model, entry in data.items():
        sl = derive_single_layer(model, entry)
        ml = derive_macro_layers(model, entry)
        msrc = macro_source(entry)
        e2c = entry.get('exp2c') or {}
        out[model] = {
            'macro_source': msrc,
            'single_layer': sl,
            'macro_layers': ml,
            'category': e2c.get('category'),
            'steps_to_kill': e2c.get('steps_to_kill'),
            'total_drop_pct': e2c.get('total_drop_pct'),
        }
    return out


def print_bash(table: dict):
    """Print Bash associative arrays ready to be sourced or pasted into a shell script."""
    print("# === Auto-generated by determine_origin_layer.py ===")
    print("# Source: results/ALL_EXPERIMENTS_SUMMARY_v2.json (exp2c field)")
    print("# To update: replace the L_ORIGIN array in run_rq345_origin_layer.sh")
    print()
    print("# Single-layer origin (used by RQ3 / RQ4 / RQ5-single)")
    print("declare -A L_ORIGIN=(")
    for m in sorted(table.keys()):
        sl = table[m]['single_layer']
        cat = table[m].get('category', '?') or '?'
        if sl is not None:
            print(f"    [{m}]={sl:<3}  # {cat}")
        else:
            print(f"    # [{m}]=??  # {cat}, no exp2c data")
    print(")")
    print()
    print("# Multi-layer origin set (used by RQ5b / RQ6 macro-SVD)")
    print("declare -A ORIGIN_LAYERS_MACRO=(")
    for m in sorted(table.keys()):
        ml = table[m]['macro_layers']
        cat = table[m].get('category', '?') or '?'
        if ml:
            layers_str = ','.join(str(x) for x in ml)
            print(f'    [{m}]="{layers_str}"  # {cat}')
        else:
            print(f'    # [{m}]=""  # {cat}, no macro layer data')
    print(")")


def print_compare(table: dict):
    """
    Print a comparison table between the legacy v1 L_ORIGIN and the new values.

    For DISPERSED models, a large delta does not mean "fixed" -- neither the
    old nor the new single-layer value is truly meaningful.  The real story for
    DISPERSED models lives in the macro experiments.
    """
    print(f"\n{'Model':<22} {'Old':>5} {'New':>5} {'Delta':>6} {'Category':<15} {'Steps':>6} {'Drop%':>8}  {'Note':<30}")
    print("-" * 110)
    for m in sorted(table.keys()):
        if m not in OLD_L_ORIGIN:
            continue
        old = OLD_L_ORIGIN[m]
        new = table[m]['single_layer']
        cat = table[m].get('category', '?') or '?'
        steps = table[m].get('steps_to_kill')
        drop = table[m].get('total_drop_pct')
        if new is None:
            diff = '-'
        else:
            diff = abs(new - old)
            diff = f"{diff}" + ("!" if diff > 3 else "")
        drop_str = f"{drop:.1f}" if drop is not None else '-'
        note = ''
        if cat == 'DISPERSED':
            note = 'Multi-layer; single-layer always weak'
        elif new is None:
            note = 'No exp2c data'
        elif isinstance(diff, str) and '!' in diff:
            note = 'Large delta -- use new value'
        print(f"{m:<22} {old:>5} {('-' if new is None else str(new)):>5} {diff:>6} {cat:<15} {str(steps or '-'):>6} {drop_str:>8}  {note:<30}")


def print_json(table: dict):
    print(json.dumps(table, indent=2, ensure_ascii=False))


def print_pretty(table: dict):
    """Human-readable summary table printed to stdout."""
    print(f"\n{'Model':<22} {'Single':>8} {'Macro origin layers':<34} {'Category':<15}")
    print("-" * 85)
    for m in sorted(table.keys()):
        sl = table[m]['single_layer']
        ml = table[m]['macro_layers']
        cat = table[m].get('category', '?') or '?'
        sl_str = str(sl) if sl is not None else '-'
        ml_str = '[' + ','.join(str(x) for x in ml) + ']' if ml else '-'
        if len(ml_str) > 33:
            ml_str = ml_str[:30] + '...'
        print(f"{m:<22} {sl_str:>8} {ml_str:<34} {cat:<15}")


def dump_all(table: dict, outdir: str):
    """
    Write all output formats to ``outdir/``:

    * ``L_ORIGIN.json``             -- single origin layer (model -> int)
    * ``L_ORIGIN.sh``               -- single origin layer as Bash array
    * ``ORIGIN_LAYERS_MACRO.json``  -- macro origin layers (model -> list[int])
    * ``ORIGIN_LAYERS_MACRO.sh``    -- macro origin layers as Bash array
    * ``compare_v1_vs_v2.txt``      -- diff against legacy L_ORIGIN
    * ``SUMMARY.md``                -- human-readable report
    """
    os.makedirs(outdir, exist_ok=True)

    # 1. L_ORIGIN.json
    single = {m: t['single_layer'] for m, t in table.items() if t['single_layer'] is not None}
    with open(os.path.join(outdir, 'L_ORIGIN.json'), 'w') as f:
        json.dump(single, f, indent=2, ensure_ascii=False, sort_keys=True)

    # 2. ORIGIN_LAYERS_MACRO.json
    macro = {m: t['macro_layers'] for m, t in table.items() if t['macro_layers']}
    with open(os.path.join(outdir, 'ORIGIN_LAYERS_MACRO.json'), 'w') as f:
        json.dump(macro, f, indent=2, ensure_ascii=False, sort_keys=True)

    # 3. L_ORIGIN.sh and ORIGIN_LAYERS_MACRO.sh (split from print_bash output)
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_bash(table)
    full = buf.getvalue()
    macro_header = '# Multi-layer origin set (used by RQ5b / RQ6 macro-SVD)\n'
    part1 = full.split(macro_header)[0]
    part2 = macro_header + full.split(macro_header)[1] if macro_header in full else ''
    with open(os.path.join(outdir, 'L_ORIGIN.sh'), 'w') as f:
        f.write(part1)
    with open(os.path.join(outdir, 'ORIGIN_LAYERS_MACRO.sh'), 'w') as f:
        f.write(part2)

    # 4. compare_v1_vs_v2.txt
    buf2 = io.StringIO()
    with contextlib.redirect_stdout(buf2):
        print_compare(table)
    with open(os.path.join(outdir, 'compare_v1_vs_v2.txt'), 'w') as f:
        f.write(buf2.getvalue())

    # 5. SUMMARY.md
    total = len(table)
    with_exp2c = sum(1 for t in table.values() if t.get('category'))
    v1_fallback = sum(1 for t in table.values()
                      if t['single_layer'] is not None and not t.get('category'))
    no_data = sum(1 for t in table.values() if t['single_layer'] is None)
    macro_exp2c = sum(1 for t in table.values() if t.get('macro_source') == 'exp2c')
    macro_fallback = sum(1 for t in table.values() if t.get('macro_source') == 'fallback_window')
    missing_models = [m for m, t in sorted(table.items()) if t['single_layer'] is None]

    lines = [
        '# Origin Layer Determination Results (SUMMARY)',
        '',
        '> Auto-generated by `determine_origin_layer.py` from `ALL_EXPERIMENTS_SUMMARY_v2.json` (exp2c field)',
        '',
        '## Coverage',
        '',
        f'- Total models in JSON: **{total}**',
        '',
        '### Single origin layer (L_ORIGIN.json)',
        f'- Derived from exp2c data: **{with_exp2c}** (most accurate)',
        f'- No exp2c; fell back to v1 `exp2.critical_layer`: **{v1_fallback}**',
        f'- No usable data -- omitted: **{no_data}**',
    ]
    if missing_models:
        lines.append(f'  - Missing models: {", ".join(f"`{m}`" for m in missing_models)}')
    lines += [
        f'- **Total models in `L_ORIGIN.json`: {with_exp2c + v1_fallback}**',
        '',
        '### Macro origin set (ORIGIN_LAYERS_MACRO.json)',
        f'- Derived from exp2c `final_disabled_set`: **{macro_exp2c}** (most accurate)',
        f'- No exp2c; used `critical_layer +/- 2` or `[0..5]` heuristic window: **{macro_fallback}**',
        f'- No usable data: **{no_data}**',
        f'- **Total models in `ORIGIN_LAYERS_MACRO.json`: {macro_exp2c + macro_fallback}**',
        '',
        '> All derivable models have been assigned both single and macro origin layers.',
        '',
        '## Per-model origin layers',
        '',
        '| Model | Single L_ORIGIN | Macro origin layers | Macro source | Category | Steps to kill | MA drop % |',
        '|---|:-:|---|:-:|:-:|:-:|:-:|',
    ]
    for m in sorted(table.keys()):
        t = table[m]
        sl = t['single_layer']
        ml = t['macro_layers']
        cat = t.get('category', '?') or '?'
        steps = t.get('steps_to_kill', '?')
        drop = t.get('total_drop_pct')
        msrc = t.get('macro_source', 'none')
        sl_str = str(sl) if sl is not None else '-'
        ml_str = '[' + ','.join(str(x) for x in ml) + ']' if ml else '-'
        drop_str = f"{drop:.1f}%" if drop is not None else '-'
        msrc_label = {
            'exp2c': 'exp2c',
            'fallback_window': 'heuristic',
            'none': '-',
        }.get(msrc, msrc)
        lines.append(f'| `{m}` | **{sl_str}** | {ml_str} | {msrc_label} | {cat} | {steps} | {drop_str} |')

    lines += [
        '',
        '## Category definitions',
        '',
        '`category` is written by the exp2c greedy ablation and is determined solely by `steps_to_kill`:',
        '',
        '| Category | steps_to_kill | Meaning |',
        '|:-:|:-:|---|',
        '| CONCENTRATED | = 1 | Single layer dominates; that layer is the origin (Pattern A) |',
        '| FEW-SOURCE | 2 – 5 | A small set of layers jointly dominates |',
        '| DISPERSED | > 5 | Many layers contribute (Pattern B; single-layer experiments always weak) |',
        '',
        '> Note: `total_drop_pct` does not determine the category.',
        '',
        '## Differences from legacy v1 L_ORIGIN',
        '',
        'See `compare_v1_vs_v2.txt` for the full diff.  Models with delta > 3:',
        '',
        '| Model | v1 | v2 | Category |',
        '|---|:-:|:-:|:-:|',
    ]
    big_diffs = []
    for m in sorted(table.keys()):
        if m not in OLD_L_ORIGIN:
            continue
        old = OLD_L_ORIGIN[m]
        new = table[m]['single_layer']
        if new is None:
            continue
        if abs(new - old) > 3:
            big_diffs.append((m, old, new, table[m].get('category', '?') or '?'))
    for m, o, n, cat in big_diffs:
        lines.append(f'| `{m}` | {o} | **{n}** | {cat} |')

    lines += [
        '',
        '## How to consume these outputs',
        '',
        '```bash',
        '# Option 1: source directly into shell',
        'source output/L_ORIGIN.sh',
        'echo "${L_ORIGIN[gptj_6b]}"  # -> 2',
        '',
        '# Option 2: read programmatically via JSON',
        'python3 -c "import json; d=json.load(open(\'output/L_ORIGIN.json\')); print(d[\'gptj_6b\'])"',
        '',
        '# Option 3: paste Bash array into run_rq345_origin_layer.sh',
        'cat output/L_ORIGIN.sh  # copy the declare -A block',
        '```',
        '',
    ]

    with open(os.path.join(outdir, 'SUMMARY.md'), 'w') as f:
        f.write('\n'.join(lines))

    print(f"Output written to {outdir}/")
    for fn in ['SUMMARY.md', 'L_ORIGIN.json', 'L_ORIGIN.sh',
               'ORIGIN_LAYERS_MACRO.json', 'ORIGIN_LAYERS_MACRO.sh',
               'compare_v1_vs_v2.txt']:
        path = os.path.join(outdir, fn)
        if os.path.exists(path):
            size = os.path.getsize(path)
            print(f"    {fn:<32} ({size} bytes)")


def main():
    p = argparse.ArgumentParser(
        description=(
            "Automatically derive the per-model origin layer from exp2c data, "
            "for use by RQ3/4/5/6 experiment scripts."
        )
    )
    p.add_argument('--json-path', default=DEFAULT_JSON,
                   help=f'Path to v2 summary JSON (default: {DEFAULT_JSON})')
    p.add_argument('--bash', action='store_true',
                   help='Output Bash associative arrays only')
    p.add_argument('--json', action='store_true',
                   help='Output JSON (for programmatic use)')
    p.add_argument('--compare', action='store_true',
                   help='Diff old (v1) L_ORIGIN against new derived values')
    p.add_argument('--dump-all', nargs='?', const=DEFAULT_OUTDIR,
                   help=f'Write all output formats to a directory (default: {DEFAULT_OUTDIR})')
    args = p.parse_args()

    if not os.path.exists(args.json_path):
        raise SystemExit(f"JSON file not found: {args.json_path}")

    data = load_v2(args.json_path)
    table = build_table(data)

    if args.dump_all is not None:
        dump_all(table, args.dump_all)
    elif args.bash:
        print_bash(table)
    elif args.json:
        print_json(table)
    elif args.compare:
        print_compare(table)
    else:
        print_pretty(table)
        print_compare(table)


if __name__ == '__main__':
    main()
