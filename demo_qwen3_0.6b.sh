#!/usr/bin/env bash
set -euo pipefail

# Layer iii: end-to-end reproduction of the qwen3_0.6b row of Table 1.
# Requires 1 GPU with at least 8 GB VRAM. Runs in ~30-60 minutes.

ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"

MODEL=qwen3_0.6b
OUTDIR="output_runs/$MODEL"
mkdir -p "$OUTDIR"

# Read the pre-computed trigger layer for this model from data/trigger_layers.json.
# RQ3, RQ4, and RQ5 intervention scripts require --layer_id; RQ1, RQ2a, and RQ6
# operate model-wide and do not need it.
LAYER_ID=$(python3 -c "import json; d=json.load(open('data/trigger_layers.json')); print(d['$MODEL'])")

python3 code/interventions/rq1_attention.py \
    --model "$MODEL" --savedir "$OUTDIR"

python3 code/interventions/rq2a_mlp_all.py \
    --model "$MODEL" --savedir "$OUTDIR"

python3 code/interventions/rq3_function_words.py \
    --model "$MODEL" --layer_id "$LAYER_ID" --savedir "$OUTDIR"

python3 code/interventions/rq4_svd_regression.py \
    --model "$MODEL" --layer_id "$LAYER_ID" --savedir "$OUTDIR"

python3 code/interventions/rq5_v_ablation.py \
    --model "$MODEL" --layer_id "$LAYER_ID" --savedir "$OUTDIR"

python3 code/interventions/rq6_topk_recovery.py \
    --model "$MODEL" --savedir "$OUTDIR"

# Roll-up into a single per-model JSON
python3 code/aggregate/build_master_summary.py \
    --in  "$OUTDIR" \
    --out "$OUTDIR/$MODEL.csv"

python3 code/aggregate/verify_single_model.py --model "$MODEL"

echo
echo "Demo finished. See $OUTDIR for raw outputs."
