# Reproducibility Guide

This document describes how to re-derive every numeric claim in the
accompanying paper.

## Three Reproducibility Layers

### Layer ii: Re-aggregate Table 1 from packaged data (5 minutes, CPU)

```bash
bash setup.sh
bash reproduce.sh
```

Expected output: `outputs/table1.csv` is generated, and
`code/aggregate/verify_table1.py` reports
`OK: 26 models match within tolerance 1e-6`.

### Layer iii: Reproduce a single model end-to-end (30–60 minutes, 1 GPU ≥ 8 GB)

```bash
bash demo_qwen3_0.6b.sh
```

This downloads `Qwen/Qwen3-0.6B` from Hugging Face, runs all six RQs, and
compares the resulting numbers to the packaged `data/per_model/qwen3_0.6b.json`.

### Layer i: Full 26-model pipeline (12–18 GPU-hours, 2 × A100 80 GB)

The full pipeline iterates each model through every RQ. Adapt the loop
below to the available GPUs:

```bash
for MODEL in $(ls data/per_model/ | sed 's/.json//'); do
    python code/interventions/rq1_attention.py        --model $MODEL
    python code/interventions/rq2a_mlp_all.py         --model $MODEL
    python code/interventions/rq3_function_words.py   --model $MODEL
    python code/interventions/rq4_svd_regression.py   --model $MODEL
    python code/interventions/rq5_v_ablation.py       --model $MODEL
    python code/interventions/rq5_macro_v.py          --model $MODEL
    python code/interventions/rq6_topk_recovery.py    --model $MODEL
done
python code/aggregate/build_master_summary.py --in output_runs/ --out outputs/table1.csv
```

The 32B and MoE checkpoints (`qwen3_32b`, `qwen3_30b_a3b`,
`qwen3.5_35b_a3b`, `glm4_32b`) require either bfloat16 (≥ 80 GB VRAM) or
device-map model parallelism.

Trigger layers per model are pre-computed and shipped at
`data/trigger_layers.json`. Intervention scripts read this file directly;
no separate "determine origin layer" step is needed for reproduction. The
script `code/origin_layer/determine_origin_layer.py` is provided for users
who have re-run a full experimental campaign and want to re-derive the
trigger-layer table from a fresh `ALL_EXPERIMENTS_SUMMARY_v2.json`.

## Hardware Notes

- All experiments are inference-only; no training is performed.
- A single forward pass on a 7–9 B model with attention/MLP hooks fits in
  24–48 GB VRAM in float16 / bfloat16.
- 32 B+ checkpoints require either 80 GB VRAM in bfloat16 or model-parallel
  placement across two cards.

## Determinism

All measurements are deterministic given fixed inputs and seed (`seed = 42`,
applied in `code/lib/load_data.py`). Re-running the same script on the same
machine yields identical floating-point values. Cross-machine differences
of ≤ 1e-3 absolute on percentage metrics are expected (cuDNN versioning).

## Verifying Layer iii on a GPU machine

The local development workstation may not have CUDA. To verify the
single-model demo (`demo_qwen3_0.6b.sh`), run on a remote GPU machine:

```bash
# On a remote machine with CUDA + 1 GPU (≥ 8 GB VRAM)
git clone <repository-url> ma
cd ma
bash setup.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ma_anon
bash demo_qwen3_0.6b.sh 2>&1 | tee /tmp/demo.log
```

Wall time: 30–60 minutes (Qwen3-0.6B downloads ~1.2 GB on first run).

### Expected output

`verify_single_model.py` runs at the end of the demo and prints one line
per metric:

```
OK   rq1_residual_pct: |regen - ref| = 0.0001
OK   rq2a_retain_pct:  |regen - ref| = 0.0002
OK   rq3_top1_ft:      |regen - ref| = 0.0000
OK   rq4_R2_K20:       |regen - ref| = 0.0001
OK   rq5_single_delta: |regen - ref| = 0.0008
OK   rq6_best_recovery_pct: |regen - ref| = 0.0009
```

Each absolute delta should be within the tolerance configured in
`code/aggregate/verify_single_model.py` (1e-3 for percentages, 1e-4 for
ratios).

### If a metric reports DIFF

Cross-machine cuDNN drift is a legitimate cause of small floating-point
differences. If a single metric reports a DIFF of magnitude < 1e-2, this
is likely cuDNN drift — verify by re-running on the same machine and
seeing the same result. Larger DIFFs indicate a genuine reproducibility
gap that should be investigated:

1. Confirm `data/trigger_layers.json` returned the expected trigger layer
   for `qwen3_0.6b` (should be 8 — visible at the top of demo output).
2. Confirm the model checkpoint hash matches by inspecting
   `~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<sha>/`.
3. Re-run with `CUBLAS_WORKSPACE_CONFIG=:4096:8` and
   `torch.use_deterministic_algorithms(True)` set — see
   `docs/reproducibility.md` "Determinism" section.
4. If the DIFF persists, document it in this section as a known
   reproducibility delta with the cause identified.
