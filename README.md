# MA: Function Words as Geometric Anchors — SVD Mechanism for Massive Activations

This is the anonymized code release accompanying a NeurIPS 2026 submission
titled *Function Words as Geometric Anchors: An SVD Expansion Mechanism for
Massive Activations in Large Language Models*.

## TL;DR

Massive Activations (MAs) are extreme hidden-state coordinates that recur in
large language models and complicate quantisation and low-precision inference.
We show that MAs arise from an interaction between function-token positions
in the input and a small set of singular directions of the MLP
down-projection, supported by a 26-model cross-architectural study. This
repository provides the mechanistic-intervention code, per-model
experimental results, and figure generation scripts that reproduce every
cell of the paper's master dashboard.

## Quick Start

| Goal | Command | Time | Compute |
|---|---|---|---|
| Re-aggregate Table 1 from packaged JSONs | `bash setup.sh && bash reproduce.sh` | ~5 min | CPU |
| Reproduce one model end-to-end | `bash demo_qwen3_0.6b.sh` | 30–60 min | 1 GPU (≥ 8 GB) |
| Re-run the full 26-model pipeline | see `docs/reproducibility.md` | 12–18 GPU-h | 2× A100 80 GB |

## Repository Layout

```
.
├── README.md, LICENSE, requirements.txt
├── setup.sh, reproduce.sh, demo_qwen3_0.6b.sh
├── code/
│   ├── lib/                Shared utilities (model loader, hooks, evaluation)
│   ├── monkey_patch/       Activation-capture forward hooks per architecture
│   ├── origin_layer/       Trigger-layer determination
│   ├── interventions/      Per-RQ intervention scripts (rq1_*.py … rq6_*.py)
│   ├── figures/            Figure generation
│   └── aggregate/          Aggregation + verification scripts
├── data/
│   ├── master_summary.json   26-model × 6-RQ aggregated dashboard
│   ├── per_model/<M>.json    One JSON per model
│   ├── trigger_layers.json   Per-model trigger-layer index
│   └── per_doc_robustness.json  Bootstrap CIs over 64 C4 documents
├── outputs/                  Reference Table 1 CSV and cited figures
└── docs/
    ├── reproducibility.md    Detailed instructions for layers i / ii / iii
    ├── data_format.md        JSON schemas
    └── model_inventory.md    26 models × Hugging Face path × parameter count × licence
```

## Reproducing the Paper Table

Layer ii regenerates `outputs/table1.csv` from `data/per_model/` and
verifies it against the packaged `data/master_summary.json`. The
verification gate fails if any per-cell delta exceeds 1e-6.

```bash
bash setup.sh
bash reproduce.sh
```

Expected output:

```
wrote 26 rows to outputs/table1.csv
OK: 26 models match within tolerance 1e-6
Table 1 reproduced at outputs/table1.csv
```

## Reproducing a Single Model

Layer iii re-runs every RQ for a single small model from scratch, including
attention/MLP ablations, function-token analysis, SVD regression, V-matrix
interventions, and Top-K recovery. The defaults target `qwen3_0.6b`; other
models can be substituted by editing the `MODEL=...` line of
`demo_qwen3_0.6b.sh`.

```bash
bash demo_qwen3_0.6b.sh
```

Expected output (final lines):

```
OK   rq1_residual_pct: |regen - ref| = 0.0001
OK   rq2a_retain_pct:  |regen - ref| = 0.0002
...
Demo finished. See output_runs/qwen3_0.6b for raw outputs.
```

## Full 26-model Pipeline

Layer i is documented in `docs/reproducibility.md`. It iterates each model
through all RQs and rebuilds `data/master_summary.json`. Total wall time is
12–18 GPU-hours on 2× A100 80 GB.

## Citation

Anonymous; deferred until acceptance.

## Licence

Apache-2.0 (see `LICENSE`). All analysed model checkpoints retain their
own licences; see `docs/model_inventory.md`.
