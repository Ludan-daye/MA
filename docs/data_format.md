# Data File Schemas

## `data/master_summary.json`

```json
{
  "models": [
    {
      "model": "qwen3_0.6b",
      "regime": "Concentrated",
      "trigger_layer": 8,
      "sigma1": 4.0,
      "sigma1_sigma2_ratio": 1.41,
      "rq1_residual_pct": 27.3,
      "rq2a_retain_pct": 4.1,
      "rq3_top1_ft": 1.0,
      "rq4_R2_K20": 1.00,
      "rq5_single_delta": -93.0,
      "rq5_macro_delta": -89.4,
      "rq6_best_recovery_pct": 12.0
    }
  ]
}
```

| Column | Meaning |
|---|---|
| `model` | Short identifier (matches `code/lib/model_dict.py` keys) |
| `regime` | One of `Concentrated`, `Few-Source`, `Dispersed`, `Anomaly` |
| `trigger_layer` | Layer index where MA first surges (≥ 5× over neighbour median) |
| `sigma1` | Largest singular value of W_down at the trigger layer |
| `sigma1_sigma2_ratio` | Spectral concentration ratio σ₁ / σ₂ |
| `rq1_residual_pct` | MA Top-1 magnitude after attention ablation, as % of baseline. Values may exceed 100% for suppressive-mode models, where attention attenuates MA in the unmodified network. |
| `rq2a_retain_pct` | MA retained after disabling all MLPs, as % of baseline |
| `rq3_top1_ft` | Corpus-level fraction of Top-1 MA tokens that fall in the function-token / structural-token set (0–1). The paper's binary RQ3 verdict (Top-1 IS a function token) is computed downstream from per-position records — the corpus fraction shipped here is a summary statistic. |
| `rq4_R2_K20` | Coefficient of determination of the K=20 SVD-expansion regression |
| `rq5_single_delta` | Δ% in MA after single-layer V randomisation |
| `rq5_macro_delta` | Δ% in MA after macro-direction V projection (multi-layer); `null` for models without multi-layer macro experiments |
| `rq6_best_recovery_pct` | Best Top-K recovery percent over r ∈ [1, 100] |

## `data/per_model/<model>.json`

A single-row version of `master_summary.json["models"][i]` for the named
model.

## `data/trigger_layers.json`

Maps each model to its detected origin / surge / MLP-write layers:

```json
{
  "qwen3_0.6b": {"origin": 8, "surge": 8, "mlp_write": 7},
  ...
}
```

The auxiliary model `llama2_7b_chat` is intentionally absent — it has RQ1
data but no completed RQ2c chain, so the trigger-layer table is undefined
for it.

## `data/per_doc_robustness.json`

Aggregated 95 % bootstrap confidence intervals for the headline metrics,
computed via per-document resampling over the 64 C4 windows. Currently
populated for the subset of models that have per-doc trace data shipped
with the repo:

```json
{
  "rq1_residual_pct_ci": {"<model>": [low, high]},
  "rq3_top1_ft_ci":      {"<model>": [low, high]},
  "rq5_single_delta_ci": {"<model>": [low, high]}
}
```

## `data/r_star_26models.json`

Best Top-K recovery results for RQ6 (single-layer recovery test). Each
record contains the per-model `r_star_pct` (the best recovery percent over
sweeping r ∈ [1, 100]) plus the tier-aware PASS/FAIL classification used
in the paper.
