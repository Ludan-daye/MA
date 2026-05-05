"""
Canonical per-model data for all figure scripts.

This module is the single data entry point used by figure scripts.
Values correspond to the 26-model experiment results.
RQ6 r* is loaded from data/r_star_26models.json (canonical JSON file).

COLUMNS available:
    model, regime, trigger_layer, sigma1, sigma1_sigma2_ratio,
    rq1_residual_pct, rq2a_retain_pct, rq3_top1_ft, rq4_R2_K20,
    rq5_single_delta, rq5_macro_delta, rq6_best_recovery_pct
"""

from __future__ import annotations

import json
from pathlib import Path


def _find_repo_root() -> Path:
    """Walk up from this file to locate the repo root (contains 'data/' directory)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data").is_dir():
            return parent
    raise RuntimeError(
        "Could not locate repo root containing data/. "
        "Run scripts from within the repository."
    )


REPO_ROOT = _find_repo_root()

# Canonical RQ6 data file (built by code/aggregate/ pipeline).
RQ6_JSON = REPO_ROOT / "data" / "r_star_26models.json"

# Expected pass counts (from paper Table 1).
CANONICAL_PASS_COUNTS = {
    "RQ1": 26,
    "RQ2": 22,
    "RQ3": 24,
    "RQ4": 23,
    "RQ5": 19,
    "RQ6": 15,
}

RQ_LABELS = ["RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6"]


# Mapping: internal slug -> display name. Order preserved for figures.
SLUG_TO_DISPLAY = {
    "gptj_6b":          "GPT-J-6B",
    "qwen2_7b":         "Qwen2-7B",
    "qwen2.5_7b":       "Qwen2.5-7B",
    "qwen3_0.6b":       "Qwen3-0.6B",
    "glm4_32b":         "GLM4-32B",
    "mistral_7b_v03":   "Mistral-7B",
    "qwen2.5_0.5b":     "Qwen2.5-0.5B",
    "llama2_13b":       "LLaMA-2-13B",
    "llama2_7b_chat":   "LLaMA-2-7B-Chat",
    "gpt2":             "GPT-2",
    "qwen3_1.7b":       "Qwen3-1.7B",
    "qwen3_4b":         "Qwen3-4B",
    "falcon_7b":        "Falcon-7B",
    "llama3.1_8b":      "LLaMA-3.1-8B",
    "glm4_9b":          "GLM4-9B",
    "bloom_7b1":        "BLOOM-7B1",
    "qwen3_8b":         "Qwen3-8B",
    "yi_9b":            "Yi-9B",
    "qwen3.5_9b":       "Qwen3.5-9B",
    "qwen1.5_14b":      "Qwen1.5-14B",
    "qwen3_14b":        "Qwen3-14B",
    "qwen3.5_27b":      "Qwen3.5-27B",
    "qwen3_30b_a3b":    "Qwen3-30B-A3B",
    "qwen3_32b":        "Qwen3-32B",
    "opt_6.7b":         "OPT-6.7B",
    "qwen3.5_35b_a3b":  "Qwen3.5-35B-A3B",
}

NAME_TO_FOLDER = {display: slug for slug, display in SLUG_TO_DISPLAY.items()}


# ---------------------------------------------------------------------------
# Core per-model measurements (all RQs except RQ6, loaded from JSON below).
#
# Fields:
#   family         : model family string (used for grouping)
#   regime         : CONC | FS | DISP | ANOM (generation regime)
#   hero           : bool — whether this model is highlighted in the paper
#   rq1_residual   : residual MA% after full attention ablation
#   rq1_mode       : "Gen" | "Sup" | "Gen*" (attention modulation direction)
#   rq2_retain     : MLP retain% after full MLP ablation (lower = MLP is source)
#   rq3_pi_F       : fraction of MA-max positions that are function tokens
#   rq3_top1       : top-1 MA token string (display label)
#   rq3_top1_is_ft : bool — whether top-1 token is a function token
#   rq4_eta        : sigma1/sigma2 spectral ratio at origin layer
#   rq4_r2         : R^2 of rank-1 approximation at K=20
#   rq4_k20_pass   : bool — R^2 >= 0.70 or macro-V ablation passes
#   rq5_single_delta: deltaMA% from single-layer V-matrix ablation (negative = MA reduced)
#   rq5_macro_delta : deltaMA% from multi-layer macro V-ablation (None if not run)
#   rq5_pass       : bool — PASS by tiered criterion (CONC: single <= -80; others: macro <= -80)
# ---------------------------------------------------------------------------
RAW_ROWS = {
    "gptj_6b": dict(family="Pre-Llama", regime="CONC", hero=True,
                    rq1_residual=5.65, rq1_mode="Gen*", rq2_retain=1.89,
                    rq3_pi_F=1.00, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                    rq4_eta=2.52, rq4_r2=1.00, rq4_k20_pass=True,
                    rq5_single_delta=-99.0, rq5_macro_delta=-99.1, rq5_pass=True),
    "qwen2_7b": dict(family="Qwen2", regime="CONC", hero=True,
                     rq1_residual=76.29, rq1_mode="Gen", rq2_retain=0.48,
                     rq3_pi_F=0.50, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                     rq4_eta=2.84, rq4_r2=1.00, rq4_k20_pass=True,
                     rq5_single_delta=-98.6, rq5_macro_delta=None, rq5_pass=True),
    "qwen2.5_7b": dict(family="Qwen2.5", regime="CONC", hero=True,
                       rq1_residual=366.16, rq1_mode="Sup", rq2_retain=0.57,
                       rq3_pi_F=0.60, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                       rq4_eta=2.64, rq4_r2=1.00, rq4_k20_pass=True,
                       rq5_single_delta=-99.2, rq5_macro_delta=None, rq5_pass=True),
    "qwen3_0.6b": dict(family="Qwen3 dense", regime="CONC", hero=True,
                       rq1_residual=23.33, rq1_mode="Gen", rq2_retain=1.29,
                       rq3_pi_F=0.10, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                       rq4_eta=1.41, rq4_r2=1.00, rq4_k20_pass=True,
                       rq5_single_delta=-93.0, rq5_macro_delta=None, rq5_pass=True),
    "glm4_32b": dict(family="GLM4", regime="CONC", hero=False,
                     rq1_residual=266.94, rq1_mode="Sup", rq2_retain=12.62,
                     rq3_pi_F=0.70, rq3_top1="'@'", rq3_top1_is_ft=True,
                     rq4_eta=1.53, rq4_r2=0.47, rq4_k20_pass=True,
                     rq5_single_delta=-96.8, rq5_macro_delta=-17.1, rq5_pass=True),
    "mistral_7b_v03": dict(family="Llama-style", regime="CONC", hero=False,
                           rq1_residual=82.43, rq1_mode="Gen", rq2_retain=0.83,
                           rq3_pi_F=0.90, rq3_top1="''", rq3_top1_is_ft=True,
                           rq4_eta=1.12, rq4_r2=1.00, rq4_k20_pass=True,
                           rq5_single_delta=-83.0, rq5_macro_delta=None, rq5_pass=True),
    "qwen2.5_0.5b": dict(family="Qwen2.5", regime="CONC", hero=False,
                         rq1_residual=54.23, rq1_mode="Gen", rq2_retain=1.63,
                         rq3_pi_F=0.60, rq3_top1="'<unk>'", rq3_top1_is_ft=True,
                         rq4_eta=1.48, rq4_r2=0.91, rq4_k20_pass=True,
                         rq5_single_delta=-55.0, rq5_macro_delta=None, rq5_pass=False),
    "llama2_13b": dict(family="Llama-style", regime="CONC", hero=False,
                       rq1_residual=20.50, rq1_mode="Gen", rq2_retain=3.84,
                       rq3_pi_F=1.00, rq3_top1="'the'", rq3_top1_is_ft=True,
                       rq4_eta=1.32, rq4_r2=0.97, rq4_k20_pass=True,
                       rq5_single_delta=-95.6, rq5_macro_delta=None, rq5_pass=True),
    "llama2_7b_chat": dict(family="Llama-RLHF", regime="CONC", hero=False,
                           rq1_residual=606.67, rq1_mode="Sup", rq2_retain=1.09,
                           rq3_pi_F=0.60, rq3_top1="'large'", rq3_top1_is_ft=False,
                           rq4_eta=1.04, rq4_r2=0.94, rq4_k20_pass=True,
                           rq5_single_delta=-95.7, rq5_macro_delta=None, rq5_pass=True),
    "gpt2": dict(family="Pre-Llama", regime="FS", hero=False,
                 rq1_residual=39.99, rq1_mode="Gen", rq2_retain=4.33,
                 rq3_pi_F=0.50, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                 rq4_eta=3.05, rq4_r2=0.55, rq4_k20_pass=True,
                 rq5_single_delta=-6.5, rq5_macro_delta=-94.6, rq5_pass=True),
    "qwen3_1.7b": dict(family="Qwen3 dense", regime="FS", hero=False,
                       rq1_residual=78.03, rq1_mode="Gen", rq2_retain=2.90,
                       rq3_pi_F=0.80, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                       rq4_eta=1.33, rq4_r2=0.94, rq4_k20_pass=True,
                       rq5_single_delta=-86.8, rq5_macro_delta=-99.8, rq5_pass=True),
    "qwen3_4b": dict(family="Qwen3 dense", regime="FS", hero=False,
                     rq1_residual=86.88, rq1_mode="Gen", rq2_retain=0.29,
                     rq3_pi_F=0.90, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                     rq4_eta=1.24, rq4_r2=1.00, rq4_k20_pass=True,
                     rq5_single_delta=-94.9, rq5_macro_delta=-99.7, rq5_pass=True),
    "falcon_7b": dict(family="Pre-Llama", regime="FS", hero=False,
                      rq1_residual=78.62, rq1_mode="Gen", rq2_retain=1.58,
                      rq3_pi_F=1.00, rq3_top1="'\\n\\n '", rq3_top1_is_ft=True,
                      rq4_eta=1.37, rq4_r2=0.99, rq4_k20_pass=True,
                      rq5_single_delta=-98.1, rq5_macro_delta=-97.4, rq5_pass=True),
    "llama3.1_8b": dict(family="Llama-style", regime="FS", hero=False,
                        rq1_residual=43.43, rq1_mode="Gen", rq2_retain=2.80,
                        rq3_pi_F=0.20, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                        rq4_eta=1.38, rq4_r2=1.00, rq4_k20_pass=True,
                        rq5_single_delta=-93.0, rq5_macro_delta=-99.8, rq5_pass=True),
    "glm4_9b": dict(family="GLM4", regime="FS", hero=False,
                    rq1_residual=55.08, rq1_mode="Gen", rq2_retain=4.48,
                    rq3_pi_F=0.80, rq3_top1="'@'", rq3_top1_is_ft=True,
                    rq4_eta=3.26, rq4_r2=0.89, rq4_k20_pass=True,
                    rq5_single_delta=-46.5, rq5_macro_delta=-81.8, rq5_pass=True),
    "bloom_7b1": dict(family="Pre-Llama", regime="FS", hero=False,
                      rq1_residual=1.69, rq1_mode="Gen*", rq2_retain=0.00,
                      rq3_pi_F=0.70, rq3_top1="'ky'", rq3_top1_is_ft=True,
                      rq4_eta=1.81, rq4_r2=1.00, rq4_k20_pass=True,
                      rq5_single_delta=-69.7, rq5_macro_delta=-82.0, rq5_pass=True),
    "qwen3_8b": dict(family="Qwen3 dense", regime="DISP", hero=False,
                     rq1_residual=65.92, rq1_mode="Gen", rq2_retain=1.03,
                     rq3_pi_F=0.60, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                     rq4_eta=1.48, rq4_r2=1.00, rq4_k20_pass=True,
                     rq5_single_delta=-95.6, rq5_macro_delta=-99.6, rq5_pass=True),
    "yi_9b": dict(family="Yi", regime="DISP", hero=False,
                  rq1_residual=127.26, rq1_mode="Sup", rq2_retain=1.19,
                  rq3_pi_F=0.80, rq3_top1="''", rq3_top1_is_ft=True,
                  rq4_eta=1.43, rq4_r2=0.88, rq4_k20_pass=True,
                  rq5_single_delta=-93.1, rq5_macro_delta=-99.2, rq5_pass=True),
    "qwen3.5_9b": dict(family="Qwen3.5 hybrid", regime="DISP", hero=False,
                       rq1_residual=83.69, rq1_mode="Gen", rq2_retain=32.08,
                       rq3_pi_F=0.50, rq3_top1="'y'", rq3_top1_is_ft=True,
                       rq4_eta=1.06, rq4_r2=0.73, rq4_k20_pass=True,
                       rq5_single_delta=-70.2, rq5_macro_delta=-0.2, rq5_pass=False),
    "qwen1.5_14b": dict(family="Qwen1.5", regime="DISP", hero=False,
                        rq1_residual=84.86, rq1_mode="Gen", rq2_retain=2.11,
                        rq3_pi_F=0.70, rq3_top1="'2'", rq3_top1_is_ft=True,
                        rq4_eta=1.33, rq4_r2=1.00, rq4_k20_pass=True,
                        rq5_single_delta=-49.3, rq5_macro_delta=-12.6, rq5_pass=False),
    "qwen3_14b": dict(family="Qwen3 dense", regime="DISP", hero=False,
                      rq1_residual=184.89, rq1_mode="Sup", rq2_retain=1.05,
                      rq3_pi_F=0.80, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                      rq4_eta=1.33, rq4_r2=1.00, rq4_k20_pass=True,
                      rq5_single_delta=-93.5, rq5_macro_delta=-88.2, rq5_pass=True),
    "qwen3.5_27b": dict(family="Qwen3.5 hybrid", regime="DISP", hero=False,
                        rq1_residual=84.00, rq1_mode="Gen", rq2_retain=9.96,
                        rq3_pi_F=0.70, rq3_top1="' '", rq3_top1_is_ft=True,
                        rq4_eta=1.12, rq4_r2=0.99, rq4_k20_pass=True,
                        rq5_single_delta=-77.9, rq5_macro_delta=-0.4, rq5_pass=False),
    "qwen3_30b_a3b": dict(family="Qwen3 MoE", regime="DISP", hero=False,
                          rq1_residual=80.17, rq1_mode="Gen", rq2_retain=0.27,
                          rq3_pi_F=0.30, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                          rq4_eta=1.17, rq4_r2=0.38, rq4_k20_pass=False,
                          rq5_single_delta=-0.8, rq5_macro_delta=-0.4, rq5_pass=False),
    "qwen3_32b": dict(family="Qwen3 dense", regime="DISP", hero=False,
                      rq1_residual=159.31, rq1_mode="Sup", rq2_retain=0.55,
                      rq3_pi_F=0.60, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                      rq4_eta=1.35, rq4_r2=1.00, rq4_k20_pass=True,
                      rq5_single_delta=-97.9, rq5_macro_delta=-86.3, rq5_pass=True),
    "opt_6.7b": dict(family="Pre-Llama", regime="ANOM", hero=False,
                     rq1_residual=350.27, rq1_mode="Sup", rq2_retain=49.40,
                     rq3_pi_F=0.20, rq3_top1="'\\n\\n'", rq3_top1_is_ft=True,
                     rq4_eta=2.53, rq4_r2=0.98, rq4_k20_pass=False,
                     rq5_single_delta=-17.5, rq5_macro_delta=None, rq5_pass=False),
    "qwen3.5_35b_a3b": dict(family="Qwen3.5 MoE+hybrid", regime="ANOM", hero=False,
                            rq1_residual=105.14, rq1_mode="Sup", rq2_retain=87.57,
                            rq3_pi_F=0.20, rq3_top1="'developed'", rq3_top1_is_ft=False,
                            rq4_eta=1.03, rq4_r2=0.00, rq4_k20_pass=False,
                            rq5_single_delta=0.1, rq5_macro_delta=0.5, rq5_pass=False),
}


def _load_rq6_records() -> dict[str, dict]:
    """Load RQ6 r* records from the canonical JSON in data/."""
    if not RQ6_JSON.exists():
        raise FileNotFoundError(
            f"Canonical RQ6 data not found: {RQ6_JSON}\n"
            "Run: python code/aggregate/build_master_summary.py"
        )
    payload = json.loads(RQ6_JSON.read_text())
    records = payload.get("records", [])
    if len(records) != 26:
        raise ValueError(f"Expected 26 RQ6 records in {RQ6_JSON}, found {len(records)}")
    return {row["slug"]: row for row in records}


def _build_per_model() -> dict[str, dict]:
    """Merge inline table with RQ6 JSON to produce the full per-model dict."""
    rq6 = _load_rq6_records()
    out = {}
    for slug, row in RAW_ROWS.items():
        display = SLUG_TO_DISPLAY[slug]
        if slug not in rq6:
            raise KeyError(
                f"RQ6 JSON is missing slug '{slug}'. "
                "Regenerate data/r_star_26models.json."
            )
        r6 = rq6[slug]
        d = dict(row)
        d.update(
            slug=slug,
            display_name=display,
            rq6_r_star=float(r6["r_star_pct"]),
            rq6_recovery=float(r6["r_star_pct"]),   # backward-compatible alias
            rq6_pass_tier_aware=bool(r6["pass_tier_aware"]),
            rq6_best_layer=r6.get("best_single_layer"),
            rq6_source_file=r6.get("source_file"),
        )

        # Backward-compatible field aliases used by figure scripts.
        d["rq1_sign"]  = "Sup" if d["rq1_mode"] == "Sup" else "Gen"
        d["rq2_tau"]   = d["rq2_retain"]
        d["rq4_R2"]    = d["rq4_r2"]
        d["rq5_single"] = d["rq5_single_delta"]
        d["rq5_macro"]  = d["rq5_macro_delta"]

        out[display] = d
    return out


# Module-level dict keyed by display name (e.g. "GPT-J-6B").
PER_MODEL = _build_per_model()


# ---------------------------------------------------------------------------
# Pass/fail predicates
# ---------------------------------------------------------------------------

def rq1_pass(d):
    """H0 falsified iff residual MA after attention ablation is non-zero."""
    return d["rq1_residual"] > 0


def rq2_pass(d):
    """MLP is the MA source iff retain% <= 10 after full MLP ablation."""
    return d["rq2_retain"] <= 10


def rq3_pass(d):
    """Function token is the MA trigger iff top-1 MA token is a function token."""
    return bool(d["rq3_top1_is_ft"])


def rq4_pass(d):
    """SVD rank-1 formula passes iff K=20 polynomial fit or macro-V ablation succeeds."""
    return bool(d["rq4_k20_pass"])


def rq5_pass(d):
    """V-matrix ablation causal test passes by tiered criterion."""
    return bool(d["rq5_pass"])


def rq6_pass(d):
    """Single-layer recovery passes by tier-aware criterion."""
    return bool(d["rq6_pass_tier_aware"])


PASS_FN = {
    "RQ1": rq1_pass,
    "RQ2": rq2_pass,
    "RQ3": rq3_pass,
    "RQ4": rq4_pass,
    "RQ5": rq5_pass,
    "RQ6": rq6_pass,
}


def pass_counts() -> dict[str, int]:
    """Return {RQ: number_of_models_that_pass} for all 6 RQs."""
    return {rq: sum(1 for d in PER_MODEL.values() if fn(d))
            for rq, fn in PASS_FN.items()}


def validate_canonical_counts() -> None:
    """Assert that pass counts match the paper-reported values."""
    n_models = len(PER_MODEL)
    if n_models != 26:
        raise AssertionError(f"Expected 26 models, found {n_models}")
    counts = pass_counts()
    bad = {rq: (counts[rq], expected)
           for rq, expected in CANONICAL_PASS_COUNTS.items()
           if counts[rq] != expected}
    if bad:
        raise AssertionError(f"PASS count mismatch (got, expected): {bad}")


# ---------------------------------------------------------------------------
# Legacy compatibility shim (kept so that scripts importing MODELS still work).
# ---------------------------------------------------------------------------

MODELS = [
    (
        name,
        d["regime"],
        d["rq4_eta"],
        d["rq4_r2"],
        d["hero"],
        d["rq2_retain"],
        d["rq1_residual"],
        d["rq6_r_star"],
    )
    for name, d in PER_MODEL.items()
]


def by_regime(regime):
    """Return subset of MODELS rows matching the given regime string."""
    return [m for m in MODELS if m[1] == regime]


GPT2_QUADRANT = dict(
    labels=[
        "HF FT\n($Q_{1}$)",
        "LF FT\n($Q_{2}$)",
        "HF content\n($Q_{3}$)",
        "LF content\n($Q_{4}$)",
    ],
    pi=[0.795, 0.612, 0.014, 0.011],
    n=[156, 1243, 287, 8952],
    ratio=43.7,
)


if __name__ == "__main__":
    validate_canonical_counts()
    print(json.dumps(pass_counts(), indent=2, sort_keys=True))
