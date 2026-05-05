#!/usr/bin/env python3
"""Verify that the freshly-computed values for a single model (output of
demo_qwen3_0.6b.sh, written to output_runs/<model>/) match the packaged
data/per_model/<model>.json within numerical-precision tolerance.

Exits 0 on success, 1 on mismatch.
"""
from __future__ import annotations
import argparse
import json
import pathlib
import sys

# Percentage-valued metrics use absolute tolerance 1e-3; ratios use 1e-4.
TOLERANCE = {
    "rq1_residual_pct":      1e-3,
    "rq2a_retain_pct":       1e-3,
    "rq3_top1_ft":           1e-4,
    "rq4_R2_K20":            1e-4,
    "rq5_single_delta":      1e-3,
    "rq5_macro_delta":       1e-3,
    "rq6_best_recovery_pct": 1e-3,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--regen-dir", default="output_runs",
                        help="Where the demo script wrote its outputs")
    parser.add_argument("--reference-dir", default="data/per_model",
                        help="Packaged per-model JSONs")
    args = parser.parse_args()

    ref_path = pathlib.Path(args.reference_dir) / f"{args.model}.json"
    regen_path = pathlib.Path(args.regen_dir) / args.model / f"{args.model}.json"

    if not ref_path.exists():
        print(f"reference {ref_path} missing")
        sys.exit(1)
    if not regen_path.exists():
        print(f"regenerated {regen_path} missing")
        sys.exit(1)

    ref = json.loads(ref_path.read_text())
    regen = json.loads(regen_path.read_text())

    fail = 0
    for col, tol in TOLERANCE.items():
        if col not in regen:
            print(f"WARN {col} missing in regenerated output")
            continue
        try:
            delta = abs(float(regen[col]) - float(ref[col]))
        except (TypeError, ValueError):
            if regen[col] != ref[col]:
                print(f"DIFF {col}: regen={regen[col]} ref={ref[col]}")
                fail += 1
            continue
        if delta > tol:
            print(f"DIFF {col}: |regen - ref| = {delta:.3g} > {tol}")
            fail += 1
        else:
            print(f"OK   {col}: |regen - ref| = {delta:.3g}")

    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
