#!/usr/bin/env python3
"""Aggregate per-model JSONs in data/per_model/ into a single CSV that mirrors
the paper's Table 1.

Each per-model JSON has the schema documented in docs/data_format.md.
The output CSV has one row per model and the columns:

    model, regime, trigger_layer, sigma1, sigma1_sigma2_ratio,
    rq1_residual_pct, rq2a_retain_pct, rq3_top1_ft, rq4_R2_K20,
    rq5_single_delta, rq5_macro_delta, rq6_best_recovery_pct
"""
from __future__ import annotations
import argparse
import csv
import json
import pathlib

COLUMNS = [
    "model", "regime", "trigger_layer", "sigma1", "sigma1_sigma2_ratio",
    "rq1_residual_pct", "rq2a_retain_pct", "rq3_top1_ft", "rq4_R2_K20",
    "rq5_single_delta", "rq5_macro_delta", "rq6_best_recovery_pct",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_dir", required=True,
                        help="Directory containing per-model JSON files")
    parser.add_argument("--out", required=True, help="Output CSV path")
    args = parser.parse_args()

    in_dir = pathlib.Path(args.input_dir)
    rows = []
    for json_path in sorted(in_dir.glob("*.json")):
        with json_path.open() as f:
            entry = json.load(f)
        row = {}
        for col in COLUMNS:
            val = entry.get(col, "")
            # Convert None to string "None" to match master_summary.json
            if val is None:
                val = "None"
            row[col] = val
        rows.append(row)

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
