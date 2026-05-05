#!/usr/bin/env python3
"""Verify that the aggregated CSV matches the packaged master_summary.json
within float64 tolerance.

Exits 0 on success, 1 if any per-cell delta exceeds 1e-6.
"""
from __future__ import annotations
import argparse
import csv
import json
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", required=True,
                        help="Packaged master_summary.json")
    parser.add_argument("--regen", required=True,
                        help="CSV produced by build_master_summary.py")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()

    with open(args.master) as f:
        master = {row["model"]: row for row in json.load(f)["models"]}
    with open(args.regen) as f:
        regen = {row["model"]: row for row in csv.DictReader(f)}

    diffs = []
    for model, row in regen.items():
        if model not in master:
            diffs.append((model, "missing in master", "", ""))
            continue
        for col, value in row.items():
            if col == "model":
                continue
            mref = str(master[model].get(col, ""))
            if value != mref:
                try:
                    delta = abs(float(value) - float(mref))
                    if delta <= args.tolerance:
                        continue
                except ValueError:
                    pass
                diffs.append((model, col, value, mref))

    if diffs:
        for d in diffs:
            print("DIFF", d)
        sys.exit(1)
    print(f"OK: {len(regen)} models match within tolerance {args.tolerance}")


if __name__ == "__main__":
    main()
