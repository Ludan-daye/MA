#!/usr/bin/env bash
set -euo pipefail

# Layer ii: re-derive Table 1 from packaged JSONs and verify against the
# checked-in master summary. Runs in ~5 minutes on CPU.

ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"

mkdir -p outputs

python3 code/aggregate/build_master_summary.py \
    --in  data/per_model/ \
    --out outputs/table1.csv

python3 code/aggregate/verify_table1.py \
    --master data/master_summary.json \
    --regen  outputs/table1.csv

echo
echo "Table 1 reproduced at outputs/table1.csv"
