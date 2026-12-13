#!/bin/sh
# Full M2 run, ordered so a complete, balanced design exists as early as possible.
#   Pass 1: depths 1, 2, 4, 8, 16 with 100 items per cell. bf16 + 4-bit for all models first,
#           then 8 + 3 bits, the MMLU reference, then 5-bit.        (~5 h on an M1 Pro)
#   Pass 2: adds depth 12 and tops every cell up to 200 items (the proposal's full design).
# The sweep skips items already done, so pass 2 only generates what is missing, and the whole
# script can simply be rerun after a stop.
# caffeinate -i keeps the Mac awake while it runs; keep it plugged in with the lid open.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
MODELS="0.6B 1.7B 4B"
mkdir -p results/logs

D1="1 2 4 8 16"
caffeinate -i $PY scripts/run_sweep.py --models $MODELS --bits 16 4 --depths $D1 --n-items 100
caffeinate -i $PY scripts/run_sweep.py --models $MODELS --bits 8 3 --depths $D1 --n-items 100
caffeinate -i $PY scripts/run_mmlu.py --models $MODELS --bits 16 8 4 3
caffeinate -i $PY scripts/run_sweep.py --models $MODELS --bits 5 --depths $D1 --n-items 100
caffeinate -i $PY scripts/run_mmlu.py --models $MODELS --bits 5
$PY scripts/analyze.py
echo "PASS 1 DONE $(date)"

D2="1 2 4 8 12 16"
caffeinate -i $PY scripts/run_sweep.py --models $MODELS --bits 16 4 --depths $D2 --n-items 200
caffeinate -i $PY scripts/run_sweep.py --models $MODELS --bits 8 3 --depths $D2 --n-items 200
caffeinate -i $PY scripts/run_sweep.py --models $MODELS --bits 5 --depths $D2 --n-items 200
$PY scripts/analyze.py
echo "PASS 2 DONE $(date)"
echo "ALL DONE $(date)"
