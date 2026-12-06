#!/usr/bin/env bash
# Full TRAIN scenario generation on Nebius Token Factory: two generator families for diversity.
# Resumable: re-running skips finished jobs and counts money already spent toward each cap.
set -euo pipefail
cd "$(dirname "$0")"
set -a; . ../../.env; set +a
PY=../.venv/bin/python
mkdir -p runs/full
nohup caffeinate -i $PY gen_scenarios.py --model MiniMaxAI/MiniMax-M3.1-Flash --n 4800 --seed 101 \
  --out runs/full/minimax --cap-usd 8 --concurrency 24 >> runs/full/minimax.log 2>&1 &
nohup caffeinate -i $PY gen_scenarios.py --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --n 3200 --seed 202 \
  --out runs/full/deepseek --cap-usd 14 --concurrency 16 --max-tokens 16000 >> runs/full/deepseek.log 2>&1 &
echo "started; logs: runs/full/{minimax,deepseek}.log"
