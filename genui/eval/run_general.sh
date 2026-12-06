#!/usr/bin/env bash
# General-ability suite without the trigger (IFEval, MMLU-Pro 500, GSM8K 500, BFCL subset 300): base vs ours, to
# show the fine-tune does not regress. Same server and sampling as run_eval.sh; outputs in
# genui/eval/runs/<label>/general_seed<seed>/.
#
#   VLLM_SERVER_URL=http://localhost:8000/v1 bash genui/eval/run_general.sh --label ours --seed 0
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
exec "$PY" "$EVAL_DIR/general/run_general.py" "$@"
