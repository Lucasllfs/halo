#!/usr/bin/env bash
# serve_and_eval.py step: the validation probe against the model behind VLLM_SERVER_URL (arguments go to run_probe.py).
#   VLLM_SERVER_URL=http://localhost:8000/v1 bash genui/train/probe/run_probe.sh --label ckpt-100 --configs trigger --out-root R
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../eval" && pwd)/env.sh"
exec "$PY" "$(dirname "${BASH_SOURCE[0]}")/run_probe.py" "$@"
