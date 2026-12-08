#!/usr/bin/env bash
# serve_and_eval.py step: the demo recording against the model behind VLLM_SERVER_URL (arguments go to record.py).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../eval" && pwd)/env.sh"
exec "$PY" "$(dirname "${BASH_SOURCE[0]}")/record.py" "$@"
