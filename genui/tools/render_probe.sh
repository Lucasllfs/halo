#!/usr/bin/env bash
# serve_and_eval.py step: record what the server renders (render_probe.py). Takes --out-root like the eval scripts.
set -euo pipefail
[ "$1" = "--out-root" ]
exec python3 "$(dirname "${BASH_SOURCE[0]}")/render_probe.py" --server "$VLLM_SERVER_URL" --model "$VLLM_MODEL" --out "$2/render_probe.json"
