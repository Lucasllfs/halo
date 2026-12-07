#!/usr/bin/env bash
# serve_and_eval.py step: send the smoke requests staged under /genui/smoke. Takes --out-root like the eval scripts.
set -euo pipefail
[ "$1" = "--out-root" ]
HERE="$(dirname "${BASH_SOURCE[0]}")"
exec python3 "$HERE/smoke_requests.py" send --requests "$HERE/../smoke/requests.jsonl" --out "$2/responses.jsonl"
