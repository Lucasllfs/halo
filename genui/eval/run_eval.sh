#!/usr/bin/env bash
# UI eval: one command per model and seed. Scores the model behind VLLM_SERVER_URL on fresh items from the
# programmatic generator (gen_items.py) under the system-prompt configs, and writes JSON + markdown to
# genui/eval/runs/<label>/seed<seed>/. Resumable: run it again to fill in what a crash left out.
#
#   VLLM_SERVER_URL=http://localhost:8000/v1 bash genui/eval/run_eval.sh --label ours --seed 0 --configs trigger,none
#   VLLM_SERVER_URL=http://localhost:8000/v1 bash genui/eval/run_eval.sh --label base --seed 0
#
# Arguments go to run_eval.py (--help lists them). Defaults: all four configs (none, trigger, official, teacher),
# 396 items per seed, temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192, concurrency 64.
# Env: VLLM_SERVER_URL (required), VLLM_API_KEY (if the server needs one), VLLM_MODEL (default: first served model).
# The server: bash genui/eval/vllm_serve.sh (launch line, image pinned by digest).
#
# GPU: one Blackwell (RTX PRO 6000 or B200). The pinned vLLM image for Inkling 2 Mini ships kernels only for
# Blackwell (TORCH_CUDA_ARCH_LIST 10.0+PTX 10.3+PTX); on Hopper (H100/H200) vLLM stops at start-up with
# "no kernel image is available for execution on the device". The generic vLLM nightly
# vllm/vllm-openai:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4 (sm_90 included) served the model on an H200 with the
# same flags in a probe (genui/eval/hopper_probe/); reported numbers come from the pinned image on Blackwell.
# The eval client itself needs no GPU.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
exec "$PY" "$EVAL_DIR/run_eval.py" "$@"
