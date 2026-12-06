#!/usr/bin/env bash
# The vLLM launch line every eval number comes from. Run it inside the upstream vLLM image pinned by digest
# (the Inkling 2 Mini build, amd64; the eval may serve from an upstream image pinned by digest):
#
#   docker run --gpus all --ipc=host -p 8000:8000 -v "$PWD:/w" -w /w \
#     vllm/vllm-openai@sha256:a485440c62099c39659a7b723636073ed726dcb41f94cf6326e16af3a1d6f6bc \
#     bash genui/eval/vllm_serve.sh
#
# MODEL: the base release or our checkpoint (a Hub ID or a local path). REVISION pins the Hub commit.
# Then: VLLM_SERVER_URL=http://localhost:8000/v1 bash genui/eval/run_eval.sh --label <base|ours> --seed <s>
#
# GPU: one Blackwell (RTX PRO 6000 or B200). The pinned vLLM image for Inkling 2 Mini ships kernels only for
# Blackwell (TORCH_CUDA_ARCH_LIST 10.0+PTX 10.3+PTX); on Hopper (H100/H200) vLLM stops at start-up with
# "no kernel image is available for execution on the device". The generic vLLM nightly
# vllm/vllm-openai:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4 (sm_90 included) served the model on an H200 with the
# same flags in a probe (genui/eval/hopper_probe/); reported numbers come from the pinned image on Blackwell.
# The eval client itself needs no GPU.
set -euo pipefail
MODEL=${MODEL:-thinkingmachines/Inkling-2-Mini}
REVISION=${REVISION-fcd43a4241eb71e9f56f5f4d4bb125438cc613d9}  # base release commit; set REVISION= for a local path
PREFIX_CACHING=${PREFIX_CACHING:-1}
exec vllm serve "$MODEL" ${REVISION:+--revision "$REVISION"} \
  --served-model-name "${SERVED_NAME:-inkling-2-mini}" --host 0.0.0.0 --port "${PORT:-8000}" \
  --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice \
  --max-model-len 65536 --gpu-memory-utilization 0.92 --seed 0 \
  $([ "$PREFIX_CACHING" = 1 ] && echo --enable-prefix-caching || echo --no-enable-prefix-caching)
