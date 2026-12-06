#!/usr/bin/env bash
# Does a generic vLLM nightly image (all CUDA archs) serve Inkling 2 Mini on Hopper? Runs inside the image on one H200.
set -x
OUT=/outputs/hopper_probe_$(date +%s); mkdir -p $OUT
python3 -c "import torch, vllm; print('vllm', vllm.__version__, 'archs', torch.cuda.get_arch_list(), torch.cuda.get_device_name())" 2>&1 | tee $OUT/versions.txt
python3 -c "from huggingface_hub import snapshot_download as s; s('thinkingmachines/Inkling-2-Mini', revision='fcd43a4241eb71e9f56f5f4d4bb125438cc613d9', local_dir='/tmp/m', max_workers=16)"
vllm serve /tmp/m --served-model-name inkling-2-mini --port 8000 --reasoning-parser inkling --tool-call-parser inkling \
  --enable-auto-tool-choice --max-model-len 65536 --gpu-memory-utilization 0.92 --seed 0 --enable-prefix-caching > $OUT/vllm.log 2>&1 &
for i in $(seq 1 180); do curl -sf localhost:8000/health && break; kill -0 $! || break; sleep 5; done
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"In one sentence, what is a mixture-of-experts model?"}],"max_tokens":512,"reasoning_effort":"low"}' | tee $OUT/chat.json
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is the weather in Lisbon right now?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"max_tokens":512,"reasoning_effort":"low"}' | tee $OUT/tool.json
tail -40 $OUT/vllm.log
