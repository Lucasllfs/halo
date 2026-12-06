# genui: native generative UI for Inkling 2 Mini

Track `ft-inkling`. Goal: teach `thinkingmachines/Inkling-2-Mini` to answer chat requests with
[OpenUI Lang](https://github.com/thesysdev/openui) interfaces (cards, tables, charts, forms) from a one-line
trigger instead of the ~16.7k-token OpenUI system prompt, with UI quality at least that of the base model with
the full prompt, faithful to tool data, and without losing general abilities when the trigger is absent.

| Folder | What it holds |
|---|---|
| `prompt/` | Frozen OpenUI system prompt (chat library, inline mode) from pinned packages, library JSON schema, the trigger line |
| `tools/openui/` | Pinned Node project (`@openuidev/lang-core` 1.2.1, `react-ui` 0.20.3) that regenerates `prompt/` and bundles the validator |
| `eval/validator/` | `openui_validate.mjs` (esbuild bundle of lang-core's parser), Python wrapper, conformance test |
| `eval/metrics.py` | Deterministic metrics: validity, numeric fidelity, fact coverage, component fit, mode |
| `data/` | Taxonomy (`families.yaml`, train/eval split), scenario generator (Nebius) and cleaner, sampler (OpenRouter or vLLM), scoring, turn and replay builders, SFT assembly, contamination check, HF upload |
| `train/`, `demo/` | Training configs and demo (later sessions) |

Pipeline: scenarios (LLM, train families only) -> samples from Inkling 2 Mini with the full prompt ->
deterministic filters -> best sample per scenario -> SFT (LoRA on attention) with the trigger instead of the prompt.

Regenerate the prompt and validator:

```bash
cd genui/tools/openui && OPENUI_TELEMETRY_DISABLED=1 npm ci --ignore-scripts
node gen_prompt.mjs ../../prompt
NODE_PATH=$PWD/node_modules node node_modules/esbuild/bin/esbuild ../../eval/validator/src/validate.mjs \
  --bundle --platform=node --format=esm --target=node18 --minify --legal-comments=eof \
  --outfile=../../eval/validator/openui_validate.mjs
```

Costs: `COSTS.md`. Session reports: `S0_FUNDACAO.md`, ...
