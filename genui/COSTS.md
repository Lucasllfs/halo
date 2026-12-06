# Costs

Every paid call, from the run logs. Nebius: tokens from each response's `usage` × the price that `/v1/models?verbose=true` listed at run time (US$ per 1M tokens, input/output). OpenRouter: the `usage.cost` the API returned per request. Per-file totals come from `python genui/tools/cost_report.py genui/data/runs` (rows copied into a pilot subset file count once). Run folders are in the private HF dataset `Lucasllfs/inkling-ui-data`, not in git.

## Session S0 (05–06 Dec 2026)

### Nebius Token Factory: scenario generation

| Run (`genui/data/runs/...`) | Model | Price in/out | Requests | Tokens in / out | US$ |
|---|---|---|---|---|---|
| `pilot/MiniMax-M3.1-Flash`, `pilot/minimax_v2` | MiniMaxAI/MiniMax-M3.1-Flash | 0.15 / 0.6 | 18 | 20,124 / 53,752 | 0.0352 |
| `pilot/DeepSeek-V4.1-Flash-1017` | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 0.3 / 1.2 | 12 | 11,529 / 82,119 | 0.1020 |
| `pilot/GLM-5.3-Flash` | zai-org/GLM-5.3-Flash | 0.15 / 0.5 | 12 | 11,216 / 119,922 | 0.0616 |
| `pilot/topup_MiniMax-M3` | MiniMaxAI/MiniMax-M3 | 0.3 / 1.2 | 6 | 6,826 / 15,773 | 0.0210 |
| `pilot/topup_nemotron-3-super-120b-a12b` | nvidia/nemotron-3-super-120b-a12b | 0.3 / 0.9 | 6 | 6,254 / 60,110 | 0.0560 |
| `full/minimax` | MiniMaxAI/MiniMax-M3.1-Flash | 0.15 / 0.6 | 1,819 | 2,123,816 / 6,661,212 | 4.3153 |
| `full/deepseek` | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 0.3 / 1.2 | 822 | 828,835 / 6,085,780 | 7.5516 |
| `full/nemotron` | nvidia/nemotron-3-super-120b-a12b | 0.3 / 0.9 | 604 | 629,444 / 5,244,712 | 4.9091 |
| **Total Nebius** | | | 3,299 | 3,638,044 / 18,323,380 | **17.05** |

Per model (all runs): MiniMax-M3.1-Flash 2,143,940 / 6,714,964 tokens, US$ 4.3505; DeepSeek-V4.1-Flash 840,364 / 6,167,899, US$ 7.6536; Nemotron-3-Super 635,698 / 5,304,822, US$ 4.9650 (`runs/cost_report.json`). Cap for the full run was US$ 25.

### OpenRouter: Inkling 2 Mini (`thinkingmachines/inkling-2-mini`), pinned provider, no fallbacks

| Run (`genui/data/runs/...`) | Endpoint | What | Requests | US$ |
|---|---|---|---|---|
| `sample_pilot/full_prompt_{none,low}.jsonl` | primeintellect/fp4 | sampling pilot, official prompt, 100 scenarios × 4 × 2 efforts | 800 | 0.6080 |
| `sample_pilot/{trigger,nosystem}_low.jsonl` | primeintellect/fp4 | base-model baselines (trigger only, no system) | 400 | 0.0624 |
| `sample_pilot/smoke*.jsonl` | fp4 / flex | smoke tests | 8 | 0.0053 |
| `samples/full_prompt_low_flex.jsonl` (+ its 100-row copy `sample_pilot/official_ab_100.jsonl`) | primeintellect/flex | official prompt, first 1,309 scenarios (stopped for the teacher prompt) | 1,309 | 0.6788 |
| `sample_pilot/teacher_v1_low_flex.jsonl` | primeintellect/flex | teacher-prompt A/B, 100 paired scenarios | 100 | 0.0477 |
| `samples/teacher_v1_low_flex.jsonl` | primeintellect/flex | teacher samples, all 8,433 scenarios | 8,433 | 5.2546 |
| `samples/teacher_v1_retry1_low_flex.jsonl` | primeintellect/flex | second sample for unpassed scenarios (stopped at its US$ 1.4 cap) | 2,165 | 1.4192 |
| `turns/toolcall_low_flex.jsonl` | primeintellect/flex | tool-call turns in UI mode | 700 | 0.4012 |
| `turns/followup_low_flex.jsonl` | primeintellect/flex | follow-up turns | 1,085 | 0.6580 |
| `replay/responses_high_flex.jsonl` | primeintellect/flex | no-trigger replay, effort high | 1,600 | 0.3306 |
| **Total OpenRouter** | | | 16,600 | **9.47** |

The key's own counter read US$ 9.479 used of its US$ 10 limit at the end of the session.

### HuggingFace

Private dataset `Lucasllfs/inkling-ui-data` (202 MB): storage only, no compute.

### Session total

US$ 26.52 in API spend (Nebius 17.05 + OpenRouter 9.47). No GPU time.
