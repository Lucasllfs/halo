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

## Session S1 (06 Dec 2026): Inkling 2 Mini spike and sampling

GPU ran on Hugging Face Jobs (account `Lucasllfs`), since Modal refused GPU functions until a payment method is accepted. Hours are each job's started-to-finished time from the Jobs API, priced at the flavor's list price from `hf jobs hardware` on 06 Dec (h200 US$ 5.00/h, rtx-pro-6000 US$ 2.75/h, cpu-upgrade US$ 0.03/h, cpu-basic US$ 0.01/h): `python genui/tools/hfjobs_costs.py --since 2026-12-06 --end 6b15b79bdccc34da945aba05=2026-12-06T19:44:45+00:00 > genui/spike/hfjobs_costs.json`. The cancelled job has no end time in the API; its end is the last line of its log (`genui/spike/hfjobs/samp_full_1.log`). List price is an estimate; the HF billing page is the invoice.

| Job | Flavor | Purpose | Status | Hours | US$ (list) |
|---|---|---|---|---|---|
| `python-3-12-slim-ea9bfc4c` (`6b15abfa`) | cpu-basic | HF Jobs access check | COMPLETED | 0.0000 | 0.0000 |
| `genui-probe-vllm-image` (`6b15ace7`) | cpu-basic | vLLM image probe | COMPLETED | 0.0015 | 0.0000 |
| `genui-vllm_base_1` (`6b15ada4`) | h200 | vLLM base on H200 (fails: Blackwell-only kernels) | COMPLETED | 0.0400 | 0.2002 |
| `genui-halo_spike_1` (`6b15ada2`) | h200 | SFT toy + merge tests + HF log-probs | COMPLETED | 0.1338 | 0.6690 |
| `genui-arch-probe` (`6b15ae9a`) | cpu-upgrade | CUDA arch probe of the vLLM images | COMPLETED | 0.0051 | 0.0002 |
| `genui-arch-probe` (`6b15ae98`) | cpu-upgrade | CUDA arch probe of the vLLM images | COMPLETED | 0.0088 | 0.0003 |
| `genui-src-probe` (`6b15af10`) | cpu-upgrade | vLLM model source probe | COMPLETED | 0.0031 | 0.0001 |
| `genui-vllm_base_rtx6000_1` (`6b15af7e`) | rtx-pro-6000 | vLLM base: smoke, TTFT, throughput, DSpark | COMPLETED | 0.2918 | 0.8025 |
| `genui-halo_pref_2` (`6b15b010`) | h200 | DPO + offline GRPO toy runs | COMPLETED | 0.0505 | 0.2523 |
| `genui-vllm_merged_rtx6000_1` (`6b15b1c9`) | rtx-pro-6000 | vLLM merged: smoke + log-probs | COMPLETED | 0.1301 | 0.3578 |
| `genui-samp_pilot_1` (`6b15b374`) | rtx-pro-6000 | sampling pilot (50 per set) | COMPLETED | 0.2699 | 0.7422 |
| `genui-samp_full_1` (`6b15b79b`) | rtx-pro-6000 | sampling at concurrency 160, cancelled (KV cache full) | CANCELED | 0.2519 | 0.6927 |
| `genui-samp_full_1` (`6b15bb02`) | rtx-pro-6000 | sampling, full run | COMPLETED | 2.5053 | 6.8895 |

By flavor: rtx-pro-6000 3.4490 h, US$ 9.4847; h200 0.2243 h, US$ 1.1215; CPU 0.0185 h, US$ 0.0006.

Sampling (pilot + cancelled + full run): 3.0271 h of RTX PRO 6000, US$ 8.3244, against a cap of 3 h of H200 (US$ 15.00).

### Modal

CPU and memory only (model download to the Volume, name checks, dataset bake checks): US$ 0.1155 over 10 app runs, from `modal billing report --for today --json` (`genui/spike/modal_billing_2026-12-06.json`). Volume storage is not in that report.

### HuggingFace storage

Private bucket `hf://buckets/Lucasllfs/genui-runs` (job outputs: logs, samples and the toy SFT adapter; the merged checkpoint stayed on the job disk): storage only.

### Session total

US$ 10.72 at list price: HF Jobs 10.6067 + Modal 0.1155. No API spend: every sample came from the base model served on our own GPU.

## Session S2.5 (06–07 Dec 2026): richer data

Baseten Model APIs, from `genui/data/runs/rich_v2/baseten_ledger.jsonl` (tokens × the prices `/v1/models` listed). One minimal test call is not in the ledger.

| Use | Model | Calls | Tokens in / out | US$ |
|---|---|---|---|---|
| query and page-request writing | DeepSeek-V4-Flash-0731 | 274 | 274,030 / 249,298 | 0.0959 |
| scenario enrichment (cap 15) | DeepSeek-V4-Flash-0731 | 3,250 | 3,844,158 / 4,455,216 | 1.5854 |
| required facts of real scenarios | DeepSeek-V4-Flash-0731 | 2,021 | 2,804,395 / 89,949 | 0.3839 |
| design pilots and examples | DeepSeek-V4-Pro-0813 | 236 | 3,827,122 / 738,015 | 4.2682 |
| design pilots | Kimi-K3 | 24 | 382,584 / 26,586 | 1.3501 |
| design pilots | GLM-5.3 | 18 | 279,835 / 27,757 | 0.4044 |
| visual judge validation (cap 25) | Kimi-K3 | 69 | 301,912 / 11,044 | 1.0534 |
| **Total Baseten** | | | | **9.14** |

Firecrawl: **4,950 credits** of the 6,000 cap (`runs/rich_v2/firecrawl_ledger.jsonl`: searches, page scrapes and 19 credits of probes).

HF Jobs, RTX PRO 6000 at US$ 2.75/h (list price). The two cancelled jobs have no end time in the API; their end is the last timestamp in their logs.

| Job | Purpose | Status | Hours | US$ (list) |
|---|---|---|---|---|
| `genui-s25_ab` (`6b162806`) | A/B at 100 scenarios, cancelled to rebuild the v2 prompt | CANCELED | 0.2040 | 0.5609 |
| `genui-s25_ab` (`6b162afb`) | A/B at 100 scenarios, cancelled to shrink it | CANCELED | 0.0976 | 0.2683 |
| `genui-s25_ab` (`6b162c30`) | A/B at 40 scenarios | COMPLETED | 0.2181 | 0.5997 |
| `genui-s25_full` (`6b162fb0`) | full run with tool declarations, cancelled: prefix cache at 5% | CANCELED | 0.5868 | 1.6137 |
| `genui-s25_full` (`6b1637fb`) | full run without tool declarations, 17,108 answers | COMPLETED | 5.9703 | 16.4183 |

S2.5 GPU: 7.0768 h, US$ 19.46 (the two full-run jobs: 6.5571 h, US$ 18.03, under the 8 h cap). Session total at list price: US$ 28.60 (Baseten 9.14 + HF Jobs 19.46), plus the Firecrawl credits above.

## Session S2 (06 Dec 2026): eval baselines

From `tools/hfjobs_costs.py --since 2026-12-06T22:00:00 --end 6b15e371dccc34da945b7f33=2026-12-06T22:41:44+00:00` (list price; the cancelled job's end is its creation plus the 5m11s runtime `hf jobs ps` showed at cancel):

| Job | Flavor | What | h | US$ |
|---|---|---|---|---|
| `genui-eval_base_s0` (`6b15e371`) | rtx-pro-6000 | cancelled after 5 min (items regenerated) | 0.0846 | 0.2327 |
| `genui-eval_base_s0` (`6b15e4df`) | rtx-pro-6000 | base, seed 0, UI eval + general | 0.5174 | 1.4229 |
| `genui-eval_base_s12` (`6b15ece2`) | rtx-pro-6000 | base, seeds 1–2 | 0.8124 | 2.2341 |
| `genui-hopper-probe` (`6b15e509`) | h200 | vLLM nightly on H200 | 0.0402 | 0.2008 |

OpenRouter (dev pilots, deepinfra/fp4): US$ 0.0248 (key usage 9.4790 → 9.5038). By flavor: rtx-pro-6000 1.4144 h, US$ 3.8893; h200 0.0402 h, US$ 0.2008. S2 total US$ 4.1149 at list price.

## Session S3 (07 Dec 2026): SFT v1, smoke test, extra baselines

Nebius Token Factory, reasoning rewrite and decision check (cap US$ 2). Source: `data/results/sft_v1/rewrite_ledger.jsonl` (token counts times list price per model, 7,470 calls).

| Model | Tokens in / out | US$ |
|---|---|---|
| `openai/gpt-oss-120b` (editor) | 2,317,142 / 556,465 | 0.6815 |
| `Qwen3-30B-A3B-Instruct-2507` (fallback editor and judge) | 1,051,908 / 81,305 | 0.1296 |
| **Total in the ledger** | | **0.8111** |

One run was stopped to restart at higher concurrency and is not in the ledger: about US$ 0.02, an estimate.

HF Jobs (cap US$ 10), from `tools/hfjobs_costs.py --since 2026-12-07T13:00:00` (list price), saved in `data/results/sft_v1/hfjobs_costs.json`:

| Job | Flavor | What | h | US$ |
|---|---|---|---|---|
| `genui-eval_base_s3` (`6b16b91b`) | rtx-pro-6000 | render probe, `teacher_v2` and real-data baselines, 3 seeds | 1.0932 | 3.0063 |
| `genui-labels_v1` (`6b16c444`) | cpu-upgrade | label check with the release image's code (found the masked reasoning) | 0.0389 | 0.0012 |
| `genui-labels_v1_repo` (`6b16c548`) | cpu-upgrade | label check with this checkout (bug in the check for multi-call rows) | 0.0521 | 0.0016 |
| `genui-labels_v1_repo2` (`6b16c622`) | cpu-upgrade | label check, 0 problems | 0.0496 | 0.0015 |
| `genui-smoke_v1` (`6b16c6ee`) | h200 | 20 SFT steps | 0.0909 | 0.4543 |
| `genui-smoke_v1_vllm` (`6b16c916`) | rtx-pro-6000 | merge, vLLM, 25 requests | 0.1870 | 0.5141 |
| `genui-smoke_v1_200` (`6b16cc0d`) | h200 | 200 SFT steps (follow-up) | 0.2453 | 1.2265 |
| `genui-smoke_v1_200_vllm` (`6b16cf96`) | rtx-pro-6000 | merge, vLLM, same 25 requests | 0.1970 | 0.5418 |

S3 HF Jobs: US$ 5.7473 at list price (rtx-pro-6000 1.4772 h, h200 0.3362 h, cpu-upgrade 0.1406 h).

## S4

HF Jobs (cap US$ 40 for steps 1–5), from `tools/hfjobs_costs.py --since 2026-12-07T16:50:00 --end 6b16eb5dee3e16bc21afc170=2026-12-07T19:25:16+00:00` (list price), saved in `train/logs/hfjobs_costs_s4.json`:

| Job | Flavor | What | h | US$ |
|---|---|---|---|---|
| `genui-probe_base` (`6b16e640`) | rtx-pro-6000 | base probe, failed on a probe bug after vLLM came up | 0.1218 | 0.3350 |
| `genui-sft_check` (`6b16e6c5`) | h200 | `run_sft.sh` end to end, 4 steps | 0.3082 | 1.5410 |
| `genui-probe_base2` (`6b16e82b`) | rtx-pro-6000 | base probe, trigger and official | 0.4386 | 1.2062 |
| `genui-sft1` (`6b16eb5d`) | h200 | train 1, canceled at step 535 of 712 by the stop rule | 2.0421 | 10.2105 |
| `genui-probe_sft1_107` (`6b16f1da`) | rtx-pro-6000 | probe, checkpoint 107 | 0.3464 | 0.9527 |
| `genui-probe_sft1_214` (`6b16f780`) | rtx-pro-6000 | probe, checkpoint 214 | 0.3517 | 0.9672 |
| `genui-probe_sft1_321` (`6b16fd4c`) | rtx-pro-6000 | probe, checkpoint 321 | 0.3559 | 0.9786 |
| `genui-probe_sft1_428` (`6b1702dd`) | rtx-pro-6000 | probe, checkpoint 428 | 0.3582 | 0.9850 |
| `genui-sft1_resume428` (`6b172d08`) | h200 | train 1 resumed exactly from checkpoint 428 to step 712 | 1.1215 | 5.6076 |
| `genui-probe_sft1_535` (`6b173355`) | rtx-pro-6000 | probe, checkpoint 535 | 0.3651 | 1.0040 |
| `genui-probe_sft1_642` (`6b1756dd`) | rtx-pro-6000 | probe, checkpoint 642 | 0.3444 | 0.9472 |
| `genui-probe_sft1_712` (`6b1756e0`) | rtx-pro-6000 | probe, checkpoint 712 | 0.3453 | 0.9495 |
| `genui-probe_sft1_535_s12` (`6b175c43`) | rtx-pro-6000 | probe seeds 1 and 2, checkpoint 535 | 0.4208 | 1.1572 |
| `genui-probe_sft1_642_s12` (`6b175c48`) | rtx-pro-6000 | probe seeds 1 and 2, checkpoint 642 | 0.4209 | 1.1574 |
| `genui-probe_sft1_712_s12` (`6b175c50`) | rtx-pro-6000 | probe seeds 1 and 2, checkpoint 712 | 0.4142 | 1.1392 |
| `genui-general_sft1_642` (`6b1762c8`) | rtx-pro-6000 | general suite, checkpoint 642, seed 0 | 0.4129 | 1.1355 |

S4 steps 1–5: US$ 30.2738 at list price (rtx-pro-6000 4.6962 h, h200 3.4718 h).

### S4 DPO round (cap +US$ 30 of GPU, Nebius ≤ US$ 3)

HF Jobs, from `tools/hfjobs_costs.py --since 2026-12-08T12:50:00` with the canceled jobs' ends in `train/logs/hfjobs_costs_dpo.cmd` (a canceled job's end is the creation time of the job launched in its place, read from the id; the pool job's end is the cancel time in its log), list price, saved in `train/logs/hfjobs_costs_dpo.json`:

| Job | Flavor | What | h | US$ |
|---|---|---|---|---|
| `genui-general_sft1_642_s12` (`6b17ff76`) | rtx-pro-6000 | general suite, checkpoint 642, seeds 1 and 2 | 0.5614 | 1.5439 |
| `genui-probe_base_official_s12` (`6b17ff7a`) | rtx-pro-6000 | probe, base + official prompt, seeds 1 and 2 | 0.4604 | 1.2660 |
| `genui-dpo_pool642` (`6b1800a8`) | rtx-pro-6000 | 642, train scenarios with trigger (rules a, b), failed at start: item path relative to the job's working directory | 0.2099 | 0.5771 |
| `genui-dpo_poolbase` (`6b1800ac`) | rtx-pro-6000 | base, replay without trigger (rule d), canceled before sampling | 0.0121 | 0.0333 |
| `genui-dpo_poolbase` (`6b1800dd`) | rtx-pro-6000 | base, replay without trigger (rule d), failed at start: item path relative to the job's working directory | 0.1978 | 0.5441 |
| `genui-dpo_rare642` (`6b18036d`) | rtx-pro-6000 | 642, rare-component scenarios (rule c), canceled: launched with the relative item path | 0.2127 | 0.5849 |
| `genui-dpo_rareteacher` (`6b180372`) | rtx-pro-6000 | base + teacher_prompt_v2, rare-component scenarios (rule c), failed at start: item path relative to the job's working directory | 0.1937 | 0.5326 |
| `genui-dpo_pool642` (`6b180412`) | rtx-pro-6000 | 642, train scenarios with trigger (rules a, b), failed at start: item path relative to the job's working directory | 0.2140 | 0.5885 |
| `genui-dpo_poolbase` (`6b18041a`) | rtx-pro-6000 | base, replay without trigger (rule d), failed at start: item path relative to the job's working directory | 0.1937 | 0.5326 |
| `genui-dpo_smoke` (`6b1804a3`) | h200 | DPO smoke, failed: Halo's DPO templates every pair, text pairs refused | 0.0250 | 0.1251 |
| `genui-dpo_pairs_check_smoke` (`6b18058e`) | cpu-upgrade | tools/check_pairs.py on 140 throwaway pairs | 0.0215 | 0.0006 |
| `genui-dpo_smoke2` (`6b180637`) | h200 | DPO smoke, 6 steps on throwaway pairs | 0.0769 | 0.3846 |
| `genui-dpo_rare642` (`6b180671`) | rtx-pro-6000 | 642, rare-component scenarios (rule c), canceled: launched with the relative item path | 0.1040 | 0.2861 |
| `genui-dpo_rareteacher` (`6b180677`) | rtx-pro-6000 | base + teacher_prompt_v2, rare-component scenarios (rule c), canceled: launched with the relative item path | 0.1024 | 0.2817 |
| `genui-dpo_poolbase` (`6b1807ee`) | rtx-pro-6000 | base, replay without trigger (rule d) | 0.4679 | 1.2867 |
| `genui-dpo_rareteacher` (`6b1807f2`) | rtx-pro-6000 | base + teacher_prompt_v2, rare-component scenarios (rule c) | 0.7437 | 2.0452 |
| `genui-dpo_pool642` (`6b1807fc`) | rtx-pro-6000 | 642, train scenarios with trigger (rules a, b), canceled at 14:39 UTC by the budget cut (4,202 of 8,651 answered) | 1.0329 | 2.8405 |
| `genui-dpo_rare642` (`6b180807`) | rtx-pro-6000 | 642, rare-component scenarios (rule c) | 0.5354 | 1.4724 |
| `genui-dpo_replay642` (`6b180fdb`) | rtx-pro-6000 | 642, replay without trigger (rule d) | 0.4962 | 1.3647 |
| `genui-dpo_v1_pairs_check` (`6b181935`) | cpu-upgrade | tools/check_pairs.py on the 1,200 dpo_v1 pairs | 0.0279 | 0.0008 |
| `genui-dpo1` (`6b1819d7`) | h200 | DPO, out of memory at step ~105 (max_length 8192) | 0.6299 | 3.1497 |
| `genui-dpo2` (`6b182328`) | h200 | DPO, 147 steps (max_length 6144) | 0.8494 | 4.2472 |
| `genui-eval_dpo2` (`6b182f36`) | rtx-pro-6000 | probe and general suite, 3 seeds each, 642 + dpo2 | 0.9619 | 2.6452 |

DPO round: US$ 26.3335 at list price (rtx-pro-6000 6.7001 h, h200 1.5812 h, cpu-upgrade 0.0494 h), of which US$ 2.8099 is the noise check (the first two rows).

Nebius (rare-component scenarios, `data/gen_scenarios.py`, MiniMax-M3.1-Flash): US$ 0.6184 (`data/runs/rare_v1.log`) + US$ 0.3105 for the second batch (cumulative US$ 0.9289 in `data/runs/rare_v1_b.log`) = US$ 0.9289.

## S4 final (08 Dec 2026): repro, upload, final eval, demo recording

Cap US$ 15 of GPU. From `tools/hfjobs_costs.py --since 2026-12-08T19:00:00` (list price), saved in `train/logs/hfjobs_costs_final.json`:

| Job | Flavor | What | h | US$ |
|---|---|---|---|---|
| `genui-repro_final` (`6b1859ce`) | h200 | failed before training: non-empty `output_dir` | 0.0206 | 0.1032 |
| `genui-repro_final` (`6b185b2a`) | h200 | two 10-step reruns, merge of checkpoint-642, private upload | 0.3403 | 1.7013 |
| `genui-final_642` (`6b186020`) | rtx-pro-6000 | final eval and demo recording | 1.0297 | 2.8316 |

Total US$ 4.6361 at list price. No API spend.

## Totals by platform (S5, 08 Dec 2026)

Sums of the session figures above; HF Jobs is at list price.

| Platform | Hours | US$ | Sessions summed |
|---|---|---|---|
| HF Jobs, RTX PRO 6000 | 25.84 | | S1, S2, S2.5, S3, S4, DPO round, S4 final |
| HF Jobs, H200 | 6.01 | | S1, S2, S3, S4, DPO round, S4 final |
| HF Jobs, CPU | 0.21 | | S1, S3, DPO round |
| HF Jobs, all flavors | | 101.15 | 10.6067 + 4.0901 + 19.46 + 5.7473 + 30.2738 + 26.3335 + 4.6361 |
| Nebius Token Factory | | 18.79 | 17.05 + 0.8111 + 0.9289 (about 0.02 more is not in a ledger) |
| OpenRouter | | 9.50 | 9.47 + 0.0248 + 0.0006 (S5 text-only demo answers) |
| Baseten | | 9.14 | S2.5 |
| Modal (CPU and memory) | | 0.12 | S1 (0.1155) |
| Firecrawl | | | 4,950 credits, S2.5 |

S5 (writeup site, static HF Space): no GPU. One paid API run, text-only answers for the demo on OpenRouter,
US$ 0.0006 by the key's daily usage (`demo/text_only.json`, `demo/showcase.json`).
