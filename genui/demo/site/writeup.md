## 1. What and why

Chat with a model is still mostly a column of text. That is changing in the large hosted products. In October 2026 OpenAI shipped [Intelligent UI](https://openai.com/index/gpt-6-for-everyone/) in ChatGPT, where an answer can be an interactive diagram, a chart or a form built from a component library. Google Research [reported](https://research.google/blog/generative-ui-a-rich-custom-visual-interactive-user-experience-for-any-prompt/) that human raters strongly prefer generated interfaces to standard LLM output, when generation speed is ignored.

I wanted that experience on a model you run yourself. It is a different way of using an AI, and it should not depend on whose servers you rent.

### What changes for the person asking

- Five hotels arrive as cards you can compare, with price, distance and rating in the same place on each.
- A month of numbers arrives as a chart, with the peak and the drop visible at a glance.
- A quiz arrives as options to click, and a trip as one tab per day.
- A one-line question still gets a one-line answer.

### Why the long prompt is the wrong way to get there locally

[OpenUI](https://github.com/thesysdev/openui) can give any model this behaviour. It sends the component library as a system prompt, 16,660 tokens with the pinned packages, on every request. On a model you host, that has three costs.

- **Prefill.** On the base model, served on one RTX PRO 6000, the median time to first token was 0.808 s with the official prompt and prefix caching off, and 0.043 s with an 18-token line (21 sequential requests each). With prefix caching on, the long prompt came down to 0.076 s.
- **Context.** The 16,660 tokens are taken before the user types a word, and the window of a local model is limited by your own memory.
- **Noise.** Long inputs can hurt a model by their length alone. [Du et al. (2025)](https://arxiv.org/abs/2510.05381) measured drops of 13.9% to 85% across five models as inputs grew inside their stated limits. Llama-3.1-8B lost 24.2% on MMLU at 30K tokens. [Liu et al. (2023)](https://arxiv.org/abs/2307.03172) showed that models use the middle of a long context worst. I did not measure this effect on Inkling 2 Mini, and the long prompt works well on my eval. A one-line prompt takes the exposure away.

So the fine-tune moves the library out of the prompt and into the weights. One line turns interfaces on:

```
OpenUI mode: when an interface helps, answer with an openui-lang block.
```

- **Base model:** `thinkingmachines/Inkling-2-Mini`, revision `fcd43a42`.
- **Task:** with the line, answer with openui-lang when an interface helps and in text when it does not, and call tools as before. Without the line, behave as the base chat model.
- **Use:** a local chat or agent front end that shows tool results as interfaces, in English or Portuguese.

**The result.** With 18 tokens the fine-tune is on par with the base model carrying 16,660: UI Score 0.7481 and 0.7549 on generated items, a difference inside the spread across seeds. On items built from real search results it is ahead, 0.8194 against 0.6065. With the same 18 tokens and no fine-tune, the base model scores 0.0598.

## 2. Method

### Data

The final set has 12,199 rows (11,561 train, 638 validation), 10,679 in English and 1,520 in Portuguese.

| Origin | What it is | Rows kept |
|---|---|---|
| Synthetic scenarios | 8,640 generated, 8,433 after cleaning (MiniMax-M3.1-Flash 3,769, DeepSeek-V4.1-Flash 3,034, Nemotron-3-Super 1,630) | with the next row |
| Answers from the base model | Inkling 2 Mini with a long teacher prompt wrote the targets (self-distillation) | 6,233 + 2,110 from two rounds |
| Real and enriched data | 1,538 train scenarios from Firecrawl searches and pages, 2,748 synthetic ones enriched with DeepSeek-V4-Flash | 3,856 |
| No-trigger replay | smoltalk prompts and native tool calls, answered by the base model at effort high | 2,403 (19.7%, inside the totals above) |

| Row type | Rows |
|---|---|
| UI, first turn | 7,238 |
| Text answer with the trigger | 976 |
| Tool call with the trigger | 671 |
| Follow-up (edit, question, click, form) | 911 |
| Replay without the trigger | 2,403 |

The teacher prompts are not the official prompt. `teacher_prompt_v1` is the official prompt plus three chat-app rules (when to use UI, always fence it, never invent data). `teacher_prompt_v2` adds style rules and 12 example interfaces, selected by code from 55 that I picked among DeepSeek-V4-Pro drafts, 37.2 thousand tokens in total. Generation with v2 did not declare the tools in the request. The eval baseline is the plain official prompt.

**Choosing a target.** One answer per scenario, taken from those that pass deterministic filters: right mode (UI or text), parses with the OpenUI parser, numeric fidelity of at least 0.95, URLs only from the conversation, fact coverage and component fit of at least 0.5, ends with `stop`, no tool call, no leaked reasoning. Among those, the tie-break is: uses an image when the data has one, shows more of the result records, higher coverage, more distinct components, higher score, reasoning that does not cite the prompt, shorter answer. A target also has reasoning and no self-correction in its text.

**Cleaning.** Four request families never appear in training (recipes, quizzes, package tracking, sports statistics) and are used as held-out families in the eval. Dropped: 6 rows over 8,192 tokens, 6 recipe rows, 1 tracking row, 1 row with a URL from a real eval item, and 2 scenarios flagged by the duplicate check against the eval. After that, the check against generator seeds 0 to 2 and the real items flags 0 items.

**Rewritten reasoning.** Every row trains the reasoning as well as the answer. In 2,491 rows the teacher's reasoning pointed at its long prompt, which the student never sees, so it was rewritten: 1,922 with gpt-oss-120b, 191 with Qwen3-30B-A3B, 199 by regex only, 144 by removing the sentences that cited it, 34 by removing them and adding one sentence with the decision, and 1 with a fixed sentence. A rewrite was accepted only if a second model read the same decision (UI, text or tool) in it. The final audit finds 0 rows that cite the rules.

### Recipe

SFT with [Halo](https://github.com/whitecircle/halo) from the `competition` branch at `71fadc48`, on one H200. `halo/` and `scripts/` are unchanged.

| Setting | Value |
|---|---|
| Adapter | LoRA r32, alpha 64, on the text attention only (`q_proj`, `k_proj`, `v_proj`, `relative_position_bias`, `o_proj`) |
| Learning rate | 2e-4, cosine, 3% warmup |
| Epochs | 1 (712 steps); the model is the checkpoint at step 642 |
| Batch | packed rows of 8,192 tokens, batch 1 with gradient accumulation 4 |
| Loss mask | final turn only, reasoning included |
| Seed | 42 |

Training has to use the checkout's Halo. In the `hopper-1.3.0` image's own copy only the last part of an Inkling turn enters the loss, so the reasoning is masked in all 12,199 rows.

**Why attention only, and a merge.** The release stores the routed experts quantized (NVFP4 and MXFP8) and the attention in BF16. A LoRA on attention can be folded back into the BF16 tensors and nothing else has to change, so vLLM serves the result like the release. The merge tool rewrites only those byte ranges: with a zeroed adapter 15 of 15 files are identical, and for the final model 1,178 tensors are identical and 120 are merged. In a 20-step test the merged model kept 99.3% of the adapter's log-probability gain in transformers and 101.3% in vLLM.

### Choosing the checkpoint

I fixed the rules before probing any trained checkpoint. The probe is 240 validation rows (150 UI, 22 text, 18 tool call, 20 follow-ups, 30 without the trigger) and no eval item. Choose the highest probe UI Score, provided the UI/text/tool decision and the no-trigger behaviour do not get worse than the previous checkpoint by more than one sample of noise. Stop if valid UI is under 50% at about 45% of the epoch, or does not rise between two checkpoints.

The stop rule fired at step 428 on a difference within the noise of one sample (valid UI went from 121 to 118 of 150) while validation loss still fell. I overrode it and resumed from 428 to the end of the epoch. The resume was exact: the gradient norm matched the cancelled run in all 22 shared log records.

| Probe, 3 seeds | base + official | step 535 | step 642 | step 712 |
|---|---|---|---|---|
| UI Score | 0.759 ± 0.034 | 0.780 ± 0.005 | **0.793 ± 0.013** | 0.784 ± 0.013 |
| Valid UI (of 150) | 114.0 ± 6.2 | 123.0 ± 1.0 | 124.0 ± 1.0 | 124.7 ± 2.9 |
| Decision (of 210) | 180.3 ± 4.0 | 192.0 ± 1.0 | 194.7 ± 1.5 | 192.3 ± 3.1 |

## 3. Results

### The score

UI Score is a deterministic score of my own, from 0 to 1 per item. A UI item answered without UI, or with a program the OpenUI parser rejects, scores 0. Otherwise it is the mean of validity, numeric fidelity, fact coverage, component fit and URL fidelity, where they apply. A text item scores 1 when answered without OpenUI. No LLM judge is used. The validity gate was added on 7 December, before any trained model existed, and the base numbers were rescored from the saved answers.

The model was frozen before the final eval. Sampling for every row below: temperature 0.8, top_p 0.95, reasoning effort low, vLLM on one RTX PRO 6000.

<!-- chart:uiscore -->

### Generator items, seeds 0, 1 and 2

396 items per seed, 300 from families seen in training and 96 from the four held out. Mean ± standard deviation across seeds.

| | base, trigger | base, official prompt | fine-tune, trigger |
|---|---|---|---|
| UI Score | 0.0598 ± 0.0014 | 0.7549 ± 0.0128 | 0.7481 ± 0.0310 |
| Seen families | 0.079 ± 0.002 | 0.750 ± 0.015 | 0.800 ± 0.031 |
| Held-out families | 0.000 ± 0.000 | 0.772 ± 0.008 | 0.585 ± 0.035 |
| Valid, of the UIs written | 0.000 ± 0.000 | 0.960 ± 0.023 | 0.824 ± 0.025 |
| Mode decision | 0.215 ± 0.022 | 0.822 ± 0.015 | 0.933 ± 0.016 |
| Fact coverage, given UI | 0.582 ± 0.047 | 0.953 ± 0.010 | 0.966 ± 0.003 |
| Numeric fidelity, given UI | n/a | 0.983 ± 0.003 | 0.987 ± 0.003 |
| Component fit, given UI | 0.000 ± 0.000 | 0.882 ± 0.030 | 0.850 ± 0.009 |

Per seed, the fine-tune scored 0.7836, 0.7339 and 0.7267, and the base with the official prompt 0.7604, 0.7640 and 0.7403.

<!-- chart:validity -->

<!-- chart:decision -->

The room left to improve is in request families held out of training and in validity. By family, against the long prompt:  quizzes and flashcards, 0.141 against 0.782. Package tracking is 0.562 against 0.898. Recipes (0.773 against 0.581) and sports statistics (0.862 against 0.826) go the other way. Among seen families the largest losses are forms (0.319 against 0.792), travel itineraries (0.657 against 0.944) and charts from pasted data (0.609 against 0.826).

For reference, `teacher_prompt_v2`, a prompt with worked examples (a median of 37,611 prompt tokens), takes the base model to 0.895 ± 0.012 on these items.

### Items from real data

150 items built from Firecrawl searches and pages, all expecting UI, from families the training also has. Their URLs are not in training. Three sampling seeds on the same items.

| | base, trigger | base, official prompt | base, teacher_v2 | fine-tune, trigger |
|---|---|---|---|---|
| UI Score | 0.0000 ± 0.0000 | 0.6065 ± 0.0068 | 0.7138 ± 0.0209 | 0.8194 ± 0.0267 |

### A new seed of the generator

Generator seed 20261213 was fixed before any answer to it existed. One run of each, with a 95% bootstrap interval.

| | base, trigger | base, official prompt | fine-tune, trigger |
|---|---|---|---|
| UI Score | 0.0606 | 0.7557 (0.7145 to 0.7933) | 0.7105 (0.6719 to 0.7543) |
| Seen / held out | 0.080 / 0.000 | 0.740 / 0.806 | 0.773 / 0.514 |
| Prompt tokens, median | 369 | 17,011 | 369 |

The intervals of the fine-tune and the long prompt overlap. The duplicate check against all 13,375 training rows flags 0 of the 396 items (highest 5-gram Jaccard 0.1667).

### Prompt tokens and time to first token

<!-- chart:tokens -->

In a recording of 64 requests drawn before any answer existed (`genui/demo/examples.json`; one request at a time, prefix caching on, which favours the long prompt), the medians over the 61 requests with a system prompt were:

| | base, official prompt | fine-tune, trigger |
|---|---|---|
| Time to first token | 0.115 s | 0.043 s |
| Total latency | 6.84 s | 6.98 s |
| Input tokens | 17,121 | 479 |
| Output tokens | 814 | 932 |

The first token arrives sooner. The whole answer does not, because the fine-tune writes more.

### General suite, without the trigger

Three seeds. IFEval is complete (541 items). MMLU-Pro and GSM8K are 500 items each, BFCL 300 with a simplified check of mine.

<!-- chart:general -->

| | base | fine-tune | difference |
|---|---|---|---|
| IFEval prompt strict | 0.9100 ± 0.0084 | 0.8971 ± 0.0074 | −0.0129 |
| MMLU-Pro | 0.8273 ± 0.0061 | 0.8160 ± 0.0072 | −0.0113 |
| GSM8K | 0.9700 ± 0.0035 | 0.9740 ± 0.0020 | +0.0040 |
| BFCL | 0.8533 ± 0.0088 | 0.8222 ± 0.0096 | −0.0311 |

IFEval, MMLU-Pro and BFCL drop by more than the base model's spread across seeds. What the logs show:

- Answers got longer, so more of them hit the 4,096-token limit. On MMLU-Pro the share cut is 0.032 in all three seeds against 0.024, 0.016 and 0.022 for the base, and the mean answer grew from 667–691 to 748–760 tokens. In seed 0 all 16 cut answers are wrong: long reasoning on engineering and physics items, with no repetition loop at the end.
- On IFEval the share cut is 0.022, 0.024 and 0.026 against 0.015, 0.013 and 0.009.
- On BFCL seed 0 the loss is concentrated in `parallel_multiple` (0.84 for the base, 0.78 for the fine-tune).

I did not test what causes the longer reasoning.

### A DPO round that did not help

I then ran DPO on top of the step-642 model, with an acceptance rule fixed beforehand. The DPO model would replace it only if probe UI Score, valid UI and decision are all at least as good, and no general score falls beyond the noise. The 1,176 pairs were: 542 corrections (the model's own invalid or wrong-mode answer rejected), 470 richness pairs (a richer valid target chosen), 42 for rare components and 122 anchors without the trigger. Loss `sigmoid` plus `sft` at weights 1.0 and 0.2, beta 0.1, learning rate 5e-6, one epoch, 147 steps.

| Probe, 3 seeds | step 642 | after DPO |
|---|---|---|
| UI Score | 0.793 ± 0.013 | 0.775 ± 0.016 |
| Valid UI (of 150) | 124.0 ± 1.0 | 121.3 ± 1.2 |
| Decision (of 210) | 194.7 ± 1.5 | 196.0 ± 2.6 |

| General suite | step 642 | after DPO |
|---|---|---|
| IFEval | 0.8971 | 0.8909 |
| MMLU-Pro | 0.8160 | 0.8160 |
| GSM8K | 0.9740 | 0.9727 |
| BFCL | 0.8222 | 0.8233 |

It failed the rule and the submitted model is the SFT one. Over three seeds the DPO model wrote 63 invalid UIs where the SFT model wrote 48, mostly type mismatches (153 against 109). My hypothesis, not tested: the richness pairs, 40% of the set, pull toward larger interfaces, and each extra argument is one more chance to get a type wrong. A run without them would test it.

## 4. Limitations

- On request families held out of training the fine-tune is below the long prompt (0.585 against 0.772).
- Of the UIs it writes on generator items, a share of 0.824 parses, against 0.960 for the base with the full prompt.
- Without the trigger, IFEval, MMLU-Pro and BFCL are slightly lower than the base model.
- The UI Score is a heuristic of mine. Fact coverage and component fit are approximations, and component fit uses the same classes as the training filter. There is no human preference study.
- The eval scores parsed programs and never renders them. In a separate recording of 64 requests, the renderer reported errors in 3 of the fine-tune's interfaces. The demo on this page shows ten hand-picked answers.
- The generator, the training pipeline and the scorer have the same author.
- Not tested: languages other than English and Portuguese, reasoning effort other than low for UI, long multi-turn chats.
- Serving on the pinned vLLM image needs a Blackwell GPU.
- The full 712-step run was not repeated from scratch. A 10-step rerun from a clean checkout matched the original loss, gradient norm and learning rate in every printed digit.

## 5. How to reproduce

Code, configs, data pipeline and eval are in `genui/` of the [Halo fork](https://github.com/Lucasllfs/halo), branch `ft-inkling-genui`. Model (LoRA adapter): [Lucasllfs/inkling-2-mini-intelligent-ui](https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui). Data: [Lucasllfs/intelligent-ui-data](https://huggingface.co/datasets/Lucasllfs/intelligent-ui-data), folder `sft_v1/`.

These files were first published as `Lucasllfs/inkling-2-mini-openui` and `Lucasllfs/inkling-ui-data`, which have been disabled on Hugging Face since Dec 10, 2026. The adapter and the data are the same files, and the release [`genui-final`](https://github.com/Lucasllfs/halo/releases/tag/genui-final) of the fork holds them too, with their sha256. The commands below take them from that release.

**Train** (`run.command`), one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with the checkout at `/workspace`, about 165 minutes. Recipe: `genui/train/inkling2-mini-genui-sft.yaml`.

```bash
GENUI_ARTIFACTS_URL=https://github.com/Lucasllfs/halo/releases/download/genui-final SFT_CHECKPOINT=642 bash genui/train/run_sft.sh
```

It trains the whole epoch and merges checkpoint 642. Stopping at 642 would change the cosine schedule and give other weights.

**Rebuild the model.** The public base with the adapter folded into its attention, checked against the sha256 of the evaluated model (`genui/train/logs/repro_final_sha256.txt`), about 40 GB on disk:

```bash
python3 genui/tools/fetch_artifacts.py model --out /tmp/genui-model
```

**Serve**, in `vllm/vllm-openai@sha256:a485440c62099c39659a7b723636073ed726dcb41f94cf6326e16af3a1d6f6bc` on an RTX PRO 6000 or B200 (the image has no Hopper kernels):

```bash
vllm serve /tmp/genui-model/merged --served-model-name inkling-2-mini \
  --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice \
  --max-model-len 65536 --gpu-memory-utilization 0.92 --enable-prefix-caching
```

**Evaluate** (`eval_command`), inside the same image, from the repository root. It rebuilds the model as above, then serves and scores it:

```bash
python3 genui/eval/eval_from_artifacts.py --work /tmp/genui-eval --sync-to /tmp/genui-eval-out --run "run_eval.sh --label ours --seed 0 --configs trigger"
```

For the base model run `genui/eval/serve_and_eval.py` with the same arguments, `--model thinkingmachines/Inkling-2-Mini` and `--label base`. Seeds 1 and 2 change `--seed`. One seed took at most 810.4 s on one RTX PRO 6000, server start and model download included, serving the Hub copy of the merged model; the rebuild was not timed on a GPU host.

## 6. Third-party materials

| Material | Version | Used for |
|---|---|---|
| [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0) | revision `fcd43a42` | base model, teacher, baseline |
| [OpenUI](https://github.com/thesysdev/openui) (MIT) | lang-core 1.2.1, react-lang 1.2.1, react-ui 0.20.3 | library, official prompt, parser, this demo |
| [Poppins](https://fonts.google.com/specimen/Poppins) via @fontsource/poppins (SIL OFL 1.1) | 5.3.1 | this page's font |
| [Halo](https://github.com/whitecircle/halo) | `competition` at `71fadc48`, image `hopper-1.3.0` | training |
| vLLM | image digest `a485440c…`, 0.1.dev25855+g7cb5dae22 | serving, sampling, eval |
| MiniMax-M3.1-Flash (Nebius) | | scenario generation, rare-component scenarios |
| DeepSeek-V4.1-Flash-1017 (Nebius) | | scenario generation |
| nemotron-3-super-120b-a12b (Nebius) | | scenario generation |
| MiniMax-M3, GLM-5.3-Flash (Nebius) | | pilots only |
| gpt-oss-120b (Nebius) | | reasoning rewrite |
| Qwen3-30B-A3B-Instruct-2507 (Nebius) | | rewrite fallback and decision check |
| DeepSeek-V4-Flash-0731 (Baseten) | | search queries, enrichment, required facts |
| DeepSeek-V4-Pro-0813 (Baseten) | | design example drafts |
| Kimi-K3, GLM-5.3 (Baseten) | | design pilots; a visual judge that failed validation and was not used |
| Firecrawl | | real search results and pages; snippets and images belong to their sources |
| OpenRouter, `primeintellect/flex` | `thinkingmachines/inkling-2-mini` | teacher sampling; the text-only answers in the demo |
| [smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | revision `5feaf2fd` | no-trigger replay prompts |
| [potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) | | train/eval duplicate check |
| google/IFEval | `966cd895` | general suite |
| TIGER-Lab/MMLU-Pro | `b189ec76` | general suite |
| openai/gsm8k | `740312ad` | general suite |
| gorilla-llm BFCL v3 | `61fc0608` | general suite |

Coding agent: Claude Code (Claude Opus 5.5 and Claude Sonnet 5.5).

## 7. Team

**Team lead:** @Lucasllfs

## 8. Platforms used

| Platform | What ran there | How much |
|---|---|---|
| Hugging Face Jobs, RTX PRO 6000 | teacher and preference sampling, baselines, probes, final eval, demo recording | 25.84 h |
| Hugging Face Jobs, H200 | spike, SFT training, DPO, reproduction | 6.01 h |
| Hugging Face Jobs, CPU | image probes and data checks | 0.21 h |
| Hugging Face Jobs, total | | US$ 101.15 at list price |
| Hugging Face Hub | model, dataset, job outputs, this Space | storage |
| Nebius Token Factory | scenario generation, reasoning rewrite | US$ 18.79 |
| OpenRouter | Inkling 2 Mini as teacher, first sampling rounds, text-only demo answers | US$ 9.50 |
| Baseten | enrichment, design examples, judge validation | US$ 9.14 |
| Firecrawl | real searches and pages | 4,950 credits |
| Modal | model download and checks, CPU only | US$ 0.12 |

Ledgers and job lists: `genui/COSTS.md`.
