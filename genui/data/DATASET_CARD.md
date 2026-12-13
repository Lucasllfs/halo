---
license: apache-2.0
language: [en, pt]
tags: [openui, generative-ui, synthetic, tool-use]
---
![Inkling 2 Mini answers with interfaces](https://huggingface.co/datasets/Lucasllfs/intelligent-ui-data/resolve/main/assets/banner.png)

# Intelligent UI data

**[Writeup and demo](https://huggingface.co/spaces/Lucasllfs/intelligent-ui)** ·
**[Model](https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui)** ·
**[Code](https://github.com/Lucasllfs/halo/tree/ft-inkling-genui/genui/data)** ·
**[Mirror](https://github.com/Lucasllfs/halo/releases/tag/genui-final)**

Data for teaching thinkingmachines/Inkling-2-Mini to answer chat requests with OpenUI Lang interfaces from a
one-line trigger. Built for the White Circle Halo Competition (track ft-inkling). Code: `genui/data/` of the
submission repository.

![Same question, one answer is an interface](https://huggingface.co/datasets/Lucasllfs/intelligent-ui-data/resolve/main/assets/compare.png)

*What the data teaches: the same request answered by the base model with no system prompt (left) and by the model
trained on `sft_v1/` with the one-line trigger (right). A hand-picked answer from the demo, rendered by OpenUI.*

## `sft_v1/` at a glance

![Training data: 12,199 conversations](https://huggingface.co/datasets/Lucasllfs/intelligent-ui-data/resolve/main/assets/training-data.png)

## Folders

| Path | Content |
|---|---|
| `scenarios/` | Train chat scenarios (requests, tools, mocked tool calls and results, gold facts), generated on Nebius Token Factory (`generator` field per row); eval-only families are never generated |
| `samples/` | Inkling 2 Mini answers with the full OpenUI system prompt (OpenRouter, pinned provider, no fallbacks), with usage |
| `samples/s1_local/` | More Inkling 2 Mini answers from the base model served by vLLM on our own GPU (Hugging Face Jobs): a second attempt on scenarios with no passing answer, four more answers on scenarios with exactly one, and more no-trigger replay; input lists, raw and scored answers, vLLM log |
| `turns/` | Tool-call turns and follow-up turns in UI mode |
| `replay/` | No-trigger replay: prompts from HuggingFaceTB/smoltalk (Apache-2.0) and native tool-call turns, answered by the base model |
| `rich/` | Richer scenarios: real search and page results (Firecrawl; title, URL, short snippet, date, image URL; page excerpts up to 2,000 characters; social, paywalled and profile pages and results with e-mail addresses filtered out), synthetic tool results enriched by an open model, and design examples. Snippets and images belong to their sources |
| `dpo_v1/`, `dpo_smoke/` | Preference pairs and code of a DPO round that did not improve the model; not part of the released weights |
| `sft/v0/` | SFT rows of the first round (superseded by `sft_v1/`) |
| `sft_v1/` | The SFT set to train on (train / validation, `stats.json`): the one-line trigger as system message; one answer per scenario, the richest of those that pass the validator and the deterministic filters; the teacher's reasoning as `reasoning_content` (notes that cited the teacher's prompt rewritten, originals in `reasoning_rewrites.jsonl`); tool-call, follow-up and no-trigger replay rows; `tools` and tool-call arguments as JSON text; `pairs_v1.jsonl`, rendered preference pairs |
| `pilot/` | Pilot runs used to pick generators, the teacher prompt and the reasoning effort |

## Origin of each part of `sft_v1/`

| Rows | Requests and data | Answers |
|---|---|---|
| ui, text (S0, S1) | synthetic scenarios written by open models on Nebius Token Factory | thinkingmachines/Inkling-2-Mini (teacher, with a long system prompt the student never sees) |
| ui (S2.5, real) | Firecrawl search and page results: title, URL, short snippet, date, image URL, page excerpts up to 2,000 characters. Requests and gold facts written by DeepSeek V4 Flash (Baseten) | Inkling 2 Mini (teacher) |
| ui (S2.5, enriched) | synthetic scenarios whose tool results were enriched by DeepSeek V4 Flash (Baseten); design examples in the teacher prompt written by DeepSeek V4 Pro (Baseten) and chosen by hand | Inkling 2 Mini (teacher) |
| toolcall, followup | the S0 scenarios | Inkling 2 Mini |
| replay | HuggingFaceTB/smoltalk@5feaf2fd prompts and native tool-call turns from our scenarios | base Inkling 2 Mini, no system prompt of ours |
| rewritten reasoning | the teacher's own notes | edited by openai/gpt-oss-120b and Qwen3-30B-A3B-Instruct-2507 (Nebius) or by regex; answers unchanged |

## What training on it gave

LoRA SFT of Inkling 2 Mini on `sft_v1/`, scored by the deterministic UI Score of the submission repository
(`genui/eval/`). Details and limitations in the [model card](https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui).

![UI Score by eval set](https://huggingface.co/datasets/Lucasllfs/intelligent-ui-data/resolve/main/assets/ui-score.png)

## History and mirror

These files were first published as `Lucasllfs/inkling-ui-data`, which has been disabled on
Hugging Face since Dec 10, 2026. Every file here is the file of that repository at revision `fbf03228`, byte for byte,
except this card. All of them, the old card included, are in `inkling-ui-data-fbf03228.tar.gz` of the release
[`genui-final`](https://github.com/Lucasllfs/halo/releases/tag/genui-final) of the submission repository, with the sha256 of each file;
`sft_v1/train.jsonl` and `sft_v1/validation.jsonl` are also attached on their own.

## Licenses

- Inkling 2 Mini: Apache-2.0.
- smoltalk prompts: smol-magpie-ultra Apache-2.0 (generated with Llama-3.1-405B-Instruct, per the smoltalk card); everyday-conversations Apache-2.0 (generated with Llama-3.1-70B-Instruct); numina-cot from NuminaMath-CoT, Apache-2.0; systemchats from SystemChat-2.0, Apache-2.0; self-oss-instruct from bigcode/self-oss-instruct-sc2-exec-filter-50k, ODC-BY (attribution: BigCode).
- Firecrawl results: only short excerpts and URLs are stored; the text and images belong to their sources.
- OpenUI: @openuidev/lang-core 1.2.1, @openuidev/react-ui 0.20.3 (MIT).
- The rest of the data: Apache-2.0.

Values outside `rich/`, the real rows of `sft_v1/` and the replay prompts are synthetic.
