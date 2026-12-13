# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: nebius, baseten, openrouter, firecrawl
- Writeup and demo: https://huggingface.co/spaces/Lucasllfs/intelligent-ui
- Model (LoRA adapter): https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui
- Dataset: https://huggingface.co/datasets/Lucasllfs/intelligent-ui-data
- Team lead: @Lucasllfs
- Branch of the public fork that holds the final code: ft-inkling-genui

## What changed and why

A LoRA SFT with Halo on the text attention of Inkling 2 Mini. With a one-line system prompt the model answers chat
requests with [OpenUI](https://github.com/thesysdev/openui) interfaces (openui-lang), which otherwise takes a system
prompt of about 17,000 tokens on every request. Without that line it behaves as a chat model. The data pipeline, the
deterministic eval and the merge tool for vLLM are in `genui/`; `halo/` and `scripts/` are unchanged.

## Result

UI Score (0 to 1, our deterministic score), generator items, seeds 0, 1 and 2, same one-line prompt on both models:
**base 0.0598, ours 0.7481**.

Against the base model with the full official prompt, ours does not win everywhere:

| Items | Base, official prompt | Ours, one line |
|---|---|---|
| Generator, seeds 0–2 | 0.7549 | 0.7481 |
| Generator, new seed 20261213 | 0.7557 | 0.7105 |
| Real search and page data | 0.6065 | 0.8194 |

Other points, base with one line → ours: seen families 0.0789 → 0.8003; held-out families 0.0000 → 0.5848; real items
0.0000 → 0.8194; new seed 0.0606 → 0.7105. Without the trigger: IFEval 0.9100 → 0.8971, MMLU-Pro 0.8273 → 0.8160,
GSM8K 0.9700 → 0.9740, BFCL 0.8533 → 0.8222.

Conditions: reasoning effort low, temperature 0.8, vLLM on one RTX PRO 6000. Details: `genui/S4_FINAL.md`.

## How to reproduce

```bash
GENUI_ARTIFACTS_URL=https://github.com/Lucasllfs/halo/releases/download/genui-final SFT_CHECKPOINT=642 bash genui/train/run_sft.sh
```

One H200, Halo `hopper-1.3.0` image with this checkout at `/workspace`, about 165 minutes. It trains one epoch and
merges checkpoint 642.

The eval (`finetune.eval_command`) needs one **Blackwell GPU (RTX PRO 6000 or B200)** and runs inside
`vllm/vllm-openai@sha256:a485440c62099c39659a7b723636073ed726dcb41f94cf6326e16af3a1d6f6bc`. That image has no Hopper
kernels; a generic vLLM nightly served the model on an H200 in a chat and tool-call probe only
(`genui/eval/hopper_probe/`). It first rebuilds the evaluated model in `/tmp/genui-model` (about 40 GB): the public
base and the mirrored adapter, merged and checked against `genui/train/logs/repro_final_sha256.txt`.

Base with the full official prompt (the comparison in the table above): `genui/eval/serve_and_eval.py` with the same
arguments, `--model thinkingmachines/Inkling-2-Mini` and `--run "run_eval.sh --label base --seed 0 --configs official"`.

Mirror: the first Hugging Face repositories of the model, the dataset and the Space (`Lucasllfs/inkling-2-mini-openui`,
`Lucasllfs/inkling-ui-data`, `Lucasllfs/inkling-ui`) have been disabled since Dec 10; the adapter, the data and the
writeup are republished under the names above. Both commands take the adapter and the data from the release
[`genui-final`](https://github.com/Lucasllfs/halo/releases/tag/genui-final) of the public fork, whose files have the same sha256 as the Hub copies.
`python3 genui/tools/fetch_artifacts.py model --out <dir>` rebuilds the evaluated model from the public base and that
adapter and checks it against `genui/train/logs/repro_final_sha256.txt`. With
`GENUI_ARTIFACTS_URL=https://github.com/Lucasllfs/halo/releases/download/genui-final`, `run_sft.sh` takes the data from
the mirror.

## What it builds on

Inkling 2 Mini (base and teacher), OpenUI, HuggingFaceTB/smoltalk prompts, minishlab/potion-base-8M, and the IFEval,
MMLU-Pro, GSM8K and BFCL benchmarks. Data generators are listed in `finetune.generated_with`.

## Limits

- Held-out request families: 0.5848 against 0.7717 for the base with the full prompt.
- Fewer of its UIs parse: 0.824 against 0.960.
- IFEval, MMLU-Pro and BFCL fall without the trigger.
- A DPO round on top did not help (validation probe 0.775 against 0.793) and is not in the model.
- Not tested: human preference, browser rendering as part of the eval, other languages than English and Portuguese, long multi-turn chats.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Lucasllfs, 2026-12-06
