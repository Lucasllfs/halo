# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: <!-- for example opt-gemma or ft-gpt-oss -->
- Model: <!-- its Hub ID, for example openai/gpt-oss-20b: the same value as extra.model in submission.yaml -->
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

The eval (`finetune.eval_command`) needs one **Blackwell GPU: RTX PRO 6000 or B200**. It serves the model on the
upstream vLLM image for Inkling 2 Mini, pinned by digest
(`vllm/vllm-openai@sha256:a485440c62099c39659a7b723636073ed726dcb41f94cf6326e16af3a1d6f6bc`, launch line in
`genui/eval/vllm_serve.sh`). That image is built only for Blackwell (`TORCH_CUDA_ARCH_LIST=10.0+PTX 10.3+PTX`): on an
H200 the engine stops at start-up with `no kernel image is available for execution on the device` in its Inkling 2
convolution kernel, so Hopper cannot serve the model on that image. A generic vLLM nightly (`vllm/vllm-openai:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4`,
vLLM 0.35.0rc1, built for sm_90 too) did serve it on one H200 with the same flags in a chat and tool-call probe
(`genui/eval/hopper_probe/`); our reported numbers all come from the pinned image on an RTX PRO 6000.
Training runs on one H200 on the Halo image.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Lucasllfs, 2026-12-06
