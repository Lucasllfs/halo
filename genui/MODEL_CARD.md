---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: adapter
datasets:
  - Lucasllfs/intelligent-ui-data
language: [en, pt]
tags: [openui, generative-ui, tool-use, lora]
---
![Inkling 2 Mini answers with interfaces](https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui/resolve/main/assets/banner.png)

# Inkling 2 Mini: generative UI for local models

**[Writeup and demo](https://huggingface.co/spaces/Lucasllfs/intelligent-ui)** ·
**[Dataset](https://huggingface.co/datasets/Lucasllfs/intelligent-ui-data)** ·
**[Code](https://github.com/Lucasllfs/halo/tree/ft-inkling-genui/genui)** ·
**[Mirror](https://github.com/Lucasllfs/halo/releases/tag/genui-final)**

An open model you can host yourself that answers with interfaces (cards, charts, tables, forms) instead of a column of
text, from an 18-token system prompt. Built for the White Circle Halo Competition (track `ft-inkling`). With the system prompt below, the model answers chat
requests with [OpenUI Lang](https://github.com/thesysdev/openui) interfaces when an interface helps, instead of
needing the full OpenUI system prompt (about 17,000 tokens per request on the eval items).

```
OpenUI mode: when an interface helps, answer with an openui-lang block.
```

![Same question, one answer is an interface](https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui/resolve/main/assets/compare.png)

*A hand-picked answer from the demo. Left: the base model with no system prompt. Right: this model with the line
above, rendered by OpenUI.*

![System prompt per request: 16,660 tokens to 18](https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui/resolve/main/assets/system-prompt-tokens.png)

## Model details

- Base: `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` (Apache-2.0).
- Training: SFT with [Halo](https://github.com/whitecircle/halo) from the `competition` branch at `71fadc48`. LoRA r32,
  alpha 64, on the text attention only; one epoch; seed 42; one H200; this is step 642 of 712, chosen on a validation
  probe. Recipe `genui/train/inkling2-mini-genui-sft.yaml`.
- Data: [`Lucasllfs/intelligent-ui-data`](https://huggingface.co/datasets/Lucasllfs/intelligent-ui-data), folder
  `sft_v1/`.
- Files: the LoRA adapter (`adapter_model.safetensors`, sha256 `68240ce5…`, and `adapter_config.json`) and
  `genui_merge.json`, the record of the merge. The evaluated model is the base release with this adapter folded into
  its attention: `python3 genui/tools/fetch_artifacts.py model --out <dir>`, in the submission repository, downloads
  the public base, folds the adapter in and checks the merged files in `<dir>/merged` against the sha256 of the
  evaluated model (`genui/train/logs/repro_final_sha256.txt`).
- These files were first published as `Lucasllfs/inkling-2-mini-openui` (merged weights and adapter) and
  `Lucasllfs/inkling-ui-data`, which have been disabled on Hugging Face since Dec 10, 2026. The adapter here is the
  same file. It and this card are also in the release
  [`genui-final`](https://github.com/Lucasllfs/halo/releases/tag/genui-final) of the submission repository, with
  `MANIFEST.sha256`.

## Serving

vLLM, in the upstream image
`vllm/vllm-openai@sha256:a485440c62099c39659a7b723636073ed726dcb41f94cf6326e16af3a1d6f6bc`, on a **Blackwell GPU**
(RTX PRO 6000 or B200). That image has no Hopper kernels.

```bash
python3 genui/tools/fetch_artifacts.py model --out /tmp/genui-model   # about 40 GB on disk
vllm serve /tmp/genui-model/merged --served-model-name inkling-2-mini \
  --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice \
  --max-model-len 65536 --gpu-memory-utilization 0.92 --enable-prefix-caching
```

With the repository's `genui/eval/vllm_serve.sh`, set `MODEL=/tmp/genui-model/merged REVISION=`: its default
revision is the base model's.

## Results

UI Score (0 to 1) is a deterministic score of our own (`genui/eval/`): validity, numeric fidelity, fact coverage,
component fit and whether UI was used where expected. Reasoning effort low, temperature 0.8.

![UI Score by eval set](https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui/resolve/main/assets/ui-score.png)

| Eval items | Base, trigger | Base, official prompt | This model, trigger |
|---|---|---|---|
| Generator, seeds 0–2 | 0.0598 | 0.7549 | 0.7481 |
| … families seen in training | 0.0789 | 0.7495 | 0.8003 |
| … families held out of training | 0.0000 | 0.7717 | 0.5848 |
| Generator, new seed 20261213 | 0.0606 | 0.7557 | 0.7105 |
| Real search and page data, 3 seeds | 0.0000 | 0.6065 | 0.8194 |

![Where the score comes from](https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui/resolve/main/assets/ui-score-parts.png)

### General skills, without the trigger

![General suite without the trigger](https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui/resolve/main/assets/general-suite.png)

Base against this model, without the trigger, 3 seeds:

| | IFEval prompt strict | MMLU-Pro (500) | GSM8K (500) | BFCL subset (300) |
|---|---|---|---|---|
| Base | 0.9100 | 0.8273 | 0.9700 | 0.8533 |
| This model | 0.8971 | 0.8160 | 0.9740 | 0.8222 |

Paths in the submission repository: `genui/eval/results/final/`, `genui/eval/results/{base,base_real,sft1-642}/`,
`genui/S4_FINAL.md`.

## Training data

![Training data: 12,199 conversations](https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui/resolve/main/assets/training-data.png)

The `sft_v1/` folder of [`Lucasllfs/intelligent-ui-data`](https://huggingface.co/datasets/Lucasllfs/intelligent-ui-data);
the dataset card describes how each part was built.

## Limitations

![Request families held out of training](https://huggingface.co/Lucasllfs/inkling-2-mini-intelligent-ui/resolve/main/assets/held-out-families.png)

- On the generator items the model is on par with the base model carrying the official prompt overall (0.7481 against
  0.7549), and below it on request families held out of training (worst: quizzes and flashcards, 0.141 against 0.782).
- Of the UIs it writes on generator items, 82% pass the OpenUI parser, against 96% for the base with the full prompt.
- IFEval, MMLU-Pro and BFCL, averaged over 3 seeds, are lower than the base model; answers are somewhat longer.
- A DPO round on top of this checkpoint did not improve it and is not part of these weights.
- The UI Score is a heuristic: no human preference study and no rendering test in a browser. Only English and
  Portuguese requests were evaluated, at reasoning effort low. The BFCL check is a simplified one of ours.
