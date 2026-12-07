"""Upload the data runs to a PRIVATE HuggingFace dataset repo (made public only at submission time).

  python upload_hf.py --repo <user>/inkling-ui-data --runs runs [--only sampling_s1]
"""

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

CARD = """---
license: apache-2.0
language: [en, pt]
tags: [openui, generative-ui, synthetic, tool-use]
---
# Inkling-UI data (work in progress)

Data for teaching thinkingmachines/Inkling-2-Mini to answer chat requests with OpenUI Lang interfaces from a
one-line trigger. Built for the White Circle Halo Competition (track ft-inkling). Code: `genui/data/` of the
submission repository.

| Path | Content |
|---|---|
| `scenarios/` | Train chat scenarios (requests, tools, mocked tool calls and results, gold facts), generated on Nebius Token Factory (`generator` field per row); eval-only families are never generated |
| `samples/` | Inkling 2 Mini answers with the full OpenUI system prompt (OpenRouter, pinned provider, no fallbacks), with usage |
| `samples/s1_local/` | More Inkling 2 Mini answers from the base model served by vLLM on our own GPU (Hugging Face Jobs): a second attempt on scenarios with no passing answer, four more answers on scenarios with exactly one, and more no-trigger replay; input lists, raw and scored answers, vLLM log |
| `turns/` | Tool-call turns and follow-up turns in UI mode |
| `replay/` | No-trigger replay: prompts from HuggingFaceTB/smoltalk (Apache-2.0) and native tool-call turns, answered by the base model |
| `rich/` | Richer scenarios: real search and page results (Firecrawl; title, URL, short snippet, date, image URL; page excerpts up to 2,000 characters; social, paywalled and profile pages and results with e-mail addresses filtered out), synthetic tool results enriched by an open model, and design examples. Snippets and images belong to their sources |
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

## Licenses

- Inkling 2 Mini: Apache-2.0.
- smoltalk prompts: smol-magpie-ultra Apache-2.0 (generated with Llama-3.1-405B-Instruct, per the smoltalk card); everyday-conversations Apache-2.0 (generated with Llama-3.1-70B-Instruct); numina-cot from NuminaMath-CoT, Apache-2.0; systemchats from SystemChat-2.0, Apache-2.0; self-oss-instruct from bigcode/self-oss-instruct-sc2-exec-filter-50k, ODC-BY (attribution: BigCode).
- Firecrawl results: only short excerpts and URLs are stored; the text and images belong to their sources.
- OpenUI: @openuidev/lang-core 1.2.1, @openuidev/react-ui 0.20.3 (MIT).
- The rest of the data: Apache-2.0.

Values outside `rich/`, the real rows of `sft_v1/` and the replay prompts are synthetic.
"""

INCLUDE = {  # local folder under runs/ -> folder in the repo
    "clean": "scenarios", "samples": "samples", "turns": "turns", "replay": "replay", "sample_pilot": "pilot/sampling",
    "pilot": "pilot/generation", "full": "scenarios/raw", "sft_v0": "sft/v0", "sampling_s1": "samples/s1_local",
    "rich_v2": "rich", "sft_v1": "sft_v1",
}
FILES = {"sft_v1": ["pairs_v1.jsonl"]}  # files beside a folder under runs/ that go into that folder
# raw scraper replies (full page text) and logs stay on this machine
EXCLUDE = {"rich_v2": ["raw_*", "probe/*", "head_cache.json", "build_*", "*.log", "design/pilot*", "enriched_pilot.jsonl"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--runs", default=str(Path(__file__).resolve().parent / "runs"))
    ap.add_argument("--only", nargs="*", choices=sorted(INCLUDE), help="upload just these local folders")
    args = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(args.repo, repo_type="dataset").private:
        raise SystemExit(f"{args.repo} exists and is public; refusing to upload work-in-progress data")
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=args.repo, repo_type="dataset")
    runs = Path(args.runs)
    for local, remote in INCLUDE.items():
        if (runs / local).exists() and (not args.only or local in args.only):
            api.upload_folder(folder_path=str(runs / local), path_in_repo=remote, repo_id=args.repo, repo_type="dataset",
                              allow_patterns=["*.jsonl", "*.json", "*.log"], ignore_patterns=EXCLUDE.get(local),
                              commit_message=f"upload {local}")
            for name in FILES.get(local, []):
                if (runs / name).exists():
                    api.upload_file(path_or_fileobj=str(runs / name), path_in_repo=f"{remote}/{name}", repo_id=args.repo,
                                    repo_type="dataset", commit_message=f"upload {name}")
            print(f"uploaded {local} -> {remote}", flush=True)


if __name__ == "__main__":
    main()
