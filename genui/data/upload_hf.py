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
| `sft/v0/` | SFT rows (train / validation): the one-line trigger as system message, best passing sample per scenario, tool-call and follow-up turns, no-trigger replay; `stats.json` |
| `pilot/` | Pilot runs used to pick generators, the teacher prompt and the reasoning effort |

OpenUI: @openuidev/lang-core 1.2.1, @openuidev/react-ui 0.20.3 (MIT). Values outside `rich/` are synthetic.
"""

INCLUDE = {  # local folder under runs/ -> folder in the repo
    "clean": "scenarios", "samples": "samples", "turns": "turns", "replay": "replay", "sample_pilot": "pilot/sampling",
    "pilot": "pilot/generation", "full": "scenarios/raw", "sft_v0": "sft/v0", "sampling_s1": "samples/s1_local",
    "rich_v2": "rich",
}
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
            print(f"uploaded {local} -> {remote}", flush=True)


if __name__ == "__main__":
    main()
