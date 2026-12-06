"""Build no-trigger REPLAY prompts: general chat, code, math and system-prompt chats from HuggingFaceTB/smoltalk
(Apache-2.0, pinned revision), plus native tool-call turns from our own train scenarios with no system prompt.
The base model answers them (sample_responses.py, no --system); the pairs anchor the model against regression.

  python build_replay.py --scenarios runs/clean/scenarios.jsonl --out runs/replay/prompts.jsonl
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO, REVISION = "HuggingFaceTB/smoltalk", "5feaf2fd"
SOURCES = {  # subset: (file, count)
    "smol-magpie-ultra": ("train-00000-of-00006.parquet", 500),
    "everyday-conversations": ("train-00000-of-00001.parquet", 200),
    "self-oss-instruct": ("train-00000-of-00001.parquet", 250),
    "numina-cot-100k": ("train-00000-of-00001.parquet", 200),
    "systemchats-30k": ("train-00000-of-00001.parquet", 150),
}
NUMINA_EXCLUDED = {"gsm8k", "math"}  # their test sets are in the general suite
MAX_PROMPT_CHARS = 3000


def _rid(text):
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def from_smoltalk(subset, fname, count, rng, cache_dir):
    path = hf_hub_download(REPO, f"data/{subset}/{fname}", repo_type="dataset", revision=REVISION, local_dir=cache_dir)
    rows = pq.read_table(path).to_pylist()
    rng.shuffle(rows)
    out = []
    for row in rows:
        if len(out) >= count:
            break
        if subset == "numina-cot-100k" and row.get("source") in NUMINA_EXCLUDED:
            continue
        if subset == "smol-magpie-ultra" and row.get("quality") not in ("good", "excellent"):
            continue
        msgs = row["messages"]
        system = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
        turns = [m for m in msgs if m["role"] in ("user", "assistant")]
        # everyday-conversations open with "Hi"; keep one exchange of context and end on the next user turn
        cut = 3 if subset == "everyday-conversations" and len(turns) >= 3 else 1
        prefix = turns[:cut]
        if not prefix or prefix[-1]["role"] != "user":
            continue
        user = prefix[-1]["content"]
        if len(user) > MAX_PROMPT_CHARS or len(system) > MAX_PROMPT_CHARS:
            continue
        out.append({"id": f"replay-{subset}-{_rid(system + user)}", "family": f"replay_{subset}", "group": "replay",
                    "split": "train", "system": system, "history": prefix[:-1], "user_request": user,
                    "tools": [], "tool_calls": [], "tool_results": [], "expected_mode": "none",
                    "source": f"{REPO}@{REVISION}:{subset}"})
    return out


def from_scenarios(path, count, rng):
    scen = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    tool = [s for s in scen if s["group"] == "tool" and s.get("edge_case") is None]
    rng.shuffle(tool)
    out = []
    for s in tool[:count]:
        out.append({"id": f"replay-toolcall-{s['id']}", "family": "replay_toolcall", "group": "replay", "split": "train",
                    "system": "", "history": [], "user_request": s["user_request"], "tools": s["tools"],
                    "tool_calls": s["tool_calls"], "tool_results": [], "stop_before_tools": True,
                    "expected_mode": "tool_call", "source": f"scenario:{s['id']}"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tool-calls", type=int, default=300)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--cache-dir", default=str(Path(__file__).resolve().parent.parent / ".cache" / "smoltalk"))
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiplies every count; the same seed gives a superset of the smaller run's prompts")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = []
    for subset, (fname, count) in SOURCES.items():
        rows += from_smoltalk(subset, fname, round(count * args.scale), rng, args.cache_dir)
    rows += from_scenarios(args.scenarios, round(args.tool_calls * args.scale), rng)
    unique = {}  # smoltalk repeats some prompts verbatim; the first copy stays
    for r in rows:
        unique.setdefault(r["id"], r)
    rows = list(unique.values())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {}
    for r in rows:
        counts[r["family"]] = counts.get(r["family"], 0) + 1
    print(json.dumps({"rows": len(rows), "by_family": counts}, indent=1))


if __name__ == "__main__":
    main()
