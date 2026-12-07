"""Scenario files for the vLLM runs. `ab`: 40 scenarios (real, enriched and synthetic no-tool) none of which
was used to design the few-shot examples. `full`: every real and enriched scenario except the ones whose
answer is an example inside teacher_prompt_v2.

  python make_sampling_sets.py ab
  python make_sampling_sets.py full
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from web_filters import one_line

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs" / "rich_v2"
PROMPT_META = HERE.parent / "prompt" / "teacher_prompt_v2.meta.json"
AB_QUOTA = {"real": 20, "enriched": 16, "no_tool": 4}


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()] if Path(path).exists() else []


def pools():
    return {"real": load_jsonl(RUNS / "real_train_search.jsonl") + load_jsonl(RUNS / "real_train_pages.jsonl"),
            "enriched": load_jsonl(RUNS / "enriched.jsonl"),
            "no_tool": [s for s in load_jsonl(HERE / "runs" / "clean" / "scenarios.jsonl")
                        if s["group"] == "no_tool" and s.get("expected_mode") == "ui"]}


def spread(pool, n, rng):
    """n scenarios taken round-robin over families."""
    by_family = {}
    for s in sorted(pool, key=lambda s: s["id"]):
        by_family.setdefault(s["family"], []).append(s)
    for group in by_family.values():
        rng.shuffle(group)
    picked = []
    while len(picked) < n and any(by_family.values()):
        for family in sorted(by_family):
            if by_family[family] and len(picked) < n:
                picked.append(by_family[family].pop())
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["ab", "full"])
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    sources = pools()
    if args.which == "ab":
        used = {s["id"] for s in load_jsonl(RUNS / "design" / "scenarios.jsonl")}
        used |= {s.get("base_id") for s in load_jsonl(RUNS / "design" / "scenarios.jsonl")} - {None}
        chosen = []
        for source, n in AB_QUOTA.items():
            pool = [s for s in sources[source] if s["id"] not in used and s.get("base_id") not in used
                    and not s.get("edge_case")]
            chosen += spread(pool, n, rng)
        out = RUNS / "ab_inputs" / "ab.jsonl"
    else:
        shown = {e["scenario_id"] for e in json.loads(PROMPT_META.read_text())["examples"]}
        chosen = [s for s in sources["real"] + sources["enriched"] if s["id"] not in shown]
        rng.shuffle(chosen)  # a run cut short by its deadline still covers every family
        out = RUNS / "full_inputs" / "full.jsonl"
    repeated = [i for i, n in Counter(s["id"] for s in chosen).items() if n > 1]
    if repeated:  # answers are joined to scenarios by id
        raise SystemExit(f"{len(repeated)} scenario ids appear more than once, e.g. {repeated[:3]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(one_line(s) + "\n" for s in chosen))
    print(json.dumps({"file": str(out), "scenarios": len(chosen), "by_family": Counter(s["family"] for s in chosen),
                      "languages": Counter(s["language"] for s in chosen)}))


if __name__ == "__main__":
    main()
