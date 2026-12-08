"""Draws the demo requests from the items of one generator seed, before any response exists: 2 per UI family, 3 text
requests with the trigger, 2 turns that call for a tool, 2 follow-ups and 3 requests without the trigger.

    python genui/demo/select_requests.py --seed 20261213 --out genui/demo/requests.jsonl
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from gen_items import generate  # noqa: E402

UI_PER_FAMILY = 2
FOLLOWUPS = ("Keep only the three most relevant entries and tell me which one you would pick, and why.",
             "Add a chart that compares them.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    items = generate(args.seed)
    ui = [it for it in items if it["expected_mode"] == "ui"]
    families = list(dict.fromkeys(it["family"] for it in ui))
    picked = []
    for fam in families:
        picked += [{**it, "demo_kind": "ui"} for it in rng.sample([i for i in ui if i["family"] == fam], UI_PER_FAMILY)]
    used = {it["id"] for it in picked}

    def draw(pool, n):
        out = rng.sample([i for i in pool if i["id"] not in used], n)
        used.update(i["id"] for i in out)
        return out

    text = [it for it in items if it["expected_mode"] == "text"]
    tool = [it for it in ui if it.get("tool_calls")]
    picked += [{**it, "demo_kind": "text"} for it in draw(text, 3)]
    # the turn before the tool results: the model has to call the declared tool
    picked += [{**it, "id": it["id"] + "-call", "demo_kind": "tool_call", "stop_before_tools": True,
                "expected_mode": "tool"} for it in draw(tool, 2)]
    parents = rng.sample([it for it in picked if it["demo_kind"] == "ui" and it["group"] == "tool"
                          and it["language"] == "en" and not it.get("edge_case")], len(FOLLOWUPS))
    picked += [{**parent, "id": parent["id"] + "-followup", "demo_kind": "followup", "parent_id": parent["id"],
                "followup": text} for parent, text in zip(parents, FOLLOWUPS, strict=True)]
    no_trigger = [draw([i for i in ui if i["group"] == "no_tool"], 1)[0], draw(tool, 1)[0], draw(text, 1)[0]]
    picked += [{**it, "id": it["id"] + "-notrigger", "demo_kind": "no_trigger"} for it in no_trigger]
    Path(args.out).write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in picked))
    kinds = {k: sum(it["demo_kind"] == k for it in picked) for k in dict.fromkeys(it["demo_kind"] for it in picked)}
    print(json.dumps({"seed": args.seed, "requests": len(picked), "ui_families": len(families), **kinds}))


if __name__ == "__main__":
    main()
