"""Freeze the validation probe: a fixed sample of SFT v1 validation rows, written in the item format run_eval.py
scores, plus what each item expects the model to do (answer with a UI, in text, or with a tool call).

Never reads eval items: every probe item is a validation row of data/runs/sft_v1, and its scenario (required facts,
tool results, family) comes from the scenario files the SFT rows were assembled from.

    python build_probe.py --seed 20261207 --out items.jsonl
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
GENUI = HERE.parents[1]
sys.path[:0] = [str(GENUI / "eval")]
from metrics import load_taxonomy  # noqa: E402

PLAN = {"ui": 150, "text": 22, "toolcall": 18, "followup": 20, "replay": 30}
FOLLOWUP_PLAN = {"edit": 8, "question": 8, "click": 4}
REPLAY_TOOL = 10  # replay rows whose target is a native tool call
OPENUI_FENCE = "```openui-lang"


def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def target_action(row):
    last = row["messages"][-1]
    if last.get("tool_calls"):
        return "tool"
    return "ui" if OPENUI_FENCE in (last.get("content") or "") else "text"


def round_robin(rows, n, key):
    """n rows, one per group in turn (groups in name order, rows in their shuffled order), so every group is covered."""
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    out = []
    while len(out) < n and any(groups.values()):
        for g in sorted(groups):
            if groups[g] and len(out) < n:
                out.append(groups[g].pop(0))
    return out


def base_item(row, action, families):
    fam = families.get(row["family"]) or {}
    return {"id": row["id"], "probe_kind": row["kind"], "expected_action": action,
            "expected_mode": "ui" if action == "ui" else action, "family": row["family"], "reserved": False,
            "language": row["language"], "tools": json.loads(row["tools"]), "reasoning_effort": row["reasoning_effort"],
            "expected_slots": fam.get("expected_components") or [], "history": [], "tool_calls": None,
            "tool_results": None, "required_facts": [], "group": "", "today": "",
            "target": {"content_chars": len(row["messages"][-1].get("content") or ""),
                       "reasoning_chars": len(row["messages"][-1].get("reasoning_content") or "")}}


def from_scenario(row, sc, action, families):
    """First-turn rows (ui, text, toolcall): the request, tool calls and results of the scenario, as eval items carry."""
    item = base_item(row, action, families)
    item.update({"group": sc["group"], "today": sc.get("today", ""), "user_request": sc["user_request"],
                 "tool_calls": sc.get("tool_calls"), "tool_results": sc.get("tool_results"),
                 "required_facts": sc.get("required_facts") or []})
    if row["kind"] == "toolcall":
        item["stop_before_tools"] = True  # the model must write the call itself
    return item


def from_followup(row, fu, action, families):
    """A follow-up turn: the earlier turns as the SFT row holds them, then the new request; an edit answers with a patch
    of base_program."""
    msgs = row["messages"]
    item = base_item(row, action, families)
    item.update({"group": fu["group"], "today": fu.get("today", ""), "history": msgs[1:-2],
                 "user_request": msgs[-2]["content"], "tool_results": fu.get("tool_results"),
                 "required_facts": fu.get("required_facts") or [], "followup_type": row["followup_type"]})
    if fu["expected_mode"] == "ui_patch":
        item["base_program"] = fu["base_program"]
    return item


def from_replay(row, action, families):
    """A chat row without the trigger: its own system message (if any), history and request, at its own effort."""
    msgs = row["messages"]
    item = base_item(row, action, families)
    system = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
    start = 1 if system else 0
    item.update({"system": system, "history": msgs[start:-2], "user_request": msgs[-2]["content"]})
    return item


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validation", default=str(GENUI / "data" / "runs" / "sft_v1" / "validation.jsonl"))
    ap.add_argument("--runs", default=str(GENUI / "data" / "runs"))
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--out", default=str(HERE / "items.jsonl"))
    args = ap.parse_args()
    families, _ = load_taxonomy()
    runs = Path(args.runs)
    scen = {s["id"]: s for s in load(runs / "clean" / "scenarios.jsonl")}
    scen |= {s["id"]: s for s in load(runs / "rich_v2" / "full_inputs" / "full.jsonl")}
    followups = {r["id"]: r for r in load(runs / "turns" / "followup.jsonl")}
    rows = load(args.validation)
    if any(r["split"] != "validation" for r in rows):
        raise SystemExit("every probe row must come from the validation split")
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)

    picked = {"ui": round_robin(by_kind["ui"], PLAN["ui"], lambda r: r["family"]),
              "text": by_kind["text"][:PLAN["text"]], "toolcall": by_kind["toolcall"][:PLAN["toolcall"]],
              "followup": [r for t, n in FOLLOWUP_PLAN.items() for r in [x for x in by_kind["followup"]
                                                                         if x["followup_type"] == t][:n]]}
    replay_tool = [r for r in by_kind["replay"] if target_action(r) == "tool"][:REPLAY_TOOL]
    replay_text = [r for r in by_kind["replay"] if target_action(r) != "tool"][:PLAN["replay"] - REPLAY_TOOL]
    picked["replay"] = replay_tool + replay_text

    items = []
    for kind in ("ui", "text", "toolcall", "followup"):
        for r in picked[kind]:
            action = target_action(r)
            if kind == "followup":
                items.append(from_followup(r, followups[r["id"]], action, families))
            else:
                items.append(from_scenario(r, scen[r["id"].split("-", 1)[1]], action, families))
    items += [from_replay(r, target_action(r), families) for r in picked["replay"]]

    Path(args.out).write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    meta = {"seed": args.seed, "validation": Path(args.validation).name,
            "validation_sha256": hashlib.sha256(Path(args.validation).read_bytes()).hexdigest(),
            "items": len(items), "by_kind": Counter(it["probe_kind"] for it in items),
            "by_expected_action": Counter(f"{it['probe_kind']}:{it['expected_action']}" for it in items),
            "ui_by_family": Counter(it["family"] for it in items if it["probe_kind"] == "ui"),
            "followup_types": Counter(it.get("followup_type") for it in items if it["probe_kind"] == "followup"),
            "languages": Counter(it["language"] for it in items),
            "items_sha256": hashlib.sha256(Path(args.out).read_bytes()).hexdigest()}
    Path(args.out).with_name("meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
