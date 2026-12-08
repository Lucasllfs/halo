"""The DPO sampling pool: every SFT v1 TRAIN row the pair rules use, as run_probe.py items (build_probe.py's
converters), so the 642 and the base are sampled and scored exactly like the probe.

  trigger items: kinds ui, text, followup (rules a and b)
  replay items:  replay rows whose target does not call a tool (rule d)

Checks that every item's chat (run_eval's build_messages) is the row's own context, then writes items.jsonl + meta.json.

    python build_pool.py --out pool/items.jsonl
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
GENUI = HERE.parents[1]
sys.path[:0] = [str(GENUI / "train" / "probe"), str(GENUI / "eval"), str(GENUI / "data")]
from build_probe import from_followup, from_replay, from_scenario, load, target_action  # noqa: E402
from metrics import load_taxonomy  # noqa: E402
from sample_responses import build_messages  # noqa: E402

TRIGGER = (GENUI / "prompt" / "trigger.txt").read_text().strip()
KINDS = ("ui", "text", "followup")


def comparable(msgs):
    """Role, content and tool calls of each message: what the chat template renders before the answer."""
    out = []
    for m in msgs:
        calls = [(c["function"]["name"], json.loads(c["function"]["arguments"]) if isinstance(c["function"]["arguments"], str)
                  else c["function"]["arguments"]) for c in m.get("tool_calls") or []]
        out.append((m["role"], (m.get("content") or "").strip(), calls, m.get("tool_call_id")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(GENUI / "data" / "runs" / "sft_v1" / "train.jsonl"))
    ap.add_argument("--runs", default=str(GENUI / "data" / "runs"))
    ap.add_argument("--out", default=str(HERE / "pool" / "items.jsonl"))
    args = ap.parse_args()
    families, _ = load_taxonomy()
    runs = Path(args.runs)
    scen = {s["id"]: s for s in load(runs / "clean" / "scenarios.jsonl")}
    scen |= {s["id"]: s for s in load(runs / "rich_v2" / "full_inputs" / "full.jsonl")}
    followups = {r["id"]: r for r in load(runs / "turns" / "followup.jsonl")}
    rows = load(args.train)
    if any(r["split"] != "train" for r in rows):
        raise SystemExit("every pool row must come from the train split")
    items, mismatch = [], Counter()
    for r in rows:
        action = target_action(r)
        if r["kind"] in KINDS:
            item = (from_followup(r, followups[r["id"]], action, families) if r["kind"] == "followup"
                    else from_scenario(r, scen[r["id"].split("-", 1)[1]], action, families))
            system = TRIGGER
        elif r["kind"] == "replay" and action != "tool":
            item, system = from_replay(r, action, families), ""
        else:
            continue
        if comparable(build_messages(item, system)) != comparable(r["messages"][:-1]):
            mismatch[r["kind"]] += 1
            continue
        items.append(item)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    meta = {"train": Path(args.train).name, "train_sha256": hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),
            "items": len(items), "by_kind": Counter(it["probe_kind"] for it in items),
            "by_expected_action": Counter(f"{it['probe_kind']}:{it['expected_action']}" for it in items),
            "context_mismatch_dropped": mismatch, "items_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    out.with_name("meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
