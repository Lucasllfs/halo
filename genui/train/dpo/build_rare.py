"""Rule (c) items: the rare-component scenarios (data/gen_scenarios.py --component-plan, cleaned by
data/clean_scenarios.py and checked against the eval with eval/dedup.py) as run_probe.py items, at the trigger's
effort (low). Drops a scenario data/reserved.py flags. Each item keeps the component its scenario asks for.

    python build_rare.py --scenarios ../../data/runs/rare_v1/clean.jsonl --dedup rare_dedup.json --out rare/items.jsonl
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
GENUI = HERE.parents[1]
sys.path[:0] = [str(GENUI / "eval"), str(GENUI / "data")]
from metrics import load_taxonomy  # noqa: E402
from reserved import reserved_topic  # noqa: E402
from sample_responses import build_messages  # noqa: E402

TRIGGER = (GENUI / "prompt" / "trigger.txt").read_text().strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--dedup", required=True, help="eval/dedup.py report of these scenarios against the eval")
    ap.add_argument("--out", default=str(HERE / "rare" / "items.jsonl"))
    args = ap.parse_args()
    families, _ = load_taxonomy()
    dedup = json.loads(Path(args.dedup).read_text())
    flagged = {p.get("train_id") for p in dedup.get("flagged_pairs") or []}
    if dedup["flagged"] and not flagged - {None}:
        raise SystemExit("the dedup report flags pairs without train ids: cannot drop them")
    items, dropped = [], Counter()
    for line in Path(args.scenarios).read_text().splitlines():
        sc = json.loads(line)
        if sc["id"] in flagged:
            dropped["eval_duplicate"] += 1
            continue
        item = {"id": f"rare-{sc['id']}", "probe_kind": "ui", "expected_action": "ui", "expected_mode": "ui",
                "family": sc["family"], "reserved": False, "language": sc["language"], "tools": sc["tools"] or [],
                "reasoning_effort": "low", "expected_slots": families[sc["family"]].get("expected_components") or [],
                "history": [], "tool_calls": sc["tool_calls"] or None, "tool_results": sc["tool_results"] or None,
                "required_facts": sc["required_facts"], "group": sc["group"], "today": sc["today"],
                "user_request": sc["user_request"], "component": sc["component"]}
        if reserved_topic(build_messages(item, TRIGGER), item["tools"]):
            dropped["reserved_topic"] += 1
            continue
        items.append(item)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    meta = {"scenarios": Path(args.scenarios).name, "items": len(items), "dropped": dropped,
            "by_component": Counter(it["component"] for it in items), "by_family": Counter(it["family"] for it in items),
            "items_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    out.with_name("meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
