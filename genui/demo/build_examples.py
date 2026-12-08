"""Joins the two recordings (record.py) with the drawn requests into examples.json, every request included.

    python genui/demo/build_examples.py --ours <records.jsonl> --base <records.jsonl>
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--base", required=True)
    args = ap.parse_args()
    requests = load(HERE / "requests.jsonl")
    sides = {"ours": {r["id"]: r for r in load(args.ours)}, "base_official": {r["id"]: r for r in load(args.base)}}
    examples = []
    for item in requests:
        kind = item["demo_kind"]
        example = {"id": item["id"], "kind": kind, "family": item["family"], "reserved_family": item["reserved"],
                   "language": item["language"], "expected": item["expected_mode"],
                   "request": item["followup"] if kind == "followup" else item["user_request"],
                   "tools": [t["function"]["name"] for t in item.get("tools") or []],
                   "tool_results": [r["content"] for r in item.get("tool_results") or []]
                   if kind != "tool_call" else []}
        if kind == "followup":
            example["parent_id"] = item["parent_id"]
        for side, records in sides.items():
            record = records[item["id"]]
            example[side] = {"system": record["system"], **record["response"]}
        examples.append(example)
    meta = {"item_seed": 20261213, "sampling": {"temperature": 0.8, "top_p": 0.95, "max_tokens": 8192,
                                                "reasoning_effort": "low"},
            "ours": "Lucasllfs/inkling-2-mini-openui (sft1 checkpoint-642), system prompt: genui/prompt/trigger.txt",
            "base_official": "thinkingmachines/Inkling-2-Mini@fcd43a42, system prompt: genui/prompt/openui_system_prompt.txt"}
    (HERE / "examples.json").write_text(json.dumps({"meta": meta, "examples": examples}, ensure_ascii=False, indent=1) + "\n")
    print(len(examples), "examples")


if __name__ == "__main__":
    main()
