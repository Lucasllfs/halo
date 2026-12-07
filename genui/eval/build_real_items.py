"""Freeze the real-data eval items: scenarios built from searches and pages of held-out themes, in the item
format run_eval.py reads (`--items`). An item needs at least three facts verified in its tool result; items
are taken in hash order up to each family's quota. Fails if any training scenario shares a URL with them.

  python build_real_items.py --out real/items.jsonl
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "data" / "runs" / "rich_v2"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))
from metrics import load_taxonomy  # noqa: E402
from web_filters import URL_IN_TEXT  # noqa: E402

GENERATOR = "eval-real-v1"
MIN_FACTS = 3
# (source file, family) -> number of items; open_page items belong to the web_search family
QUOTA = {("real_eval_search", "news_feed"): 30, ("real_eval_search", "web_search"): 21,
         ("real_eval_search", "product_search"): 28, ("real_eval_search", "local_places"): 23,
         ("real_eval_search", "hotel_search"): 23, ("real_eval_pages", "web_search"): 25}
TRAIN_FILES = ("real_train_search", "real_train_pages")


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def urls_of(records):
    """Every URL in the tool calls, tool results and requests."""
    text = "\n".join(json.dumps([r["tool_calls"], r["tool_results"], r["user_request"]], ensure_ascii=False) for r in records)
    return {u.rstrip("\\.,;)") for u in URL_IN_TEXT.findall(text)}


def to_item(record, name, families):
    return {"id": name, "seed": 0, "generator": GENERATOR, "family": record["family"], "group": "tool", "split": "train",
            "reserved": False, "language": record["language"], "today": record["today"], "user_request": record["user_request"],
            "history": [], "tools": record["tools"],
            "tool_calls": [{"id": c["id"], "type": "function", "function": c["function"]} for c in record["tool_calls"]],
            "tool_results": [{**r, "content": json.dumps(r["content"], ensure_ascii=False)} for r in record["tool_results"]],
            "required_facts": record["required_facts"], "facts_checkable": True,
            "expected_slots": families[record["family"]]["expected_components"], "expected_mode": "ui", "edge_case": None,
            "retrieved_at": record["retrieved_at"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "real" / "items.jsonl"))
    args = ap.parse_args()
    families, _ = load_taxonomy()
    items = []
    for (source, family), quota in QUOTA.items():
        pool = [r for r in load_jsonl(RUNS / f"{source}.jsonl")
                if r["family"] == family and len(r["required_facts"]) >= MIN_FACTS]
        pool.sort(key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())
        if len(pool) < quota:
            raise SystemExit(f"{source}/{family}: {len(pool)} eligible items, {quota} wanted")
        tag = "page" if source.endswith("pages") else family
        items += [to_item(r, f"eval-real-{tag}-{k:03d}", families) for k, r in enumerate(pool[:quota])]
    train = [r for name in TRAIN_FILES if (RUNS / f"{name}.jsonl").exists() for r in load_jsonl(RUNS / f"{name}.jsonl")]
    shared = urls_of(items) & urls_of(train)
    if shared:
        raise SystemExit(f"{len(shared)} URLs appear in both eval and train, e.g. {sorted(shared)[:3]}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    print(json.dumps({"items": len(items), "by_family": Counter(it["family"] for it in items),
                      "open_page": sum(it["tool_calls"][0]["function"]["name"] == "open_page" for it in items),
                      "languages": Counter(it["language"] for it in items), "train_scenarios_checked": len(train),
                      "urls_shared_with_train": len(shared), "bytes": Path(args.out).stat().st_size}))


if __name__ == "__main__":
    main()
