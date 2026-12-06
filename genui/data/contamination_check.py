"""Train x eval contamination report: exact matches, 8-gram overlap and nearest-neighbour Jaccard on 5-gram
shingles between training user requests (and tool results) and eval items. Writes a JSON report.

  python contamination_check.py --train runs/sft_v0/train.jsonl --eval ../eval/items/seed0.jsonl --out report.json
Eval items need "id" and "user_request" (or "messages"); train rows are SFT rows or scenarios.
"""

import argparse
import json
import re
from pathlib import Path

WORD = re.compile(r"\w+")


def text_of(row):
    if "user_request" in row:
        return row["user_request"]
    users = [m["content"] for m in row.get("messages", []) if m["role"] == "user" and isinstance(m.get("content"), str)]
    return users[-1] if users else ""


def ngrams(text, n):
    toks = WORD.findall(text.lower())
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def report(train, evals, jaccard_flag=0.5):
    """Exact matches, 8-gram share and nearest 5-gram Jaccard of each eval item against the training rows."""
    train_text = [text_of(r) for r in train]
    exact = {t.strip().lower() for t in train_text}
    train_8 = set().union(*(ngrams(t, 8) for t in train_text)) if train_text else set()
    train_5 = [ngrams(t, 5) for t in train_text]
    index = {}
    for i, sh in enumerate(train_5):
        for g in sh:
            index.setdefault(g, []).append(i)
    items, flagged = [], 0
    for e in evals:
        t = text_of(e)
        e8, e5 = ngrams(t, 8), ngrams(t, 5)
        cands = {i for g in e5 for i in index.get(g, [])}
        best, best_i = 0.0, None
        for i in cands:
            j = len(e5 & train_5[i]) / max(1, len(e5 | train_5[i]))
            if j > best:
                best, best_i = j, i
        rec = {"id": e.get("id"), "exact": t.strip().lower() in exact,
               "share_8grams_in_train": round(len(e8 & train_8) / len(e8), 4) if e8 else 0.0,
               "nearest_jaccard_5gram": round(best, 4), "nearest_train_id": train[best_i].get("id") if best_i is not None else None}
        flagged += rec["exact"] or best >= jaccard_flag
        items.append(rec)
    return {"train_rows": len(train), "eval_items": len(evals), "flagged": flagged,
            "exact_matches": sum(r["exact"] for r in items),
            "max_nearest_jaccard": max((r["nearest_jaccard_5gram"] for r in items), default=0.0),
            "mean_share_8grams": round(sum(r["share_8grams_in_train"] for r in items) / max(1, len(items)), 4),
            "items": items}


def load_rows(paths):
    return [json.loads(l) for p in paths for l in Path(p).read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jaccard-flag", type=float, default=0.5)
    args = ap.parse_args()
    rep = report(load_rows(args.train), load_rows(args.eval), args.jaccard_flag)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "items"}, indent=1))


if __name__ == "__main__":
    main()
