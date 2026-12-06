"""How rich are the UI answers of a conversation set: size, components by family, image use, and which
library components almost never appear. Reads SFT-style rows (a `messages` list per row).

  python diagnose_ui.py --rows runs/sft_v0/train.jsonl --out runs/rich_v2/diagnosis_before.json
"""

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from images import image_urls, uses_image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval" / "validator"))
from openui_validator import validate_many  # noqa: E402

SCHEMA = HERE.parent / "prompt" / "openui_library_schema.json"
TOKENIZER = HERE.parent / ".cache" / "inkling-tok" / "tokenizer.json"
BLOCK = re.compile(r"```openui-lang[ \t]*\n([\s\S]*?)(?:```|$)")


def answer_and_context(row):
    """(final assistant content, every message before it)."""
    msgs = row["messages"]
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i]["role"] == "assistant" and msgs[i].get("content"):
            return msgs[i]["content"], msgs[:i]
    return "", msgs


def measure(rows):
    tok = Tokenizer.from_file(str(TOKENIZER)) if TOKENIZER.exists() else None
    pairs = [answer_and_context(r) for r in rows]
    verdicts = validate_many([a for a, _ in pairs])
    out = []
    for row, (answer, context), verdict in zip(rows, pairs, verdicts):
        if not verdict["has_code"]:
            continue
        urls = [u for m in context if m["role"] in ("tool", "user") for u in image_urls(m.get("content") or "")]
        code = "\n".join(BLOCK.findall(answer)) or answer
        out.append({
            "family": row.get("family"), "has_tool": any(m["role"] == "tool" for m in context),
            "lines": sum(1 for line in code.splitlines() if line.strip()),
            "tokens": len(tok.encode(answer).ids) if tok else None,
            "components": verdict["components"], "context_image": bool(urls),
            "uses_image": uses_image(verdict, urls), "valid": verdict["valid"],
        })
    return out


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _share(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(items, top=6):
    library = [k for k in json.loads(SCHEMA.read_text())["$defs"] if k != "ActionExpression"]
    n = len(items)
    presence = Counter(c for it in items for c in set(it["components"]))
    with_image = [it for it in items if it["context_image"]]
    tool_items = [it for it in items if it["has_tool"]]
    summary = {
        "ui_rows": n,
        "lines_median": _median([it["lines"] for it in items]),
        "tokens_median": _median([it["tokens"] for it in items]),
        "distinct_components_median": _median([len(set(it["components"])) for it in items]),
        "context_with_image": _share([it["context_image"] for it in items]),
        "tool_context_with_image": _share([it["context_image"] for it in tool_items]),
        "answers_using_image": _share([it["uses_image"] for it in items]),
        "uses_image_when_context_has_image": _share([it["uses_image"] for it in with_image]),
        "component_share": {c: round(presence[c] / n, 4) for c in sorted(library, key=lambda c: -presence[c])},
        "components_under_1pct": sorted(c for c in library if presence[c] / n < 0.01),
    }
    by_family = defaultdict(list)
    for it in items:
        by_family[it["family"]].append(it)
    summary["by_family"] = {}
    for family, group in sorted(by_family.items()):
        fam_presence = Counter(c for it in group for c in set(it["components"]))
        summary["by_family"][family] = {
            "n": len(group), "lines_median": _median([it["lines"] for it in group]),
            "tokens_median": _median([it["tokens"] for it in group]),
            "distinct_components_median": _median([len(set(it["components"])) for it in group]),
            "context_with_image": _share([it["context_image"] for it in group]),
            "answers_using_image": _share([it["uses_image"] for it in group]),
            "top_components": {c: round(k / len(group), 2) for c, k in fam_presence.most_common(top)},
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--kinds", nargs="*", default=["ui"], help="row kinds to keep (empty = all)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for p in args.rows for l in Path(p).read_text().splitlines() if l.strip()]
    if args.kinds:
        rows = [r for r in rows if r.get("kind", "ui") in args.kinds]
    summary = {"inputs": args.rows, "kinds": args.kinds, **summarize(measure(rows))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("by_family", "component_share")}, indent=1))


if __name__ == "__main__":
    main()
