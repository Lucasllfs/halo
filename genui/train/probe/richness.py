"""Richness of a probe run's UIs, beside the frozen score (nothing here feeds the UI Score): on first-turn UI items
answered with a valid UI, the distinct components, image use when the data has images, the share of the tool result's
records the UI shows, and the answer's tokens (the release's tokenizer). The DPO pair rule (b) reads the same
functions (train/dpo/build_pairs.py).

    python richness.py --spec 642=results/sft1-642,results/sft1-642/seed1 --spec base@official=results/base --out R.md
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GENUI = HERE.parents[1]
sys.path[:0] = [str(GENUI / "eval"), str(GENUI / "eval" / "validator"), str(GENUI / "data")]
from ab_report import items_shown, records  # noqa: E402
from images import image_urls, uses_image  # noqa: E402
from metrics import component_fit, load_taxonomy  # noqa: E402
from openui_validator import validate_many  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

TOKENIZER = GENUI / ".cache" / "inkling-tok" / "tokenizer.json"


def records_of(item):
    return sum(len(records(r["content"])) for r in item.get("tool_results") or [])


def richness(item, content, verdict, classes):
    context = [u for r in item.get("tool_results") or [] for u in image_urls(r["content"])]
    shown = items_shown(item, content)
    n = records_of(item)
    return {"has_image_data": bool(context), "uses_image": uses_image(verdict, context), "items_shown": shown,
            "records_shown": round(shown * n) if shown is not None and n else 0,
            "components": len(set(verdict["components"])),
            "component_fit": component_fit(verdict, {"expected_components": item["expected_slots"]}, classes)}


def run_richness(run_dir, config, classes, tok):
    run_dir = Path(run_dir)
    items_path = run_dir / "items.jsonl" if (run_dir / "items.jsonl").exists() else run_dir.parent / "items.jsonl"
    items = {i["id"]: i for i in map(json.loads, items_path.read_text().splitlines())}
    resp = [json.loads(l) for l in (run_dir / f"responses_{config}.jsonl").read_text().splitlines()]
    resp = [r for r in resp if "error" not in r and items.get(r["item_id"], {}).get("probe_kind") == "ui"]
    verdicts = validate_many([r.get("content") or "" for r in resp])
    rows = [(items[r["item_id"]], r, v) for r, v in zip(resp, verdicts) if v["valid"] and not r.get("tool_calls")]
    rich = [richness(it, r["content"], v, classes) for it, r, v in rows]
    with_images = [x for x in rich if x["has_image_data"]]
    shown = [x["items_shown"] for x in rich if x["items_shown"] is not None]
    return {"valid_ui": len(rows),
            "components": statistics.mean(x["components"] for x in rich) if rich else None,
            "image_when_data": (sum(x["uses_image"] for x in with_images), len(with_images)),
            "items_shown": statistics.mean(shown) if shown else None,
            "ui_tokens": statistics.median(len(tok.encode(r["content"], add_special_tokens=False).ids)
                                           for _, r, _ in rows) if rows else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", action="append", required=True, help="NAME[@CONFIG]=DIR,DIR... (one dir per seed)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = Tokenizer.from_file(str(TOKENIZER))
    _, classes = load_taxonomy()
    lines = ["| model | seeds | valid UIs (1st turn) | distinct components | image used when the data has one | "
             "share of records shown | median UI tokens |", "|---|---|---|---|---|---|---|"]
    out = {}
    for spec in args.spec:
        name, dirs = spec.split("=", 1)
        name, _, config = name.partition("@")
        per = [run_richness(d, config or "trigger", classes, tok) for d in dirs.split(",")]
        img_used, img_n = sum(p["image_when_data"][0] for p in per), sum(p["image_when_data"][1] for p in per)
        def mean(key, fmt):
            vals = [p[key] for p in per if p[key] is not None]
            return format(statistics.mean(vals), fmt) if vals else "—"
        image = f"{img_used}/{img_n} ({img_used / img_n:.0%})" if img_n else "—"
        out[name] = {"per_seed": per}
        lines.append(f"| {name}{'@' + config if config else ''} | {len(per)} | {mean('valid_ui', '.1f')} | "
                     f"{mean('components', '.2f')} | {image} | {mean('items_shown', '.3f')} | {mean('ui_tokens', '.0f')} |")
    Path(args.out).write_text("\n".join(lines) + "\n")
    Path(args.out).with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
