"""Score the teacher v1 x v2, effort low x medium runs and lay out v1/v2 pairs for a person to compare.

  python ab_report.py --scenarios runs/rich_v2/ab_inputs/ab.jsonl --samples runs/rich_v2/ab_out/ab_*.jsonl \
      --out results/rich_v2/ab_summary.json
  python ab_report.py ... --pairs-effort low --pairs runs/rich_v2/ab_out/pairs.json
"""

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from analyze_samples import LEAK_MARKERS, passes
from images import image_urls, uses_image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval" / "validator"))
from metrics import load_taxonomy, score  # noqa: E402
from openui_validator import validate_many  # noqa: E402

NAME_KEYS = ("title", "name", "headline", "hotel", "product", "airline", "subject", "merchant", "summary", "symbol",
             "ticker", "description", "date", "id")


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]


def records(content):
    """The longest list of objects in a tool result: the items an answer could show."""
    lists = []

    def walk(value):
        if isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            if value and all(isinstance(v, dict) for v in value):
                lists.append(value)
            for v in value:
                walk(v)

    walk(content)
    return max(lists, key=len, default=[])


def items_shown(scenario, answer):
    """Share of records whose name (first 20 characters) or URL appears in the answer; None without records."""
    found = [r for result in scenario.get("tool_results") or [] for r in records(result["content"])]
    if len(found) < 2:
        return None
    low = answer.lower()
    shown = 0
    for record in found:
        name = next((str(record[k]) for k in NAME_KEYS if isinstance(record.get(k), str) and record[k]), "")
        url = record.get("url")
        shown += bool(name and name[:20].lower() in low or isinstance(url, str) and url in answer)
    return shown / len(found)


def scored(scenarios, paths, per_scenario):
    families, classes = load_taxonomy()
    # an interrupted run may have left extra samples in one file: every system gets the same number
    samples = [r for p in paths for r in load_jsonl(p)
               if r["scenario_id"] in scenarios and "error" not in r and r["sample_idx"] < per_scenario]
    verdicts = validate_many([s["content"] for s in samples])
    for s, v in zip(samples, verdicts):
        sc = scenarios[s["scenario_id"]]
        metrics = score(v, sc, families[sc["family"]], classes)
        metrics["leak"] = any(k in s["content"].lower() for k in LEAK_MARKERS) and v["has_code"]
        context = [u for r in sc.get("tool_results") or [] for u in image_urls(r["content"])]
        s.update(metrics=metrics, passed=passes(metrics, sc), components=sorted(set(v["components"])),
                 has_code=v["has_code"], has_image_data=bool(context), uses_image=uses_image(v, context),
                 items_shown=items_shown(sc, s["content"]) if v["has_code"] else None,
                 called_tool_again=bool(s.get("tool_calls")))
    return samples


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else None


def summarize(rows):
    good = [r for r in rows if r["passed"]]
    by_scenario = defaultdict(bool)
    for r in rows:
        by_scenario[r["scenario_id"]] |= r["passed"]
    with_image = [r for r in good if r["has_image_data"]]
    return {
        "samples": len(rows), "pass_rate": mean([float(r["passed"]) for r in rows]),
        "scenarios_with_a_pass": mean([float(v) for v in by_scenario.values()]),
        "called_tool_again": mean([float(r["called_tool_again"]) for r in rows]),
        "finish_length": sum(r["finish_reason"] == "length" for r in rows),
        "completion_tokens_median": statistics.median(r["completion_tokens"] for r in rows),
        "reasoning_chars_median": statistics.median(len(r.get("reasoning") or "") for r in rows),
        # richness, over the answers that passed
        "components_mean": mean([len(r["components"]) for r in good if r["has_code"]]),
        "components_seen": len(set().union(*(r["components"] for r in good))) if good else 0,
        "uses_image_when_data_has": mean([float(r["uses_image"]) for r in with_image]),
        "items_shown": mean([r["items_shown"] for r in good]),
        "fact_coverage": mean([r["metrics"].get("coverage") for r in good]),
    }


def pairs(scenarios, rows, effort, n, out, seed=11):
    """Blind v1/v2 pairs (first passing answer of each) for scenarios where both prompts have one."""
    best = defaultdict(dict)
    for r in sorted(rows, key=lambda r: r["sample_idx"]):
        if r["passed"] and r["has_code"] and r["reasoning_effort"] == effort:
            best[r["scenario_id"]].setdefault(r["system"], r)
    ids = sorted(i for i, v in best.items() if len(v) == 2)
    rng = random.Random(seed)
    rng.shuffle(ids)
    items = []
    for sid in ids[:n]:
        sc, candidates = scenarios[sid], list(best[sid].items())
        rng.shuffle(candidates)
        items.append({"id": sid, "family": sc["family"], "language": sc["language"], "source": sc.get("source", ""),
                      "user_request": sc["user_request"], "tool_calls": sc.get("tool_calls") or [],
                      "tool_results": sc.get("tool_results") or [],
                      "candidates": [{"key": f"{system}|{effort}", "label": system, "content": r["content"], "notes": ""}
                                     for system, r in candidates]})
    Path(out).write_text(json.dumps({"title": "Qual é a melhor?", "mode": "best", "blind": True, "items": items},
                                    ensure_ascii=False))
    return len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs")
    ap.add_argument("--pairs-effort", default="low")
    ap.add_argument("--pairs-n", type=int, default=30)
    ap.add_argument("--per-scenario", type=int, default=1)
    args = ap.parse_args()
    scenarios = {s["id"]: s for s in load_jsonl(args.scenarios)}
    rows = scored(scenarios, args.samples, args.per_scenario)
    groups = defaultdict(list)
    for r in rows:
        groups[f"{r['system']}|{r['reasoning_effort']}"].append(r)
    summary = {name: summarize(group) for name, group in sorted(groups.items())}
    for name, group in sorted(groups.items()):
        for source, keep in (("real", True), ("not_real", False)):
            part = [r for r in group if ("-real-" in r["scenario_id"]) == keep]
            if part:
                summary[name][source] = {k: summarize(part)[k] for k in ("samples", "pass_rate", "uses_image_when_data_has")}
    Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    if args.pairs:
        print("pairs:", pairs(scenarios, rows, args.pairs_effort, args.pairs_n, args.pairs))


if __name__ == "__main__":
    main()
