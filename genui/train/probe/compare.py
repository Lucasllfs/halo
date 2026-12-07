"""One table of several probe reports (columns: the base under each config, then each checkpoint), from the
report.json and scored_*.jsonl that run_probe.py wrote; nothing is sampled or scored again.

    python compare.py results/base results/sft1-107 results/sft1-214 --out results/sft1_table.md
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def rate(s):
    return f"{s['rate']:.3f} ({s['k']}/{s['n']})" if s["rate"] is not None else "—"


def columns(dirs):
    for d in dirs:
        rep = json.loads((Path(d) / "report.json").read_text())
        for config, summary in rep["configs"].items():
            name = rep["label"] if len(rep["configs"]) == 1 else f"{rep['label']} ({config})"
            yield name, Path(d), config, summary, rep["replay"]


def family_validity(path):
    by = defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["kind"] == "ui":
            by[r["family"]].append(bool(r["metrics"].get("valid")) and r["predicted"] == "ui")
    return {f: sum(v) for f, v in by.items()}, {f: len(v) for f, v in by.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cols = list(columns(args.dirs))
    rows = [
        ("Probe UI Score (ui + text + followup)", lambda s, r: f"{s['probe_ui_score']:.3f}"),
        ("UI Score, first-turn UI", lambda s, r: f"{s['ui_score_first_turn_ui']:.3f}"),
        ("Valid UI, first-turn UI", lambda s, r: rate(s["valid_ui_first_turn"])),
        ("Valid UI, every item expecting UI", lambda s, r: rate(s["valid_ui_all_expected_ui"])),
        ("Decision UI / text / tool", lambda s, r: rate(s["decision_accuracy"])),
        ("Decision, expected text", lambda s, r: rate(s["decision_by_expected"]["text"])),
        ("Decision, expected tool", lambda s, r: rate(s["decision_by_expected"]["tool"])),
        ("Hit max_tokens (trigger items)", lambda s, r: str(s["tokens"]["finish_length"])),
        ("Completion tokens, median", lambda s, r: str(s["tokens"]["completion_median"])),
        ("No trigger: reasons", lambda s, r: rate(r["with_reasoning"])),
        ("No trigger: calls the tool when it should", lambda s, r: rate(r["tool_call_when_expected"])),
        ("No trigger: calls a tool when it should not", lambda s, r: rate(r["tool_call_when_not_expected"])),
        ("No trigger: OpenUI", lambda s, r: rate(r["openui_without_trigger"])),
        ("No trigger: reasoning tokens, median", lambda s, r: str(r["tokens"]["reasoning_median"])),
    ]
    lines = ["| | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for name, get in rows:
        lines.append(f"| {name} | " + " | ".join(get(s, r) for _, _, _, s, r in cols) + " |")
    lines += ["", "Invalid first-turn and follow-up UIs by first failure:", ""]
    codes = sorted({c for *_, s, _ in cols for c in s["invalid_ui_items_by_first_error"]})
    lines += ["| first failure | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for code in codes:
        lines.append(f"| {code} | " + " | ".join(str(s["invalid_ui_items_by_first_error"].get(code, 0))
                                                 for *_, s, _ in cols) + " |")
    lines += ["", "Valid first-turn UIs by family (valid / items):", ""]
    fams = None
    per = []
    for name, d, config, s, r in cols:
        ok, n = family_validity(d / f"scored_{config}.jsonl")
        fams = fams or sorted(n)
        per.append((ok, n))
    lines += ["| family | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for f in fams:
        lines.append(f"| {f} | " + " | ".join(f"{ok.get(f, 0)}/{n.get(f, 0)}" for ok, n in per) + " |")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
