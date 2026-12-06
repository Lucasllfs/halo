"""Score sampled responses with the validator + deterministic metrics and print a summary.

  python analyze_samples.py --scenarios s.jsonl --samples a.jsonl [b.jsonl ...] --out scored.jsonl
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval" / "validator"))
from metrics import load_taxonomy, score  # noqa: E402
from openui_validator import validate_many  # noqa: E402

LEAK_MARKERS = ("wait,", "actually ", "let me recheck", "hmm", "recheck:", "i think", "let me re")
FIDELITY_MIN, COVERAGE_MIN, FIT_MIN = 0.95, 0.5, 0.5


def passes(m, sc):
    if not m["mode_ok"]:
        return False
    if sc.get("expected_mode", "ui") == "text":
        return True
    if not m["valid"] or m.get("leak"):
        return False
    for key, lo in (("fidelity", FIDELITY_MIN), ("coverage", COVERAGE_MIN), ("component_fit", FIT_MIN), ("url_fidelity", 1.0)):
        if m.get(key) is not None and m[key] < lo:
            return False
    return True


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    fams, classes = load_taxonomy()
    scen = {json.loads(l)["id"]: json.loads(l) for l in Path(args.scenarios).read_text().splitlines() if l.strip()}
    samples = []
    for path in args.samples:
        samples += [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    ok = [s for s in samples if "error" not in s and s["scenario_id"] in scen]
    errors = len(samples) - len(ok)
    verdicts = validate_many([s["content"] for s in ok])
    groups = defaultdict(list)
    with open(args.out, "w") as fh:
        for s, v in zip(ok, verdicts):
            sc = scen[s["scenario_id"]]
            m = score(v, sc, fams[sc["family"]], classes)
            low = s["content"].lower()
            m["leak"] = any(k in low for k in LEAK_MARKERS) and v["has_code"]
            m["pass"] = passes(m, sc)
            rec = {**{k: s[k] for k in ("scenario_id", "family", "sample_idx", "reasoning_effort", "system")},
                   "group": sc["group"], "metrics": m, "errors": v["errors"][:5], "components": v["components"],
                   "completion_tokens": s["completion_tokens"], "reasoning_tokens": s["reasoning_tokens"],
                   "prompt_tokens": s["prompt_tokens"], "cached_tokens": s["cached_tokens"], "usd": s["usd"],
                   "finish_reason": s["finish_reason"]}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            groups[(s["system"], s["reasoning_effort"])].append((rec, sc))
    summary = {"api_errors": errors}
    for key, rows in sorted(groups.items()):
        by_scen = defaultdict(list)
        for rec, _ in rows:
            by_scen[rec["scenario_id"]].append(rec["metrics"]["pass"])
        out = {
            "n": len(rows), "usd": round(sum(r["usd"] for r, _ in rows), 5),
            "usd_per_sample": round(sum(r["usd"] for r, _ in rows) / len(rows), 6),
            "mode_ok": mean([float(r["metrics"]["mode_ok"]) for r, _ in rows]),
            "fenced_when_code": mean([float(r["metrics"]["fenced"]) for r, sc in rows if sc.get("expected_mode") == "ui" and r["metrics"]["mode_ok"]]),
            "valid_ui": mean([float(r["metrics"]["valid"]) for r, sc in rows if sc.get("expected_mode") == "ui"]),
            "strict_valid_ui": mean([float(r["metrics"]["strict_valid"]) for r, sc in rows if sc.get("expected_mode") == "ui"]),
            "fidelity": mean([r["metrics"].get("fidelity") for r, _ in rows]),
            "coverage": mean([r["metrics"].get("coverage") for r, _ in rows]),
            "component_fit": mean([r["metrics"].get("component_fit") for r, _ in rows]),
            "leak": mean([float(r["metrics"]["leak"]) for r, _ in rows]),
            "pass_rate": mean([float(r["metrics"]["pass"]) for r, _ in rows]),
            "scenarios_with_a_pass": round(sum(any(v) for v in by_scen.values()) / len(by_scen), 4),
            "completion_tokens_median": statistics.median(r["completion_tokens"] for r, _ in rows),
            "completion_tokens_p90": sorted(r["completion_tokens"] for r, _ in rows)[int(0.9 * len(rows))],
            "reasoning_tokens_median": statistics.median(r["reasoning_tokens"] for r, _ in rows),
            "finish_length": sum(1 for r, _ in rows if r["finish_reason"] == "length"),
            "cached_share": round(sum(r["cached_tokens"] for r, _ in rows) / max(1, sum(r["prompt_tokens"] for r, _ in rows)), 4),
            "mode_ok_by_group": {g: mean([float(r["metrics"]["mode_ok"]) for r, sc in rows if sc["group"] == g]) for g in ("tool", "no_tool", "text")},
            "pass_by_group": {g: mean([float(r["metrics"]["pass"]) for r, sc in rows if sc["group"] == g]) for g in ("tool", "no_tool", "text")},
        }
        summary[f"{key[0]}|effort={key[1]}"] = out
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
