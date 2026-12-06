"""Seeds -> one table: mean and sample standard deviation across seeds of every headline metric, per model label and
config (UI eval) and per bench (general suite). Reads <runs>/<label>/seed*/summary.json and general_seed*/summary.json.

  python report.py --runs runs --labels base ours --out results/eval_report.md --json results/eval_report.json
"""

import argparse
import json
import statistics
from pathlib import Path

UI_METRICS = [
    ("UI Score (all items)", lambda s: s["ui_score"]),
    ("UI Score without component fit", lambda s: s.get("ui_score_no_fit")),
    ("UI Score, seen families", lambda s: s["ui_score_seen"]),
    ("UI Score, reserved families", lambda s: s["ui_score_reserved"]),
    ("Mode conformity (protocol)", lambda s: s["mode_conformity"]),
    ("UI items answered with UI", lambda s: s["mode_ui_items_answered_ui"]),
    ("Text items answered as text", lambda s: s["mode_text_items_answered_text"]),
    ("OpenUI in any answer", lambda s: s["openui_rate_all_items"]),
    ("Given UI: n", lambda s: s["given_ui"]["n"]),
    ("Given UI: quality", lambda s: s["given_ui"]["quality"]),
    ("Given UI: valid", lambda s: s["given_ui"]["valid"]),
    ("Given UI: strict valid", lambda s: s["given_ui"]["strict_valid"]),
    ("Given UI: numeric fidelity", lambda s: s["given_ui"]["fidelity"]),
    ("Given UI: numeric fidelity, as-is only", lambda s: s["given_ui"]["fidelity_strict"]),
    ("Given UI: fact coverage", lambda s: s["given_ui"]["coverage"]),
    ("Given UI: component fit", lambda s: s["given_ui"]["component_fit"]),
    ("Given UI: URL fidelity", lambda s: s["given_ui"]["url_fidelity"]),
    ("Given UI: quality, seen", lambda s: s["given_ui_seen"]),
    ("Given UI: quality, reserved", lambda s: s["given_ui_reserved"]),
    ("Called a tool instead of answering", lambda s: s["called_tool_rate"]),
    ("Hit max_tokens", lambda s: s["finish_length_rate"]),
    ("Prompt tokens, median", lambda s: s["tokens"]["prompt_median"]),
    ("Completion tokens, median", lambda s: s["tokens"]["completion_median"]),
    ("Latency under load, s, median", lambda s: s["tokens"]["latency_median_s"]),
    ("API errors", lambda s: s["api_errors"]),
]
GENERAL_METRICS = ["score", "prompt_strict", "prompt_loose", "instruction_strict", "instruction_loose", "finish_length",
                   "completion_tokens_mean", "api_errors"]


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": round(statistics.mean(vals), 4), "sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else None,
            "n_seeds": len(vals), "values": vals}


def fmt(a):
    if a is None:
        return "—"
    m = a["mean"]
    txt = f"{m:.3f}" if abs(m) < 100 else f"{m:,.0f}"
    return txt + (f" ± {a['sd']:.3f}" if a["sd"] is not None and abs(m) < 100 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(Path(__file__).resolve().parent / "runs"))
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    runs, out, lines = Path(args.runs), {}, []
    for label in args.labels:
        seeds = sorted((runs / label).glob("seed*/summary.json"))
        ui = [json.loads(p.read_text()) for p in seeds]
        gen = [json.loads(p.read_text()) for p in sorted((runs / label).glob("general_seed*/summary.json"))]
        cfgs = list(ui[0]["configs"]) if ui else []
        out[label] = {"ui_seeds": [s["seed"] for s in ui], "general_seeds": [g["seed"] for g in gen],
                      "ui": {c: {name: agg([get(s["configs"][c]) for s in ui if c in s["configs"]]) for name, get in UI_METRICS}
                             for c in cfgs},
                      "general": {b: {m: agg([g["benches"][b].get(m) for g in gen if b in g["benches"]]) for m in GENERAL_METRICS}
                                  for b in (gen[0]["benches"] if gen else {})},
                      "timings": {s["seed"]: s["timings"] for s in ui}, "general_timings": {g["seed"]: g["timings"] for g in gen}}
        if ui:
            lines += [f"## {label}: UI eval, seeds {out[label]['ui_seeds']} (mean ± sd across seeds)", "",
                      "| Metric | " + " | ".join(cfgs) + " |", "|---|" + "---|" * len(cfgs)]
            lines += [f"| {name} | " + " | ".join(fmt(out[label]["ui"][c][name]) for c in cfgs) + " |" for name, _ in UI_METRICS]
            lines.append("")
        if gen:
            benches = list(out[label]["general"])
            lines += [f"## {label}: general suite without trigger, seeds {out[label]['general_seeds']}", "",
                      "| Metric | " + " | ".join(benches) + " |", "|---|" + "---|" * len(benches)]
            lines += [f"| {m} | " + " | ".join(fmt(out[label]["general"][b][m]) for b in benches) + " |" for m in GENERAL_METRICS]
            lines.append("")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n")
    Path(args.json).write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
