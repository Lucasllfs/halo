"""Mean and sample std over sampling seeds of the probe's headline numbers, per model, from the report.json files
run_probe.py wrote (nothing is sampled or scored again). A model is NAME[@CONFIG]=DIR[,DIR...], one report directory per seed (CONFIG defaults to trigger).

    python seeds.py sft1-642=results/sft1-642,results/sft1-642/seed1,results/sft1-642/seed2 ... --out results/x.md
"""

import argparse
import json
import statistics
from pathlib import Path

ROWS = [
    ("Probe UI Score", lambda s, r: s["probe_ui_score"]),
    ("UI Score, first-turn UI", lambda s, r: s["ui_score_first_turn_ui"]),
    ("Valid UI, first-turn UI (of 150)", lambda s, r: s["valid_ui_first_turn"]["k"]),
    ("Decision UI / text / tool (of 210)", lambda s, r: s["decision_accuracy"]["k"]),
    ("Text request answered in text (of 33)", lambda s, r: s["decision_by_expected"]["text"]["k"]),
    ("Tool request calls the tool (of 18)", lambda s, r: s["decision_by_expected"]["tool"]["k"]),
    ("Hit max_tokens (of 210)", lambda s, r: s["tokens"]["finish_length"]),
    ("No trigger: reasons (of 30)", lambda s, r: r["with_reasoning"]["k"]),
    ("No trigger: tool when it should (of 10)", lambda s, r: r["tool_call_when_expected"]["k"]),
    ("No trigger: tool when it should not (of 20)", lambda s, r: r["tool_call_when_not_expected"]["k"]),
    ("No trigger: OpenUI (of 30)", lambda s, r: r["openui_without_trigger"]["k"]),
]


def load(spec: str):
    name, dirs = spec.split("=", 1)
    reports = [json.loads((Path(d) / "report.json").read_text()) for d in dirs.split(",")]
    config = name.split("@", 1)[1] if "@" in name else "trigger"
    return name, [(rep["configs"][config], rep["replay"]) for rep in reports], [rep["seed"] for rep in reports]


def cell(values) -> str:
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.3f} ± {sd:.3f}" if isinstance(values[0], float) else f"{mean:.1f} ± {sd:.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    models = [load(m) for m in args.models]
    lines = ["| | " + " | ".join(f"{n} (seeds {','.join(map(str, s))})" for n, _, s in models) + " |",
             "|---|" + "---|" * len(models)]
    for row, get in ROWS:
        lines.append(f"| {row} | " + " | ".join(cell([get(s, r) for s, r in runs]) for _, runs, _ in models) + " |")
    lines += ["", "Mean ± sample std over the seeds listed; one seed shows ± 0."]
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
