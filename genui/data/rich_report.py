"""Numbers of the S2.5 full run and of the person's blind votes, written under results/rich_v2/.
Needs runs/rich_v2/ (private HF dataset) and the scores of analyze_samples.py in full_out/full.scored.jsonl.

  python rich_report.py
"""

import collections
import json
import sys
from pathlib import Path

from analyze_samples import COVERAGE_MIN, FIDELITY_MIN, FIT_MIN, LEAK_MARKERS
from diagnose_ui import measure, summarize
from images import image_urls, uses_image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval" / "validator"))
from openui_validator import validate_many  # noqa: E402

RUNS, OUT = HERE / "runs" / "rich_v2", HERE / "results" / "rich_v2"


def load(path):
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")
    print(name)


def failure_reasons(metrics, content):
    if not content.strip():  # without tool declarations a repeated tool call comes back as an empty answer
        return ["empty"]
    if not metrics["mode_ok"]:
        return ["wrong_mode"]
    reasons = [name for name, bad in (("invalid_ui", not metrics["valid"]), ("leak_marker", metrics.get("leak"))) if bad]
    for key, low in (("fidelity", FIDELITY_MIN), ("coverage", COVERAGE_MIN), ("component_fit", FIT_MIN), ("url_fidelity", 1.0)):
        if metrics.get(key) is not None and metrics[key] < low:
            reasons.append(key)
    return reasons


def main():
    scenarios = {s["id"]: s for s in load(RUNS / "full_inputs" / "full.jsonl")}
    scored = load(RUNS / "full_out" / "full.scored.jsonl")
    raw = {(r["scenario_id"], r["sample_idx"]): r for r in load(RUNS / "full_out" / "full_teacher_v2_low.jsonl")}
    content = lambda r: raw[(r["scenario_id"], r["sample_idx"])]["content"] or ""
    origin = lambda i: "real" if "-real-" in i else "enriched"

    passing = dict.fromkeys(scenarios, 0)
    for r in scored:
        passing[r["scenario_id"]] += r["metrics"]["pass"]
    failed = [r for r in scored if not r["metrics"]["pass"]]
    reasons = [(r, failure_reasons(r["metrics"], content(r))) for r in failed]
    only = collections.Counter(why[0] for _, why in reasons if len(why) == 1)
    markers = collections.Counter(k for r, why in reasons if why == ["leak_marker"] for k in LEAK_MARKERS
                                  if k in content(r).lower())
    counts = {"scenarios": len(scenarios), "samples": len(scored), "passing_samples": len(scored) - len(failed),
              "scenarios_by_passing_samples": dict(sorted(collections.Counter(passing.values()).items())),
              "failure_reasons": dict(collections.Counter(w for _, why in reasons for w in why).most_common()),
              "failed_only_for": dict(only.most_common()), "markers_when_only_leak": dict(markers.most_common()),
              "by_origin": {}}
    for name in ("real", "enriched"):
        rows = [r for r in scored if origin(r["scenario_id"]) == name]
        ids = [i for i in scenarios if origin(i) == name]
        counts["by_origin"][name] = {"scenarios": len(ids), "scenarios_with_a_pass": sum(passing[i] > 0 for i in ids),
                                     "pass_rate": round(sum(r["metrics"]["pass"] for r in rows) / len(rows), 4)}
    write("full_run_counts.json", counts)

    # image use of the passing answers: the first one per scenario against any of them
    urls = {i: [u for t in s.get("tool_results") or [] for u in image_urls(t["content"])] for i, s in scenarios.items()}
    good = sorted((r for r in scored if r["metrics"]["pass"]), key=lambda r: r["sample_idx"])
    with_image = [r for r in good if urls[r["scenario_id"]]]
    used = [uses_image(v, urls[r["scenario_id"]]) for r, v in
            zip(with_image, validate_many([content(r) for r in with_image]))]
    first, some, family = {}, collections.defaultdict(bool), collections.defaultdict(lambda: [0, 0])
    for r, u in zip(with_image, used):
        i = r["scenario_id"]
        first.setdefault(i, u)
        some[i] |= u
        cell = family[f"{origin(i)}/{scenarios[i]['family']}"]
        cell[0] += 1
        cell[1] += u
    by_choice = {}
    for name in ("real", "enriched", "all"):
        ids = [i for i in first if name in ("all", origin(i))]
        by_choice[name] = {"scenarios_with_image_and_a_pass": len(ids), "first_passing_uses_image": sum(first[i] for i in ids),
                           "some_passing_uses_image": sum(some[i] for i in ids)}
    write("image_use.json", {"by_choice": by_choice, "passing_answers_by_family": {
        k: {"with_image_data": n, "use_it": u, "share": round(u / n, 4)} for k, (n, u) in sorted(family.items())}})

    # richness, same measures as the SFT v0 diagnosis
    first_pass = {}
    for r in good:
        first_pass.setdefault(r["scenario_id"], r)
    rows = [{"family": scenarios[i]["family"], "messages": [
        {"role": "user", "content": scenarios[i]["user_request"]},
        {"role": "tool", "content": json.dumps([t["content"] for t in scenarios[i]["tool_results"]], ensure_ascii=False)},
        {"role": "assistant", "content": content(r)}]} for i, r in first_pass.items()]
    write("diagnosis_after.json", {"inputs": "first passing answer per scenario of the full run", **summarize(measure(rows))})
    before = [r for r in load(HERE / "runs" / "sft_v0" / "train.jsonl")
              if r.get("kind", "ui") == "ui" and any(m["role"] == "tool" for m in r["messages"])]
    write("diagnosis_before_tool_only.json",
          {"inputs": "runs/sft_v0/train.jsonl, UI rows with a tool message", **summarize(measure(before))})

    votes = json.loads((RUNS / "ab_out" / "pair_choices.json").read_text())
    tally = collections.Counter((origin(i), v[0].split("|")[0]) for i, v in votes.items() if v)
    write("pair_votes.json", {"pairs": len(votes), "teacher_v2": tally[("real", "teacher_v2")] + tally[("enriched", "teacher_v2")],
                              "teacher_v1": tally[("real", "teacher_v1")] + tally[("enriched", "teacher_v1")],
                              "note": "blind pairs, best of two; v1 sampled with tools declared, v2 without"})


if __name__ == "__main__":
    main()
