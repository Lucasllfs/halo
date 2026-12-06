"""Assemble SFT candidate rows (v0) from scored samples: the student sees only the one-line trigger.

Row kinds: ui (final answer after tools or without tools), text (trigger on, plain text), toolcall (UI mode,
the model calls a tool), followup (second turn), replay (no trigger, base model's own answer).
Only normalization of targets: a bare OpenUI program is wrapped in an ```openui-lang fence (inline mode format).
A deterministic 5% of scenario ids goes to the validation split (checkpoint selection; never the eval).

  python assemble_sft.py --runs runs --out runs/sft_v0
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval" / "validator"))
from metrics import load_taxonomy, score  # noqa: E402
from openui_validator import validate_many  # noqa: E402

from analyze_samples import LEAK_MARKERS, passes  # noqa: E402
from build_turns import first_turn_history  # noqa: E402
from clean_scenarios import RESERVED_RE  # noqa: E402

TRIGGER = (Path(__file__).resolve().parent.parent / "prompt" / "trigger.txt").read_text().strip()
FENCE_RE = re.compile(r"^[ \t]*```", re.M)
# self-correction left in a final answer (any mode): "wait, ...", "let me be precise", "hmm"
SELF_CORRECTION_RE = re.compile(r"\bwait\b(?:\s*[,—–:]|\s+-)|\blet me (?:re|be precise|double|correct)|\bhmm+\b|\brecheck", re.I)
VAL_SHARE = 0.05


def load(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def split_of(key):
    return "validation" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 1000 < VAL_SHARE * 1000 else "train"


def normalize(content, verdict):
    content = content.strip()
    if verdict["has_code"] and not verdict["fenced"]:
        return "```openui-lang\n" + content + "\n```"
    return content


def canonical_messages(msgs):
    """Tool-call arguments as JSON objects, as Inkling 2's chat template requires."""
    out = []
    for m in msgs:
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                args = c["function"]["arguments"]
                calls.append({**c, "function": {**c["function"], "arguments": json.loads(args) if isinstance(args, str) else args}})
            m = {**m, "tool_calls": calls}
        out.append(m)
    return out


def tool_call_ok(sample, sc):
    calls = sample.get("tool_calls") or []
    if not calls or (sample.get("content") or "").strip():
        return False, []
    params = {t["function"]["name"]: t["function"].get("parameters") or {} for t in sc["tools"]}
    clean = []
    for c in calls:
        fn = c.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            return False, []
        p = params.get(fn.get("name"))
        if p is None or not isinstance(args, dict):
            return False, []
        if any(r not in args for r in p.get("required") or []):
            return False, []
        if p.get("properties") and not set(args) <= set(p["properties"]):
            return False, []
        clean.append({"id": c.get("id") or f"call_{len(clean) + 1}", "type": "function",
                      "function": {"name": fn["name"], "arguments": args}})
    return True, clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--scenarios", default="runs/clean/scenarios.jsonl")
    ap.add_argument("--out", default="runs/sft_v0")
    args = ap.parse_args()
    runs = Path(args.runs)
    fams, classes = load_taxonomy()
    scen = {s["id"]: s for s in load(args.scenarios)}
    rows, stats = [], Counter()

    # ui + text turns: every sample file of first turns, scored here so the selection is reproducible
    first = [s for f in sorted((runs / "samples").glob("*_low_flex.jsonl")) for s in load(f)]
    first = [s for s in first if "error" not in s and s["scenario_id"] in scen]
    verdicts = validate_many([s["content"] for s in first])
    best = {}
    for s, v in zip(first, verdicts):
        sc = scen[s["scenario_id"]]
        m = score(v, sc, fams[sc["family"]], classes)
        m["leak"] = v["has_code"] and any(k in s["content"].lower() for k in LEAK_MARKERS)
        if not passes(m, sc) or s.get("finish_reason") != "stop" or SELF_CORRECTION_RE.search(s["content"]):
            continue
        key = (m["ui_score"], m["strict_valid"], -s["completion_tokens"])
        if s["scenario_id"] not in best or key > best[s["scenario_id"]][0]:
            best[s["scenario_id"]] = (key, s, v)
    for sid, (_, s, v) in best.items():
        sc = scen[sid]
        hist = first_turn_history(sc, normalize(s["content"], v))
        kind = "text" if sc["group"] == "text" else "ui"
        rows.append({"id": f"{kind}-{sid}", "kind": kind, "family": sc["family"], "language": sc["language"],
                     "split": split_of(sid), "teacher_system": s["system"], "reasoning_effort": s["reasoning_effort"],
                     "messages": [{"role": "system", "content": TRIGGER}] + hist, "tools": sc["tools"],
                     "reasoning": s.get("reasoning", ""), "source_sample": f"{s['system']}#{s['sample_idx']}"})
        stats[kind] += 1

    # tool-call turns in UI mode
    for s in load(runs / "turns" / "toolcall_low_flex.jsonl"):
        sc = scen.get(s["scenario_id"].removeprefix("tc-"))
        if "error" in s or sc is None:
            continue
        ok, calls = tool_call_ok(s, sc)
        stats["toolcall_seen"] += 1
        if not ok:
            continue
        msgs = [{"role": "system", "content": TRIGGER}, {"role": "user", "content": sc["user_request"]},
                {"role": "assistant", "content": "", "tool_calls": calls}]
        rows.append({"id": f"toolcall-{sc['id']}", "kind": "toolcall", "family": sc["family"], "language": sc["language"],
                     "split": split_of(sc["id"]), "teacher_system": s["system"], "reasoning_effort": s["reasoning_effort"],
                     "messages": msgs, "tools": sc["tools"], "reasoning": s.get("reasoning", "")})
        stats["toolcall"] += 1

    # follow-up turns
    fu_items = {r["id"]: r for r in load(runs / "turns" / "followup.jsonl")}
    fu_samples = [s for s in load(runs / "turns" / "followup_low_flex.jsonl") if "error" not in s and s["scenario_id"] in fu_items]
    fu_verdicts = validate_many([s["content"] for s in fu_samples],
                                bases=[fu_items[s["scenario_id"]]["base_program"] if fu_items[s["scenario_id"]]["expected_mode"] == "ui_patch" else None
                                       for s in fu_samples])
    for s, v in zip(fu_samples, fu_verdicts):
        item = fu_items[s["scenario_id"]]
        stats["followup_seen"] += 1
        mode = item["expected_mode"]
        if s.get("finish_reason") != "stop" or SELF_CORRECTION_RE.search(s["content"]):
            continue
        if s.get("tool_calls"):
            ok = False  # a turn that needs fresh data: left for a later multi-step builder
        elif mode == "text":
            ok = not v["has_code"] and bool(s["content"].strip())
        elif item["followup_type"] == "click":
            ok = v["valid"] if v["has_code"] else bool(s["content"].strip())  # a click may be answered in a sentence
        else:
            ok = v["has_code"] and v["valid"]
        if not ok:
            continue
        msgs = [{"role": "system", "content": TRIGGER}] + item["history"] + [
            {"role": "user", "content": item["user_request"]}, {"role": "assistant", "content": normalize(s["content"], v)}]
        rows.append({"id": item["id"], "kind": "followup", "followup_type": item["followup_type"], "family": item["family"],
                     "language": item["language"], "split": split_of(item["first_turn_id"]), "teacher_system": s["system"],
                     "reasoning_effort": s["reasoning_effort"], "messages": msgs, "tools": item["tools"],
                     "reasoning": s.get("reasoning", "")})
        stats[f"followup_{item['followup_type']}"] += 1

    # replay without trigger
    replay_items = {r["id"]: r for r in load(runs / "replay" / "prompts.jsonl")}
    replay_seen = set()
    for s in load(runs / "replay" / "responses_high_flex.jsonl"):
        item = replay_items.get(s["scenario_id"])
        if s["scenario_id"] in replay_seen:
            continue
        replay_seen.add(s["scenario_id"])
        if "error" in s or item is None or s.get("finish_reason") not in ("stop", "tool_calls"):
            continue
        msgs = ([{"role": "system", "content": item["system"]}] if item["system"] else []) + item["history"] + [
            {"role": "user", "content": item["user_request"]}]
        if item.get("stop_before_tools"):
            ok, calls = tool_call_ok(s, item)
            if ok:
                msgs.append({"role": "assistant", "content": "", "tool_calls": calls})
            elif s["content"].strip() and not s.get("tool_calls"):
                msgs.append({"role": "assistant", "content": s["content"].strip()})
            else:
                continue
        else:
            if not s["content"].strip() or FENCE_RE.search(s["content"]) and "openui" in s["content"]:
                continue
            msgs.append({"role": "assistant", "content": s["content"].strip()})
        rows.append({"id": item["id"], "kind": "replay", "family": item["family"], "language": "en",
                     "split": split_of(item["id"]), "teacher_system": "none", "reasoning_effort": s["reasoning_effort"],
                     "messages": msgs, "tools": item["tools"], "reasoning": s.get("reasoning", ""), "source": item["source"]})
        stats["replay"] += 1

    # eval-only topics stay out of every row, replay included
    kept = [r for r in rows if not RESERVED_RE.search(" ".join(
        m["content"] for m in r["messages"] if m["role"] == "user" and isinstance(m.get("content"), str)))]
    stats["dropped_reserved_topic"] = len(rows) - len(kept)
    rows = kept

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
    # Every row carries every column, empty of its type where a kind has none: loaders infer the schema from the
    # first rows, and a column that starts all-null is typed null.
    empty = {}
    for r in rows:
        for k, v in r.items():
            empty.setdefault(k, type(v)())
    for split, items in by_split.items():
        with open(out / f"{split}.jsonl", "w") as fh:
            for r in items:
                row = {k: r.get(k, e) for k, e in empty.items()}
                fh.write(json.dumps({**row, "messages": canonical_messages(r["messages"])}, ensure_ascii=False) + "\n")
    report = {"rows": len(rows), "by_kind": dict(Counter(r["kind"] for r in rows)),
              "by_split": {k: len(v) for k, v in by_split.items()}, "counters": dict(stats),
              "ui_by_family": dict(Counter(r["family"] for r in rows if r["kind"] == "ui")),
              "by_language": dict(Counter(r["language"] for r in rows)),
              "first_turn_scenarios": len(scen), "first_turn_with_a_pass": len(best),
              "trigger": TRIGGER}
    (out / "stats.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
