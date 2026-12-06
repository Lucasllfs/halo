"""Build extra UI-mode turns from train scenarios.

toolcall: the request with its tools declared, cut before the tool results (the model must call a tool).
followup: a passing first turn (from scored samples) plus the user's next message (click / edit / question /
          form_submit), so the model learns to continue a UI conversation; edits carry the previous program.

  python build_turns.py toolcall --scenarios runs/clean/scenarios.jsonl --n 700 --out runs/turns/toolcall.jsonl
  python build_turns.py followup --scenarios ... --samples runs/samples/x.jsonl --scored runs/samples/x.scored.jsonl \
      --out runs/turns/followup.jsonl
"""

import argparse
import json
import random
import re
from pathlib import Path

FENCE_RE = re.compile(r"```[ \t]*openui[\w-]*[^\n]*\n(.*?)(?:```|\Z)", re.S)
MODE_BY_TYPE = {"question": "text", "edit": "ui_patch", "click": "ui", "form_submit": "ui"}


def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def program_of(content):
    blocks = FENCE_RE.findall(content)
    if blocks:
        return "\n".join(b.strip() for b in blocks)
    return content.strip() if re.search(r"^\s*root\s*=", content, re.M) else ""


def first_turn_history(sc, answer):
    hist = [{"role": "user", "content": sc["user_request"]}]
    if sc.get("tool_calls"):
        hist.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": c["id"], "type": "function",
             "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)}}
            for c in sc["tool_calls"]]})
        for r in sc["tool_results"]:
            content = r["content"] if isinstance(r["content"], str) else json.dumps(r["content"], ensure_ascii=False)
            hist.append({"role": "tool", "tool_call_id": r["tool_call_id"], "content": content})
    hist.append({"role": "assistant", "content": answer})
    return hist


def build_toolcall(args):
    rng = random.Random(args.seed)
    scen = [s for s in load(args.scenarios) if s["group"] == "tool"]
    rng.shuffle(scen)
    out = []
    for s in scen[:args.n]:
        out.append({**s, "id": f"tc-{s['id']}", "turn": "toolcall", "stop_before_tools": True,
                    "expected_mode": "tool_call", "first_turn_id": s["id"]})
    return out


def build_followup(args):
    rng = random.Random(args.seed)
    scen = {s["id"]: s for s in load(args.scenarios)}
    samples = {(r["scenario_id"], r["sample_idx"]): r for r in load(args.samples) if "error" not in r}
    passing = {}
    for r in load(args.scored):
        if r["metrics"]["pass"] and r["group"] in ("tool", "no_tool"):
            passing.setdefault(r["scenario_id"], []).append(r["sample_idx"])
    out = []
    for sid, idxs in passing.items():
        sc = scen.get(sid)
        fus = [f for f in (sc or {}).get("followups") or [] if isinstance(f, dict) and f.get("type") in MODE_BY_TYPE and f.get("text")]
        if not sc or not fus:
            continue
        answer = samples[(sid, rng.choice(idxs))]["content"]
        fu = rng.choice(fus)
        item = {"id": f"fu-{sid}-{fu['type']}", "family": sc["family"], "group": sc["group"], "split": "train",
                "language": sc["language"], "turn": "followup", "followup_type": fu["type"], "first_turn_id": sid,
                "history": first_turn_history(sc, answer), "user_request": fu["text"], "tools": sc["tools"],
                "tool_calls": [], "tool_results": sc["tool_results"], "required_facts": [],
                "expected_mode": MODE_BY_TYPE[fu["type"]], "base_program": program_of(answer), "today": sc.get("today")}
        out.append(item)
    rng.shuffle(out)
    return out[:args.n] if args.n else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["toolcall", "followup"])
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--samples")
    ap.add_argument("--scored")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = build_toolcall(args) if args.kind == "toolcall" else build_followup(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {}
    for r in rows:
        k = r.get("followup_type", r.get("turn"))
        counts[k] = counts.get(k, 0) + 1
    print(json.dumps({"rows": len(rows), "by_type": counts}))


if __name__ == "__main__":
    main()
