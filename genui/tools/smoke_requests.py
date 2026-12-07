"""Smoke test of a model trained for a few steps on the SFT rows: about 20 requests built from validation rows (never
eval items), sent as run_eval.py sends them, then three checks: plain chat without the trigger still reasons, the
trigger yields a valid UI, and no reasoning cites rules.

    python smoke_requests.py build  --rows validation.jsonl --out requests.jsonl                  (local)
    python smoke_requests.py send   --requests requests.jsonl --out responses.jsonl               (in the vLLM job)
    python smoke_requests.py report --requests requests.jsonl --responses responses.jsonl --out report.json  (local)

Chat requests reuse replay rows, whose stored reasoning is the base model's answer to the same prompt at the same
effort, so the reasoning length has a reference.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = {"chat_high": 6, "chat_low": 3, "chat_toolcall": 2, "ui": 8, "text": 2, "toolcall": 2, "followup": 2}


def load(path):
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]


def build(args):
    rows = load(args.rows)
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    def is_call(r):
        return bool(r["messages"][-1].get("tool_calls"))

    pools = {
        "chat_high": [r for r in rows if r["kind"] == "replay" and not is_call(r)],
        "chat_low": [r for r in rows if r["kind"] == "replay" and not is_call(r)][PLAN["chat_high"]:],
        "chat_toolcall": [r for r in rows if r["kind"] == "replay" and is_call(r)],
        "ui": [r for r in rows if r["kind"] == "ui"],
        "text": [r for r in rows if r["kind"] == "text"],
        "toolcall": [r for r in rows if r["kind"] == "toolcall"],
        "followup": [r for r in rows if r["kind"] == "followup"],
    }
    out = []
    for group, n in PLAN.items():
        for r in pools[group][:n]:
            last = r["messages"][-1]
            history = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in r["messages"][:-1]]
            out.append({"id": f"{group}:{r['id']}", "group": group, "messages": history,
                        "tools": json.loads(r["tools"]), "reasoning_effort": "low" if group == "chat_low" else r["reasoning_effort"],
                        "target_reasoning_chars": len(last.get("reasoning_content") or "")})
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print({g: sum(r["group"] == g for r in out) for g in PLAN})


def send(args):
    import httpx

    server, model = os.environ["VLLM_SERVER_URL"].rstrip("/"), os.environ["VLLM_MODEL"]
    with open(args.out, "w") as fh:
        for i, r in enumerate(load(args.requests)):
            body = {"model": model, "messages": r["messages"], "temperature": 0.8, "top_p": 0.95, "max_tokens": 8192,
                    "seed": i, "reasoning_effort": r["reasoning_effort"],
                    "chat_template_kwargs": {"reasoning_effort": r["reasoning_effort"]}}
            if r["tools"]:
                body["tools"] = r["tools"]
            data = httpx.post(server + "/chat/completions", json=body, timeout=900).json()
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            fh.write(json.dumps({"id": r["id"], "content": msg.get("content") or "",
                                 "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                                 "tool_calls": msg.get("tool_calls") or [], "finish_reason": choice.get("finish_reason"),
                                 "error": data.get("error")}, ensure_ascii=False) + "\n")
            fh.flush()
    print(f"sent {i + 1} requests")


def report(args):
    sys.path.insert(0, str(HERE.parent / "data"))
    sys.path.insert(0, str(HERE.parent / "eval" / "validator"))
    from cite import citations
    from openui_validator import validate_many

    requests = {r["id"]: r for r in load(args.requests)}
    responses = load(args.responses)
    verdicts = validate_many([r["content"] for r in responses])
    items = []
    for r, v in zip(responses, verdicts):
        q = requests[r["id"]]
        items.append({"id": r["id"], "group": q["group"], "error": r.get("error"), "finish_reason": r["finish_reason"],
                      "reasoning_chars": len(r["reasoning"]), "target_reasoning_chars": q["target_reasoning_chars"],
                      "has_code": v["has_code"], "valid_ui": v["valid"], "tool_calls": len(r["tool_calls"]),
                      "content_chars": len(r["content"]), "citations": [m.group(0) for m in citations(r["reasoning"])]})
    groups = {}
    for g in PLAN:
        rows = [i for i in items if i["group"] == g]
        if rows:
            groups[g] = {"n": len(rows), "with_reasoning": sum(i["reasoning_chars"] > 0 for i in rows),
                         "reasoning_chars": [i["reasoning_chars"] for i in rows],
                         "target_reasoning_chars": [i["target_reasoning_chars"] for i in rows],
                         "with_ui_code": sum(i["has_code"] for i in rows), "valid_ui": sum(i["valid_ui"] for i in rows),
                         "tool_call": sum(i["tool_calls"] > 0 for i in rows),
                         "finish_length": sum(i["finish_reason"] == "length" for i in rows),
                         "errors": sum(bool(i["error"]) for i in rows), "citing_rules": sum(bool(i["citations"]) for i in rows)}
    out = {"requests": len(items), "groups": groups, "items": items}
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"requests": len(items), "groups": groups}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "send", "report"])
    ap.add_argument("--rows")
    ap.add_argument("--requests")
    ap.add_argument("--responses")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    {"build": build, "send": send, "report": report}[args.mode](args)


if __name__ == "__main__":
    main()
