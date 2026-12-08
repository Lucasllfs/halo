"""Records one served model on the demo requests (requests.jsonl): one streamed request at a time with the eval's
sampling, keeping the request, tool results, reasoning, answer, token counts, time to first token, total latency and
the OpenUI validator's verdict. Writes <out-root>/demo_<label>/records.jsonl.

    VLLM_SERVER_URL=http://localhost:8000/v1 bash genui/demo/record.sh --label ours --system trigger --out-root R
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
GENUI = HERE.parent
sys.path[:0] = [str(GENUI / "eval"), str(GENUI / "eval" / "validator"), str(GENUI / "data")]
import run_eval  # noqa: E402
from openui_validator import validate_many  # noqa: E402
from sample_responses import build_messages  # noqa: E402

SEED = 20261213
SAMPLING = {"temperature": 0.8, "top_p": 0.95, "max_tokens": 8192, "reasoning_effort": "low"}
FENCE = re.compile(r"```openui-lang\n(.*?)```", re.S)


def stream(client, body):
    """One streamed chat completion, reassembled, with the seconds to the first token and to the end."""
    out = {"reasoning": "", "content": "", "tool_calls": {}, "finish_reason": None, "ttft_s": None}
    usage = {}
    t0 = time.perf_counter()
    with client.stream("POST", "/chat/completions",
                       json={**body, "stream": True, "stream_options": {"include_usage": True}}) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                calls = delta.get("tool_calls") or []
                if out["ttft_s"] is None and (reasoning or delta.get("content") or calls):
                    out["ttft_s"] = round(time.perf_counter() - t0, 3)
                out["reasoning"] += reasoning
                out["content"] += delta.get("content") or ""
                for c in calls:
                    call = out["tool_calls"].setdefault(c.get("index", 0), {"name": "", "arguments": ""})
                    fn = c.get("function") or {}
                    call["name"] += fn.get("name") or ""
                    call["arguments"] += fn.get("arguments") or ""
                out["finish_reason"] = choice.get("finish_reason") or out["finish_reason"]
    out["latency_s"] = round(time.perf_counter() - t0, 3)
    out["tool_calls"] = [out["tool_calls"][i] for i in sorted(out["tool_calls"])] or None
    out["prompt_tokens"], out["completion_tokens"] = usage.get("prompt_tokens"), usage.get("completion_tokens")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--system", required=True, choices=["trigger", "official"])
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args()
    requests = run_eval.load_jsonl(HERE / "requests.jsonl")
    out_dir = Path(args.out_root) / f"demo_{args.label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    answers, records = {}, []
    with httpx.Client(base_url=os.environ["VLLM_SERVER_URL"].rstrip("/"), timeout=900) as client:
        model = client.get("/models").json()["data"][0]["id"]
        system = run_eval.system_text(args.system)
        # one unrecorded request, so the first recorded one does not pay the server's first-request setup
        stream(client, {"model": model, "messages": [{"role": "user", "content": "Hello"}], **SAMPLING, "max_tokens": 16})
        for i, item in enumerate(requests):
            sys_text = "" if item["demo_kind"] == "no_trigger" else system
            base_program = None
            if item["demo_kind"] == "followup":
                previous = answers[item["parent_id"]]
                history = build_messages(item, "") + [{"role": "assistant", "content": previous}]
                turn = {"history": history, "user_request": item["followup"], "tools": item.get("tools")}
                found = FENCE.search(previous)
                base_program = found.group(1) if found else None
            else:
                turn = item
            messages = build_messages(turn, sys_text)
            body = {"model": model, "messages": messages, **SAMPLING, "seed": SEED + i,
                    "chat_template_kwargs": {"reasoning_effort": SAMPLING["reasoning_effort"]}}
            if item.get("tools"):
                body["tools"] = item["tools"]
            res = stream(client, body)
            answers[item["id"]] = res["content"]
            verdict = validate_many([res["content"]], bases=[base_program])[0]
            res["validator"] = {"has_ui": bool(verdict["has_code"]), "valid": bool(verdict["valid"]) if verdict["has_code"]
                                else None, "errors": [e.get("code") for e in verdict.get("errors") or []]}
            records.append({"id": item["id"], "system": args.system if sys_text else "none",
                            "messages": [m for m in messages if m["role"] != "system"], "response": res})
            print(f"[demo {args.label}] {i + 1}/{len(requests)} {item['id']} {res['latency_s']} s", flush=True)
            (out_dir / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


if __name__ == "__main__":
    main()
