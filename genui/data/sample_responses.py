"""Sample assistant turns for scenarios from an OpenAI-compatible endpoint: OpenRouter with a pinned
provider and no fallbacks (default), or a vLLM server (--base-url http://host:8000/v1).

Builds the chat for each scenario (system prompt, user request, and the tool call + results when the
scenario has them), asks for N samples, and appends every sample with usage and cost to a JSONL.
Resumable (skips (scenario, sample_idx) already written) and stops at a USD cap.

  python sample_responses.py --scenarios s.jsonl --system ../prompt/openui_system_prompt.txt \
      --out runs/sample_pilot/none.jsonl --n-samples 4 --reasoning-effort none --cap-usd 1
"""

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path

import httpx

OPENROUTER = "https://openrouter.ai/api/v1"


def build_messages(sc, system_text):
    """Chat up to the turn the model must write: the final UI/text answer (or the tool call when the
    scenario is cut before its tool results with stop_before_tools)."""
    msgs = []
    system_text = system_text or sc.get("system", "")
    if system_text:
        msgs.append({"role": "system", "content": system_text})
    msgs.extend(sc.get("history") or [])
    msgs.append({"role": "user", "content": sc["user_request"]})
    if sc.get("tool_calls") and not sc.get("stop_before_tools"):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": c["id"], "type": "function",
             "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)}}
            for c in sc["tool_calls"]]})
        for r in sc["tool_results"]:
            content = r["content"] if isinstance(r["content"], str) else json.dumps(r["content"], ensure_ascii=False)
            msgs.append({"role": "tool", "tool_call_id": r["tool_call_id"], "content": content})
    return msgs


async def one(client, args, sc, idx, system_text, sem, state):
    async with sem:
        if state["stop"]:
            return None
        body = {
            "model": args.model, "messages": build_messages(sc, system_text),
            "temperature": args.temperature, "top_p": args.top_p, "max_tokens": args.max_tokens,
            "seed": args.seed * 1000 + idx,
        }
        if args.base_url == OPENROUTER:
            body.update({"reasoning": {"effort": args.reasoning_effort}, "usage": {"include": True},
                         "provider": {"order": [args.provider], "allow_fallbacks": False}})
        else:
            body.update({"reasoning_effort": args.reasoning_effort,
                         "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort}})
        # the chat template writes tools before the system prompt, so per-scenario tools defeat prefix caching
        if sc.get("tools") and not args.no_tool_declarations:
            body["tools"] = sc["tools"]
        delay, t0 = 2.0, time.time()
        for attempt in range(6):
            try:
                resp = await client.post(args.base_url + "/chat/completions", json=body)
                if resp.status_code in (408, 429, 500, 502, 503, 504, 529):
                    raise httpx.HTTPStatusError(f"retryable {resp.status_code}", request=resp.request, response=resp)
                data = resp.json()
                break
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                if attempt == 5:
                    data = {"error": {"message": f"{type(exc).__name__}: {str(exc)[:200]}"}}
                    break
                await asyncio.sleep(delay + random.random() * delay)
                delay = min(delay * 2, 60)
        rec = {"scenario_id": sc["id"], "family": sc["family"], "sample_idx": idx, "model": args.model,
               "provider_requested": args.provider, "reasoning_effort": args.reasoning_effort,
               "system": args.system_label, "tools_declared": "tools" in body, "seconds": round(time.time() - t0, 1)}
        if "error" in data or not data.get("choices"):
            rec["error"] = data.get("error", data)
        else:
            msg = data["choices"][0]["message"]
            usage = data.get("usage") or {}
            rec.update({
                "provider": data.get("provider"), "finish_reason": data["choices"][0].get("finish_reason"),
                "content": msg.get("content") or "", "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
                "tool_calls": msg.get("tool_calls"),
                "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0),
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                "usd": usage.get("cost", 0.0) or 0.0,
            })
            state["usd"] += rec["usd"]
        line = json.dumps(rec, ensure_ascii=False)
        for sep in ("\u2028", "\u2029", "\x85"):  # legal inside a JSON string, but they split lines for readers
            line = line.replace(sep, f"\\u{ord(sep):04x}")
        with open(args.out, "a") as fh:
            fh.write(line + "\n")
        if state["usd"] >= args.cap_usd:
            state["stop"] = True
        return rec


async def main_async(args):
    scenarios = [json.loads(l) for l in Path(args.scenarios).read_text().splitlines() if l.strip()]
    if args.limit:
        scenarios = scenarios[:args.limit]
    system_text = Path(args.system).read_text().strip() if args.system else ""
    done, state = set(), {"usd": 0.0, "stop": False}
    if Path(args.out).exists():
        for line in filter(str.strip, Path(args.out).read_text().split("\n")):
            r = json.loads(line)
            state["usd"] += r.get("usd", 0.0) or 0.0
            if "error" not in r:
                done.add((r["scenario_id"], r["sample_idx"]))
    todo = [(sc, i) for sc in scenarios for i in range(args.n_samples) if (sc["id"], i) not in done]
    print(f"todo={len(todo)} spent=${state['usd']:.4f}", flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    headers = {"Authorization": f"Bearer {os.environ.get(args.api_key_env, 'EMPTY')}", "X-Title": "genui-data"}
    async with httpx.AsyncClient(headers=headers, timeout=args.timeout) as client:
        await asyncio.gather(*(one(client, args, sc, i, system_text, sem, state) for sc, i in todo))
    print(json.dumps({"usd": round(state["usd"], 5), "capped": state["stop"]}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--system", default="", help="system prompt file (empty = no system message)")
    ap.add_argument("--system-label", default="full_prompt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default=OPENROUTER)
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--model", default="thinkingmachines/inkling-2-mini")
    ap.add_argument("--provider", default="primeintellect/fp4")
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-tool-declarations", action="store_true",
                    help="keep the tool call and results in the history but do not send the tools field")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--cap-usd", type=float, required=True)
    args = ap.parse_args()
    if args.base_url == OPENROUTER and args.api_key_env not in os.environ:
        sys.exit(f"{args.api_key_env} is not set (source the repo .env)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
