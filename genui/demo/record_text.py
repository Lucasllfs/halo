"""Records the base model with no system prompt on the demo requests: the plain-text answer a user gets today.
Through OpenRouter (pinned provider, no fallbacks), one sample per request with the recording's sampling, so its
timings are not comparable with examples.json and are not kept. Resumable. Writes demo/text_only.json.

    OPENROUTER_API_KEY=... python genui/demo/record_text.py
"""

import json
import os
import sys
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "data")]
from sample_responses import build_messages  # noqa: E402

MODEL, PROVIDER, SEED, CAP_USD = "thinkingmachines/inkling-2-mini", "primeintellect/flex", 20261213, 0.3
OUT = HERE / "text_only.json"


def main():
    requests = [json.loads(line) for line in (HERE / "requests.jsonl").read_text().split("\n") if line.strip()]
    done = json.loads(OUT.read_text())["answers"] if OUT.exists() else {}
    meta = {"model": MODEL, "provider": PROVIDER, "system": "none", "temperature": 0.8, "top_p": 0.95,
            "max_tokens": 8192, "reasoning_effort": "low", "usd": 0.0}
    if OUT.exists():
        meta["usd"] = json.loads(OUT.read_text())["meta"]["usd"]
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    with httpx.Client(base_url="https://openrouter.ai/api/v1", headers=headers, timeout=600) as client:
        for i, item in enumerate(requests):
            if item["id"] in done or meta["usd"] >= CAP_USD:
                continue
            turn = item
            if item["demo_kind"] == "followup":
                parent = next(r for r in requests if r["id"] == item["parent_id"])
                history = build_messages(parent, "") + [{"role": "assistant", "content": done[parent["id"]]["content"]}]
                turn = {"history": history, "user_request": item["followup"]}
            body = {"model": MODEL, "messages": build_messages(turn, ""), "temperature": 0.8, "top_p": 0.95,
                    "max_tokens": 8192, "seed": SEED + i, "reasoning": {"effort": "low"}, "usage": {"include": True},
                    "provider": {"order": [PROVIDER], "allow_fallbacks": False}}
            if item.get("tools"):
                body["tools"] = item["tools"]
            data = client.post("/chat/completions", json=body).raise_for_status().json()
            if "error" in data:
                raise RuntimeError(data["error"])
            choice, usage = data["choices"][0], data["usage"]
            message = choice["message"]
            calls = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                     for c in message.get("tool_calls") or []]
            done[item["id"]] = {"content": message.get("content") or "", "reasoning": message.get("reasoning") or "",
                                "tool_calls": calls or None, "finish_reason": choice["finish_reason"],
                                "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"]}
            meta["usd"] = round(meta["usd"] + (usage.get("cost") or 0.0), 6)
            OUT.write_text(json.dumps({"meta": meta, "answers": done}, ensure_ascii=False, indent=1) + "\n")
            print(f"{i + 1}/{len(requests)} {item['id']} {choice['finish_reason']} ${meta['usd']}", flush=True)
    print(len(done), "answers, $", meta["usd"])


if __name__ == "__main__":
    main()
