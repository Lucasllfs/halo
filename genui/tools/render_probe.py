"""What the vLLM server renders for a request: the prompt token ids of a few synthetic conversations, sent as
run_eval.py and sample_responses.py send them, plus the lines of the vLLM package that read reasoning_effort.
check_render.py renders the same conversations with the release's chat template and compares the ids.

    python render_probe.py --server http://localhost:8000/v1 --model inkling-2-mini --out render_probe.json
"""

import argparse
import json
import re
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompt"
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}}]
CALL = {"id": "call_1", "type": "function",
        "function": {"name": "get_weather", "arguments": json.dumps({"days": 2, "city": "São Paulo"}, ensure_ascii=False)}}
RESULT = {"role": "tool", "tool_call_id": "call_1",
          "content": json.dumps({"city": "São Paulo", "temp_c": [24.5, 22.0], "sky": "clear"}, ensure_ascii=False)}


def cases():
    trigger = {"role": "system", "content": (PROMPT_DIR / "trigger.txt").read_text().strip()}
    user = {"role": "user", "content": "Weather in São Paulo for the next two days?"}
    call = {"role": "assistant", "content": "", "tool_calls": [CALL]}
    answer = {"role": "assistant", "content": "It stays clear, 24.5 °C then 22 °C."}
    again = {"role": "user", "content": "And which day is warmer?"}
    return {
        "ui_after_tool_low": ([trigger, user, call, RESULT], TOOLS, "low"),
        "no_tool_low": ([trigger, user], None, "low"),
        "toolcall_low": ([trigger, user], TOOLS, "low"),
        "followup_low": ([trigger, user, call, RESULT, answer, again], TOOLS, "low"),
        "followup_with_history_reasoning_low": ([trigger, user, {**answer, "reasoning_content": "Check the data."}, again], None, "low"),
        "replay_high": ([user], None, "high"),
        "replay_toolcall_high": ([user], TOOLS, "high"),
        "replay_system_high": ([{"role": "system", "content": "Answer briefly."}, user], None, "high"),
        "no_effort": ([user], None, None),
    }


def source_lines():
    import vllm

    root, out = Path(vllm.__file__).parent, {}
    for path in root.rglob("*.py"):
        text = path.read_text(errors="ignore")
        if "Thinking effort" in text or ("reasoning_effort" in text and re.search(r"inkling|renderer|chat_utils|protocol", str(path))):
            out[str(path.relative_to(root))] = [f"{i}: {line.strip()[:200]}" for i, line in enumerate(text.splitlines(), 1)
                                                if "reasoning_effort" in line or "Thinking effort" in line][:40]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import httpx

    report = {"cases": {}, "vllm_source": source_lines()}
    for name, (messages, tools, effort) in cases().items():
        body = {"model": args.model, "messages": messages, "max_tokens": 1, "temperature": 0.0, "return_token_ids": True}
        if tools:
            body["tools"] = tools
        if effort:
            body.update(reasoning_effort=effort, chat_template_kwargs={"reasoning_effort": effort})
        data = httpx.post(args.server.rstrip("/") + "/chat/completions", json=body, timeout=900).json()
        report["cases"][name] = {"prompt_token_ids": data.get("prompt_token_ids"), "error": data.get("error")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print({k: len(v["prompt_token_ids"] or []) for k, v in report["cases"].items()})


if __name__ == "__main__":
    main()
