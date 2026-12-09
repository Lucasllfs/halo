"""Builds the demo's examples (demo/showcase.json): a hand-picked set of recorded answers of the fine-tune, one per kind
of interface, next to the base model's answer with no system prompt. Answers come from the demo recording (examples.json,
text_only.json) and from the final eval (eval/results/final/); the latter get their text answer through OpenRouter, with
record_text.py's model, provider and sampling.

    OPENROUTER_API_KEY=... python genui/demo/build_showcase.py
"""

import json
import os
import sys
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "data"), str(HERE)]
from record_text import MODEL, PROVIDER, SEED  # noqa: E402
from sample_responses import build_messages  # noqa: E402

OUT = HERE / "showcase.json"
FINAL = HERE.parent / "eval" / "results" / "final"
# (tab name, run under FINAL or None for the demo recording, item id)
PICKS = [
    ("Weather", None, "eval-s20261213-weather_forecast-004"),
    ("Makerspaces", "ours_real/seed1", "eval-real-local_places-020"),
    ("Quiz", "ours_new/seed20261213", "eval-s20261213-quiz_flashcards-016"),
    ("Itinerary", "ours/seed1", "eval-s1-travel_itinerary-006"),
    ("How-to", "ours_new/seed20261213", "eval-s20261213-how_to_guide-001"),
    ("Places to stay", "ours_real/seed0", "eval-real-hotel_search-003"),
    ("Exchange rate", "ours/seed2", "eval-s2-currency_crypto-008"),
    ("Recipe", "ours/seed2", "eval-s2-recipe-021"),
    ("Despesas (PT)", None, "eval-s20261213-expense_tracker-000"),
    ("Quadro (PT)", "ours/seed2", "eval-s2-project_tasks-000"),
]
KEEP = ("content", "reasoning", "tool_calls", "prompt_tokens", "completion_tokens")


def rows(path):
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


def text_answer(client, item, index):
    body = {"model": MODEL, "messages": build_messages(item, ""), "temperature": 0.8, "top_p": 0.95,
            "max_tokens": 8192, "seed": SEED + index, "reasoning": {"effort": "low"}, "usage": {"include": True},
            "provider": {"order": [PROVIDER], "allow_fallbacks": False}}
    if item.get("tools"):
        body["tools"] = item["tools"]
    data = client.post("/chat/completions", json=body).raise_for_status().json()
    if "error" in data:
        raise RuntimeError(data["error"])
    message, usage = data["choices"][0]["message"], data["usage"]
    if message.get("tool_calls"):
        raise RuntimeError(f"{item['id']}: the text side called a tool, pick another item")
    return {"content": message["content"], "reasoning": message.get("reasoning") or "", "tool_calls": None,
            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"]}, usage["cost"]


def main():
    recorded = {e["id"]: e for e in json.loads((HERE / "examples.json").read_text())["examples"]}
    recorded_text = json.loads((HERE / "text_only.json").read_text())["answers"]
    old = json.loads(OUT.read_text()) if OUT.exists() else {"usd": 0.0, "examples": []}
    kept = {e["id"]: e["text"] for e in old["examples"]}
    usd, examples = old["usd"], []
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    with httpx.Client(base_url="https://openrouter.ai/api/v1", headers=headers, timeout=600) as client:
        for index, (tab, run, key) in enumerate(PICKS):
            if run is None:
                item = recorded[key]
                ours, text, results = item["ours"], recorded_text[key], item["tool_results"]
                request = item["request"]
            else:
                item = next(r for r in rows(FINAL / run / "items.jsonl") if r["id"] == key)
                ours = next(r for r in rows(FINAL / run / "responses_trigger.jsonl") if r["item_id"] == key)
                results, request = [r["content"] for r in item.get("tool_results") or []], item["user_request"]
                text = kept.get(key)
                if text is None:
                    text, cost = text_answer(client, item, index)
                    usd = round(usd + cost, 6)
            examples.append({
                "id": key, "tab": tab, "source": "demo recording" if run is None else f"final eval, {run}",
                "real_data": bool(run and run.startswith("ours_real")), "family": item["family"],
                "language": item["language"], "request": request, "tool_results": results,
                "ours": {k: ours.get(k) for k in KEEP}, "text": {k: text.get(k) for k in KEEP},
            })
            # Saved as it goes, so a rerun after a failed call keeps the answers already paid for.
            done = {e["id"] for e in examples}
            rest = [e for e in old["examples"] if e["id"] not in done]
            OUT.write_text(json.dumps({"usd": usd, "examples": examples + rest}, ensure_ascii=False, indent=1) + "\n")
    OUT.write_text(json.dumps({"usd": usd, "examples": examples}, ensure_ascii=False, indent=1) + "\n")
    print(len(examples), "examples, text answers cost US$", usd)


if __name__ == "__main__":
    main()
