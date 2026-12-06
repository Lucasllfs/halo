"""Make existing synthetic tool results look like real API output: more records and fields, API noise and,
for part of them, image URLs. Only additions: a rewrite that drops or changes any original value is rejected.
Tool calls are untouched. Each output keeps base_id (split train/validation by it) and gets a new id.

  python enrich_scenarios.py --limit 50 --out runs/rich_v2/enriched_pilot.jsonl --cap-usd 1
  python enrich_scenarios.py --out runs/rich_v2/enriched.jsonl --cap-usd 14
"""

import argparse
import asyncio
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from baseten import Baseten, CapReached, parse_json
from build_real import verified_facts
from clean_scenarios import RESERVED_RE
from images import image_urls

MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
MAX_CHARS = 14000
IMAGE_SHARE = 0.65
PICSUM = re.compile(r"^https://picsum\.photos/seed/[A-Za-z0-9_-]{1,60}/\d{2,4}/\d{2,4}$")
IMAGE_FIELDS = {
    "weather_forecast": "a photo_url for the location (and for each location when several are compared)",
    "stock_market": "a related_news list of 2-4 items, each with headline, outlet and image_url",
    "flight_search": "a destination object with a name and image_url, and an image_url for the destination of each option when destinations differ",
    "calendar_agenda": "a cover_image_url on events that have a place or are social, and avatar_url for attendees",
    "expense_tracker": "a merchant_image_url or receipt_image_url on transactions",
    "database_query": "an image_url column when the rows are products or items, or avatar_url when rows are people or accounts",
    "fitness_health": "a photo_url on workouts or activities (add a short activities list if there is none)",
    "currency_crypto": "a related_news list of 2-4 items, each with headline, outlet and image_url",
    "project_tasks": "an assignee_avatar_url on each issue",
    "inbox_messages": "a sender_avatar_url on each message and a thumbnail_url on image attachments",
}

SYSTEM = """You make mock tool responses look like the output of real production APIs. You get the user's request, the tool calls and what each returned.

Return JSON: {"tool_results": [{"tool_call_id": ..., "content": ...}, ...], "required_facts": [...]}

Rules:
1. Keep every existing key and value exactly as it is, in place. You may only ADD.
2. Add what a real API includes: more fields on records (ids, codes, timestamps, links), a nested object or two, a few null or empty fields, pagination or meta information, and one to three fields that are irrelevant to the request.
3. Where a list of records can grow without contradicting a total, average, count, ranking or "best/cheapest" already given, add 2 to 5 records of the same shape that respect the call's filters. If a total or count is stated, do not add to the list it covers.
4. {image_rule}
5. Added text uses the same language and units as the existing data. Invented people and companies are fictitious (never real people); invented email addresses and web links use a .example domain.
6. required_facts: the original facts, edited only if your additions changed their truth.
Return only JSON, compact."""
WITH_IMAGES = ("Add image URLs where this API would have them: {fields}. Every image URL has exactly the form "
               "https://picsum.photos/seed/<short-unique-slug>/400/300 .")
NO_IMAGES = "Do not add any image URL."


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []


def as_json(content):
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def preserves(old, new):
    """True when new holds everything old holds: dict keys keep their values, list items keep their order."""
    if isinstance(old, dict):
        return isinstance(new, dict) and all(k in new and preserves(v, new[k]) for k, v in old.items())
    if isinstance(old, list):
        if not isinstance(new, list):
            return False
        remaining = iter(new)
        return all(any(preserves(item, candidate) for candidate in remaining) for item in old)
    return type(old) is type(new) and old == new or (
        isinstance(old, float | int) and isinstance(new, float | int) and not isinstance(old, bool) and old == new)


def check(sc, reply):
    """(enriched tool_results, facts) or (None, reason)."""
    results = reply.get("tool_results")
    by_id = {}
    for r in results if isinstance(results, list) else []:
        if isinstance(r, dict):
            by_id.setdefault(r.get("tool_call_id"), r)  # extra entries the model appends are ignored
    if any(r["tool_call_id"] not in by_id for r in sc["tool_results"]):
        return None, "missing result"
    out, old_images, new_images = [], [], []
    for old in sc["tool_results"]:
        before, after = as_json(old["content"]), as_json(by_id[old["tool_call_id"]].get("content"))
        if after is None or not preserves(before, after):
            return None, "changed original data"
        old_images += image_urls(before)
        new_images += image_urls(after)
        out.append({**old, "content": after})
    added = [u for u in new_images if u not in old_images]
    if any(not PICSUM.match(u) for u in added):
        return None, "image url form"
    text = json.dumps(out, ensure_ascii=False)
    if len(text) > MAX_CHARS:
        return None, "too long"
    if RESERVED_RE.search(text) and not RESERVED_RE.search(json.dumps(sc["tool_results"], ensure_ascii=False)):
        return None, "reserved topic"
    if len(text) < 1.1 * len(json.dumps(sc["tool_results"], ensure_ascii=False)):
        return None, "nothing added"
    facts = [str(f) for f in reply.get("required_facts") or []]
    payload = [r["content"] for r in out]
    kept = [f for f in sc["required_facts"] if str(f) in facts]  # original wording stays as it was
    edited = verified_facts([f for f in facts if f not in kept], payload)
    return out, (kept + edited)[:6] or sc["required_facts"]


async def one(api, sc, out, stats):
    digest = int(hashlib.sha1(sc["id"].encode()).hexdigest(), 16)
    wants_images = digest % 100 < IMAGE_SHARE * 100
    rule = WITH_IMAGES.format(fields=IMAGE_FIELDS[sc["family"]]) if wants_images else NO_IMAGES
    user = json.dumps({"request": sc["user_request"], "tool_calls": [c["function"] for c in sc["tool_calls"]],
                       "tool_results": [{"tool_call_id": r["tool_call_id"], "content": as_json(r["content"])}
                                        for r in sc["tool_results"]], "required_facts": sc["required_facts"]},
                      ensure_ascii=False)
    for temperature in (0.6, 0.3):
        try:
            message, _ = await api.chat(MODEL, [{"role": "system", "content": SYSTEM.replace("{image_rule}", rule)},
                                                {"role": "user", "content": user}], tag="enrich", temperature=temperature,
                                        max_tokens=9000, reasoning_effort="none", response_format={"type": "json_object"})
            results, facts = check(sc, parse_json(message["content"]))
        except CapReached:
            stats["cap reached"] += 1
            return
        except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
            results, facts = None, f"bad reply ({type(exc).__name__})"
        if results is not None:
            break
        stats[f"retry: {facts}"] += 1
    if results is None:
        stats[f"rejected: {facts}"] += 1
        return
    rec = {**sc, "id": f"{sc['id']}-rich", "base_id": sc["id"], "tool_results": results, "required_facts": facts,
           "generator": f"{sc['generator']} + baseten:{MODEL}"}
    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out.flush()
    stats["written"] += 1
    stats["written with new images"] += any(image_urls(r["content"]) for r in results)


async def main_async(args):
    scenarios = [s for s in load_jsonl(args.scenarios)
                 if s["group"] == "tool" and s["family"] in IMAGE_FIELDS and s.get("edge_case") not in ("empty", "error")]
    random.Random(args.seed).shuffle(scenarios)
    done = {r["base_id"] for r in load_jsonl(args.out)}
    todo = [s for s in scenarios if s["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    print(f"eligible={len(scenarios)} todo={len(todo)}", flush=True)
    async with Baseten("enrich", args.cap_usd, concurrency=args.concurrency, rpm=110) as api:
        with open(args.out, "a") as out:
            await asyncio.gather(*(one(api, s, out, stats) for s in todo))
        print(json.dumps({**dict(sorted(stats.items())), "usd_enrich_total": round(api.spent, 4)}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="runs/clean/scenarios.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--cap-usd", type=float, required=True)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
