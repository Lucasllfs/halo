"""Write the real-data query specs: a realistic chat request, the tool call the assistant would make and the
search to run. Eval specs come from held-out themes; train specs rewrite existing scenarios' requests and add
new themes. An open model on Baseten writes the wording. Resumable (skips spec ids already written).

  python real_queries.py --split eval --out runs/rich_v2/queries_eval.jsonl
  python real_queries.py --split train --out runs/rich_v2/queries_train.jsonl
"""

import argparse
import asyncio
import json
import random
import re
from datetime import date
from pathlib import Path

import yaml

import real_themes as themes
from baseten import Baseten, parse_json
from clean_scenarios import RESERVED_RE
from gen_scenarios import FAMILIES, PERSONAS, STYLES, Dedup

MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
TODAY = "2026-12-06"
BATCH = 8
KIND_FAMILY = {"news": "news_feed", "web": "web_search", "shopping": "product_search", "places": "local_places",
               "hotels": "hotel_search"}
# specs per kind; training adds about 8% over its target to absorb searches that filter down to nothing
COUNTS = {"train": {"news": 390, "web": 390, "shopping": 230, "places": 190, "hotels": 190},
          "eval": {"news": 34, "web": 38, "shopping": 30, "places": 24, "hotels": 24}}
REWRITE_SHARE = 0.6
PT_SHARE = {"train": 0.15, "eval": 0.2}
ARG_HELP = {
    "news": '{"topic": str, "language": "en"|"pt", "from_date": "YYYY-MM-DD" (optional), "page_size": int 5-10}',
    "web": '{"query": str, "num_results": int 5-10 (optional), "recency_days": int (optional)}',
    "shopping": '{"query": str, "max_price": number (optional), "min_rating": number (optional), '
                '"sort": "relevance"|"price_asc"|"price_desc"|"rating" (optional), "limit": int (optional)}',
    "places": '{"query": str, "near": str (city or neighbourhood, with country), "open_now": bool (optional), "max_results": int (optional)}',
    "hotels": '{"city": str, "check_in": "YYYY-MM-DD", "check_out": "YYYY-MM-DD", "guests": int (optional), '
              '"max_price_per_night": number (optional), "amenities": [str] (optional)}. check_in and check_out are always required '
              'and after 2026-12-06: choose plausible dates when the message gives none',
}

SYSTEM = f"""You write realistic requests that people type into a chat assistant that has a web-backed search tool. Today is {TODAY}.

For every input item return one object:
{{"i": <same i>, "user_request": <the chat message the person types>, "args": <arguments of the tool call>, "search_query": <what you would type into a web search engine to serve this request>, "country": <two-letter code of the market to search, e.g. US, GB, BR, PT, DE>}}

Rules:
- Write user_request and search_query in the item's language ("pt" = Portuguese; use BR unless the seed points to Portugal). args.query/topic follow the same language.
- When the item has "seed_request", keep its intent and constraints but make it something real web results can answer: replace invented names with real-world generic ones and move past dates to the future or drop them.
- When the item has "theme", write a request about that theme.
- Follow the item's persona and writing style, but never open with "As a ...". Vary openings and length: many people type one short line.
- Ask only about public information: no private individuals, no account data, no actions such as buying or booking.
- Never ask about recipes or cooking instructions, quizzes or flashcards, package tracking, or sports results, standings or player statistics.
- search_query is concise (3 to 12 words), specific, and without quotes or operators.
Return only JSON: {{"items": [...]}}"""


PT_WORDS = set("que para com uma não como quais qual preciso quero tem mais onde por meu minha sobre das dos na no em um os as você pra tô tá oi olá".split())
EN_WORDS = set("the is are what how to for and of in any with can you need want some my on about which where me i".split())


def detect_language(text, default):
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    pt, en = sum(w in PT_WORDS for w in words), sum(w in EN_WORDS for w in words)
    return default if pt == en else "pt" if pt > en else "en"


def build_inputs(split, seed=0):
    rng = random.Random(f"{split}:{seed}")
    items = []
    scenarios = [json.loads(l) for l in Path("runs/clean/scenarios.jsonl").read_text().splitlines() if l.strip()]
    for kind, count in COUNTS[split].items():
        n_pt = round(count * PT_SHARE[split])
        languages = ["pt"] * n_pt + ["en"] * (count - n_pt)
        rng.shuffle(languages)
        if split == "train":
            pool = [s for s in scenarios if s["family"] == KIND_FAMILY[kind]
                    and not themes.EVAL_KEYS_RE.search(s["user_request"]) and not themes.BLOCKED_RE.search(s["user_request"])]
            rng.shuffle(pool)
            n_rewrite = min(len(pool), round(count * REWRITE_SHARE))
        else:
            pool, n_rewrite = [], 0
        for k in range(count):
            item = {"spec_id": f"{split}-{kind}-{k:04d}", "split": split, "kind": kind, "language": languages[k],
                    "persona": rng.choice(PERSONAS), "style": rng.choice(STYLES)}
            if k < n_rewrite:
                src = pool[k]
                item.update(language=src["language"], seed_request=src["user_request"][:700], seed_id=src["id"])
            else:
                item["theme"] = theme_for(split, kind, k - n_rewrite, item["language"], rng)
            items.append(item)
    return items


def theme_for(split, kind, k, language, rng):
    if split == "eval":
        bank = {"news": themes.EVAL_NEWS, "web": themes.EVAL_WEB, "shopping": themes.EVAL_SHOPPING,
                "places": [f"{what} in {where}" for what, where in themes.EVAL_PLACES],
                "hotels": [f"places to stay in {city}, {rng.choice(themes.TRAIN_STAYS)}" for city in themes.EVAL_HOTEL_CITIES]}[kind]
        return bank[k % len(bank)] + ("" if k < len(bank) else " (a different angle)")
    if kind == "places":
        return f"{rng.choice(themes.TRAIN_PLACES)} in {rng.choice(themes.TRAIN_CITIES)}"
    if kind == "hotels":
        return f"places to stay in {rng.choice(themes.TRAIN_CITIES)}, {rng.choice(themes.TRAIN_STAYS)}"
    bank = {"news": themes.TRAIN_NEWS, "web": themes.TRAIN_WEB, "shopping": themes.TRAIN_SHOPPING}[kind]
    return f"{bank[k % len(bank)]} (angle {k // len(bank) + 1}: pick a specific sub-question)"


def check_args(tool, args):
    params = tool["function"]["parameters"]
    if not isinstance(args, dict):
        return None
    args = {k: v for k, v in args.items() if k in params["properties"] and v not in (None, "", [])}
    for name, spec in params["properties"].items():
        if name in args and "enum" in spec and args[name] not in spec["enum"]:
            del args[name]
    return args if all(r in args for r in params.get("required", [])) else None


def shift_past_stay(args, request):
    """A rewritten request may keep a stay that is already past: move it one year ahead, in the call and the text."""
    try:
        start, end = date.fromisoformat(args["check_in"]), date.fromisoformat(args["check_out"])
        if start > date.fromisoformat(TODAY):
            return args, request
        shifted = {**args, "check_in": start.replace(year=start.year + 1).isoformat(),
                   "check_out": end.replace(year=end.year + 1).isoformat()}
    except (KeyError, ValueError, TypeError):
        return args, request
    return shifted, request.replace(str(start.year), str(start.year + 1))


def valid_dates(args):
    try:
        return date.fromisoformat(TODAY) < date.fromisoformat(args["check_in"]) < date.fromisoformat(args["check_out"])
    except (KeyError, ValueError, TypeError):
        return False


async def write_batch(api, kind, batch, tool, out, dedup, stats):
    payload = [{k: v for k, v in it.items() if k not in ("spec_id", "split", "kind", "seed_id")} | {"i": i}
               for i, it in enumerate(batch)]
    user = f"Tool arguments schema: {ARG_HELP[kind]}\nItems:\n{json.dumps(payload, ensure_ascii=False)}"
    message, _ = await api.chat(MODEL, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                tag=f"queries:{kind}", temperature=0.9, max_tokens=4000, reasoning_effort="none",
                                response_format={"type": "json_object"})
    try:
        replies = parse_json(message["content"])["items"]
    except (ValueError, KeyError, TypeError):
        stats["bad_json"] += 1
        return
    for r in replies:
        if not isinstance(r, dict) or not isinstance(r.get("i"), int) or not 0 <= r["i"] < len(batch):
            continue
        item = batch[r["i"]]
        request, query = str(r.get("user_request", "")).strip(), str(r.get("search_query", "")).strip()
        args = check_args(tool, r.get("args"))
        if kind == "hotels" and args:
            args, request = shift_past_stay(args, request)
        if not request or not query or args is None or (kind == "hotels" and not valid_dates(args)):
            stats["bad_item"] += 1
            continue
        text = f"{request} {query}"
        if RESERVED_RE.search(request) or themes.BLOCKED_RE.search(text):
            stats["reserved"] += 1
            continue
        if item["split"] == "train" and themes.EVAL_KEYS_RE.search(text):
            stats["eval_theme"] += 1
            continue
        if not dedup.add(kind, request):
            stats["duplicate"] += 1
            continue
        spec = {"spec_id": item["spec_id"], "split": item["split"], "kind": kind, "family": KIND_FAMILY[kind],
                "language": detect_language(request, item["language"]), "persona": item["persona"], "style": item["style"],
                "subtopic": item.get("theme") or "rewrite", "seed_id": item.get("seed_id"), "user_request": request,
                "tool_name": tool["function"]["name"], "tool_args": args, "search_query": query[:200],
                "country": str(r.get("country") or ("BR" if item["language"] == "pt" else "US"))[:2].upper()}
        out.write(json.dumps(spec, ensure_ascii=False) + "\n")
        out.flush()
        stats["written"] += 1


async def main_async(args):
    families = {f["id"]: f for f in yaml.safe_load(Path(FAMILIES).read_text())["families"]}
    items = build_inputs(args.split)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dedup, done = Dedup(), set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            spec = json.loads(line)
            done.add(spec["spec_id"])
            dedup.add(spec["kind"], spec["user_request"])
    todo = [it for it in items if it["spec_id"] not in done]
    if args.limit:
        todo = todo[:: max(1, len(todo) // args.limit)][: args.limit]
    stats = dict.fromkeys(("written", "bad_json", "bad_item", "reserved", "eval_theme", "duplicate"), 0)
    async with Baseten("queries", args.cap_usd, concurrency=8) as api:
        with open(out_path, "a") as out:
            jobs = []
            for kind in COUNTS[args.split]:
                group = [it for it in todo if it["kind"] == kind]
                tool = families[KIND_FAMILY[kind]]["tools"][0]
                jobs += [write_batch(api, kind, group[i:i + BATCH], tool, out, dedup, stats) for i in range(0, len(group), BATCH)]
            await asyncio.gather(*jobs)
        print(json.dumps({"todo": len(todo), **stats, "usd_queries_total": round(api.spent, 4)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "eval"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cap-usd", type=float, default=2.0)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
