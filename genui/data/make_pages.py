"""Write the open_page specs: pick result pages from the collected searches and have an open model write the
chat message of someone who pastes the link and asks about it. The pages are then scraped by
firecrawl_collect.py and built by build_real.py.

  python make_pages.py --split eval --searches runs/rich_v2/queries_eval.jsonl --raw runs/rich_v2/raw_eval.jsonl \
      --n 40 --out runs/rich_v2/pages_eval.jsonl
"""

import argparse
import asyncio
import json
import random
from collections import Counter
from pathlib import Path

import real_themes as themes
from baseten import Baseten, parse_json
from build_real import excluded_urls, keep_results, load_jsonl
from clean_scenarios import RESERVED_RE
from gen_scenarios import PERSONAS, STYLES
from real_queries import detect_language
from web_filters import domain

MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
BATCH = 8
ASKS = ["summarize it", "pull out the key points", "extract the figures and dates", "say whether it answers a specific doubt",
        "list the steps or requirements it describes", "give the pros and cons it mentions", "explain it in simple terms"]
SYSTEM = """A person pastes a web link into a chat assistant that can open pages, and asks something about it.
For every input item return {"i": <same i>, "user_request": <the chat message>}.
- Write in the item's language ("pt" = Portuguese).
- The message contains the item's url exactly once, copied character by character.
- The person has only seen the title or heard of the page: do not quote the snippet or state facts from it.
- Follow the item's ask, persona and writing style, but never open with "As a ...". Vary openings and length.
Return only JSON: {"items": [...]}"""


def candidates(args):
    specs = {s["spec_id"]: s for s in load_jsonl(args.searches)}
    exclude, dropped = excluded_urls(args.exclude), Counter()
    found, domains = [], Counter()
    raw = [r for r in load_jsonl(args.raw) if r["success"] and r["spec_id"] in specs and r.get("data")]
    rng = random.Random(f"pages:{args.split}")
    rng.shuffle(raw)
    seen = set()
    for r in raw:
        spec = specs[r["spec_id"]]
        if spec["kind"] not in ("web", "news"):
            continue
        key = "news" if spec["kind"] == "news" else "web"
        results = keep_results(r["data"].get(key), "snippet" if key == "news" else "description", exclude, dropped)
        results = [x for x in results if x["url"] not in seen and domains[domain(x["url"])] < 3 and len(x["url"]) < 160]
        if not results:
            continue
        pick = rng.choice(results[:5])
        seen.add(pick["url"])
        domains[domain(pick["url"])] += 1
        found.append({"url": pick["url"], "title": pick.get("title", ""), "language": spec["language"],
                      "snippet": (pick.get("snippet") or pick.get("description") or "")[:200], "from": spec["spec_id"]})
    return found[: args.n]


async def write_batch(api, batch, out, stats):
    payload = [{"i": i, "url": x["url"], "title": x["title"], "snippet": x["snippet"], "language": x["language"],
                "ask": x["ask"], "persona": x["persona"], "style": x["style"]} for i, x in enumerate(batch)]
    message, _ = await api.chat(MODEL, [{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                                tag="pages", temperature=0.9, max_tokens=3000, reasoning_effort="none",
                                response_format={"type": "json_object"})
    try:
        replies = parse_json(message["content"])["items"]
    except (ValueError, KeyError, TypeError):
        stats["bad_json"] += 1
        return
    for r in replies:
        if not isinstance(r, dict) or not isinstance(r.get("i"), int) or not 0 <= r["i"] < len(batch):
            continue
        item, request = batch[r["i"]], str(r.get("user_request", "")).strip()
        if request and item["url"] not in request:
            request = f"{request}\n{item['url']}"  # a pasted link often sits on its own line
            stats["url appended"] += 1
        if not request or request.count(item["url"]) != 1 or request.count("http") != 1:
            stats["bad url"] += 1
            continue
        if RESERVED_RE.search(request) or themes.BLOCKED_RE.search(request):
            stats["reserved"] += 1
            continue
        out.write(json.dumps({"spec_id": item["spec_id"], "split": item["split"], "kind": "page", "family": "web_search",
                              "language": detect_language(request.replace(item["url"], ""), item["language"]),
                              "persona": item["persona"], "style": item["style"], "subtopic": item["ask"],
                              "url": item["url"], "user_request": request, "from": item["from"]}, ensure_ascii=False) + "\n")
        out.flush()
        stats["written"] += 1


async def main_async(args):
    rng = random.Random(f"asks:{args.split}")
    done = load_jsonl(args.out)
    taken = {s["url"] for s in done}
    items = [x for x in candidates(args) if x["url"] not in taken][: max(0, args.n - len(done))]
    # rejected items leave gaps, so the next number follows the highest one written, not the count
    first = max((int(s["spec_id"].rsplit("-", 1)[1]) for s in done), default=-1) + 1
    for k, item in enumerate(items, start=first):
        item.update(spec_id=f"{args.split}-page-{k:04d}", split=args.split, ask=rng.choice(ASKS),
                    persona=rng.choice(PERSONAS), style=rng.choice(STYLES))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    async with Baseten("queries", args.cap_usd) as api:
        with open(args.out, "a") as out:
            await asyncio.gather(*(write_batch(api, items[i:i + BATCH], out, stats) for i in range(0, len(items), BATCH)))
    print(json.dumps({"candidates": len(items), **stats}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "eval"])
    ap.add_argument("--searches", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap-usd", type=float, default=2.0)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
