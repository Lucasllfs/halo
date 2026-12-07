"""Turn raw Firecrawl replies into tool-result scenarios shaped like a real tool's output: filtered results,
short snippets, image URLs that answer a HEAD with image/*, and required facts checked against the results.

  python build_real.py search --specs runs/rich_v2/queries_eval.jsonl --raw runs/rich_v2/raw_eval.jsonl \
      --out runs/rich_v2/real_eval_search.jsonl
  python build_real.py pages --specs runs/rich_v2/pages_eval.jsonl --raw runs/rich_v2/raw_pages_eval.jsonl \
      --out runs/rich_v2/real_eval_pages.jsonl

--exclude names JSONL files of built eval scenarios and raw eval replies: none of their URLs may appear in
the output (training only).
"""

import argparse
import asyncio
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import httpx
import yaml

import real_themes as themes
from baseten import Baseten, CapReached, parse_json
from gen_scenarios import FAMILIES
from web_filters import PAYWALL_TEXT, URL_IN_TEXT, blocked_url, clean_text, domain, has_personal_data, one_line, page_excerpt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
from metrics import _fact_atoms, _numbers_in  # noqa: E402

FACT_MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
TODAY = "2026-12-06"
GENERATOR = f"firecrawl + baseten:{FACT_MODEL}"
MAX_RESULTS, MAX_IMAGES, MIN_RESULTS = 8, 6, 3
HEAD_CACHE = Path(__file__).resolve().parent / "runs" / "rich_v2" / "head_cache.json"
OPEN_PAGE_TOOL = {"type": "function", "function": {
    "name": "open_page", "description": "Open a web page and return its title, metadata and content as markdown (truncated).",
    "parameters": {"type": "object", "properties": {"url": {"type": "string", "description": "Page URL"}}, "required": ["url"]}}}
FACT_SYSTEM = """You get a person's chat request and what a search tool returned. List the facts a good answer must show.
Return {"facts": [...]} with 3 to 5 facts. Each fact is 2 to 7 words COPIED from the results: a product, place, hotel, organisation or subject name, or a figure with its unit.
Take facts from the results that actually answer the request. Never write anything that is not in the results. Return only JSON."""


def load_jsonl(path):
    # split on "\n" only: scraped text may carry U+2028, which str.splitlines() treats as a line break
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()] if Path(path).exists() else []


def excluded_urls(paths):
    """Every URL that appears anywhere in the given files."""
    urls = set()
    for path in paths or []:
        for line in Path(path).read_text().splitlines():
            urls |= {u.rstrip("\\.,;)") for u in URL_IN_TEXT.findall(line)}
    return urls


# ------------------------------------------------------------------------------------------------ filtering

def keep_results(items, snippet_key, exclude, dropped):
    out, seen = [], set()
    for item in items or []:
        url, title = item.get("url") or "", item.get("title") or ""
        snippet = item.get(snippet_key) or ""
        reason = blocked_url(url)
        if not reason and (url in exclude or url in seen):
            reason = "duplicate or eval url"
        if not reason and themes.BLOCKED_RE.search(f"{title} {snippet[:300]}"):
            reason = "reserved topic"
        if not reason and has_personal_data(f"{title} {snippet}"):
            reason = "personal data"
        if reason:
            dropped[reason] += 1
            continue
        seen.add(url)
        out.append(item)
    return out[:MAX_RESULTS]


def keep_images(items, exclude, dropped):
    out, seen = [], set()
    for item in items or []:
        src, page, title = item.get("imageUrl") or "", item.get("url") or "", item.get("title") or ""
        if (blocked_url(page) or blocked_url(src) or src in exclude or page in exclude or src in seen or len(src) > 400
                or themes.BLOCKED_RE.search(title) or has_personal_data(title)):
            dropped["image filtered"] += 1
            continue
        seen.add(src)
        out.append(item)
    return out[:MAX_IMAGES]


async def head_images(urls):
    """{url: answers a HEAD with image/*}, cached on disk."""
    cache = json.loads(HEAD_CACHE.read_text()) if HEAD_CACHE.exists() else {}
    todo = sorted({u for u in urls if u and u not in cache})
    sem = asyncio.Semaphore(24)

    async def one(client, url):
        async with sem:
            try:
                resp = await client.head(url)
                cache[url] = resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/")
            except (httpx.HTTPError, httpx.InvalidURL, ValueError):
                cache[url] = False

    async with httpx.AsyncClient(timeout=10, follow_redirects=True, headers={"User-Agent": "link-preview-check"}) as client:
        await asyncio.gather(*(one(client, u) for u in todo))
    HEAD_CACHE.parent.mkdir(parents=True, exist_ok=True)
    HEAD_CACHE.write_text(json.dumps(cache))
    return cache


# ------------------------------------------------------------------------------------------------ tool results

def image_block(images, ok):
    return [{"title": clean_text(x.get("title"), 100), "image_url": x["imageUrl"], "source_url": x.get("url"),
             "width": x.get("imageWidth"), "height": x.get("imageHeight")} for x in images if ok.get(x["imageUrl"])]


def search_payload(spec, results, images, ok):
    kind, args = spec["kind"], spec["tool_args"]
    if kind == "news":
        return {"status": "ok", "totalResults": len(results), "articles": [
            {"source": domain(r["url"]), "title": clean_text(r.get("title"), 160), "url": r["url"],
             "publishedAt": r.get("date"), "description": clean_text(r.get("snippet"), 280),
             "urlToImage": r["imageUrl"] if ok.get(r.get("imageUrl")) else None} for r in results]}
    rows = [{"position": r.get("position"), "title": clean_text(r.get("title"), 140), "url": r["url"],
             "source": domain(r["url"]), "snippet": clean_text(r.get("description"), 300)} for r in results]
    head = {"web": {"query": args.get("query")}, "shopping": {"query": args.get("query")},
            "places": {"query": args.get("query"), "near": args.get("near")},
            "hotels": {"search": args, "live_availability": False}}[kind]
    payload = {**head, "results": rows}
    if images is not None:
        payload["images"] = image_block(images, ok)
    return payload


def page_payload(spec, data, ok):
    """The open_page reply, or (None, reason) for a page that stays out."""
    meta, markdown = data.get("metadata") or {}, data.get("markdown") or ""
    if (meta.get("statusCode") or 200) >= 400:
        return None, "http error"
    tier = str(meta.get("article:content_tier") or meta.get("contentTier") or "free").lower()
    if tier in ("locked", "metered") or PAYWALL_TEXT.search(markdown[:3000]):
        return None, "paywall or bot wall"
    excerpt = page_excerpt(markdown)
    if len(excerpt) < 500:
        return None, "too little text"
    if has_personal_data(excerpt):
        return None, "personal data"
    title = clean_text(str(meta.get("ogTitle") or meta.get("title") or ""), 160)
    if themes.BLOCKED_RE.search(f"{title} {excerpt[:600]}"):
        return None, "reserved topic"
    image = meta.get("ogImage") or meta.get("og:image")
    image = image[0] if isinstance(image, list) else image
    return {"url": spec["url"], "title": title, "site_name": meta.get("ogSiteName") or domain(spec["url"]),
            "published_time": meta.get("article:published_time") or meta.get("publishedTime"),
            "language": meta.get("language"), "image": image if ok.get(image) else None,
            "description": clean_text(str(meta.get("ogDescription") or meta.get("description") or ""), 240),
            "markdown": excerpt}, None


# ------------------------------------------------------------------------------------------------ facts

def verified_facts(facts, payload):
    """Facts whose every number and capitalized name occurs in the tool result."""
    text = json.dumps(payload, ensure_ascii=False)
    hay = text.lower()
    pool = [v for reads in _numbers_in(text) for v, _ in reads]
    out = []
    for fact in facts if isinstance(facts, list) else []:
        fact = str(fact).strip()
        nums, words = _fact_atoms(fact)
        if not (nums or words) or len(fact) > 80 or fact in out:
            continue
        if all(w in hay for w in words) and all(any(abs(v - p) < 1e-9 for v, _ in reads for p in pool) for reads in nums):
            out.append(fact)
    return out[:5]


async def add_facts(api, record):
    payload = record["tool_results"][0]["content"]
    user = f"Request: {record['user_request']}\nResults: {json.dumps(payload, ensure_ascii=False)[:6000]}"
    for temperature in (0.2, 0.7):
        try:
            message, _ = await api.chat(FACT_MODEL, [{"role": "system", "content": FACT_SYSTEM},
                                                     {"role": "user", "content": user}],
                                        tag="facts", temperature=temperature, max_tokens=400, reasoning_effort="none",
                                        response_format={"type": "json_object"})
            record["required_facts"] = verified_facts(parse_json(message["content"])["facts"], payload)
        except (ValueError, KeyError, TypeError, CapReached):
            continue
        if len(record["required_facts"]) >= 3:
            break


# ------------------------------------------------------------------------------------------------ records

def record(spec, tool, tool_name, args, payload, mode, families, retrieved_at):
    family = families[spec["family"]]
    digest = hashlib.sha1(spec["spec_id"].encode()).hexdigest()[:12]
    return {"id": f"{spec['family']}-real-{digest}", "job_id": spec["spec_id"], "family": spec["family"], "group": "tool",
            "split": "train", "language": spec["language"], "today": TODAY, "persona": spec.get("persona"),
            "subtopic": spec.get("subtopic"), "style": spec.get("style"), "complexity": None, "tool_mode": mode,
            "edge_case": None, "distractor_tools": False, "user_request": spec["user_request"], "tools": [tool],
            "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": tool_name, "arguments": args}}],
            "tool_results": [{"tool_call_id": "call_0", "name": tool_name, "content": payload}],
            "required_facts": [], "expected_components": family["expected_components"], "expected_mode": "ui",
            "ui_hint": "", "followups": [], "generator": GENERATOR, "source": "firecrawl", "retrieved_at": retrieved_at}


async def build(args):
    families = {f["id"]: f for f in yaml.safe_load(Path(FAMILIES).read_text())["families"]}
    specs = {s["spec_id"]: s for s in load_jsonl(args.specs)}
    raw = [r for r in load_jsonl(args.raw) if r["success"] and r["spec_id"] in specs and r.get("data")]
    exclude = excluded_urls(args.exclude)
    dropped, prepared = Counter(), []
    if args.mode == "search":
        for r in raw:
            spec, data = specs[r["spec_id"]], r["data"]
            news = spec["kind"] == "news"
            results = keep_results(data.get("news" if news else "web"), "snippet" if news else "description", exclude, dropped)
            if len(results) < MIN_RESULTS:
                dropped["spec: too few results"] += 1
                continue
            images = None if news or "images" not in data else keep_images(data["images"], exclude, dropped)
            prepared.append((r, spec, results, images))
        urls = [x.get("imageUrl") for _, spec, res, _ in prepared if spec["kind"] == "news" for x in res]
        urls += [x["imageUrl"] for *_, images in prepared if images for x in images]
    else:
        prepared = [(r, specs[r["spec_id"]]) for r in raw]
        urls = [(r["data"].get("metadata") or {}).get("ogImage") for r in raw]
    ok = await head_images([u for u in urls if isinstance(u, str)])
    ok = {url: answers and url not in exclude for url, answers in ok.items()}  # thumbnails are URLs of the eval too

    records = []
    for entry in prepared:
        r, spec = entry[0], entry[1]
        if args.mode == "search":
            payload = search_payload(spec, entry[2], entry[3], ok)
            tool = families[spec["family"]]["tools"][0]
            records.append(record(spec, tool, spec["tool_name"], spec["tool_args"], payload, "real_search", families,
                                  r["retrieved_at"]))
        else:
            payload, reason = page_payload(spec, r["data"], ok)
            if payload is None:
                dropped[f"page: {reason}"] += 1
                continue
            records.append(record(spec, OPEN_PAGE_TOOL, "open_page", {"url": spec["url"]}, payload, "real_page", families,
                                  r["retrieved_at"]))

    out = Path(args.out)
    done = {x["id"]: x["required_facts"] for x in load_jsonl(out)}
    for rec in records:
        rec["required_facts"] = done.get(rec["id"], [])
    async with Baseten("facts", args.cap_usd, concurrency=10) as api:
        await asyncio.gather(*(add_facts(api, rec) for rec in records if not rec["required_facts"]))
        usd = api.spent
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(one_line(x) + "\n" for x in records))
    print(json.dumps({"raw": len(raw), "scenarios": len(records), "dropped": dict(dropped),
                      "image_urls_checked": len(ok), "image_urls_ok": sum(ok.values()),
                      "facts": dict(sorted(Counter(len(x["required_facts"]) for x in records).items())),
                      "usd_facts_total": round(usd, 4)}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["search", "pages"])
    ap.add_argument("--specs", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--cap-usd", type=float, default=3.0)
    asyncio.run(build(ap.parse_args()))


if __name__ == "__main__":
    main()
