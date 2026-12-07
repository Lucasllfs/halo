"""Run the real-data searches (and page scrapes) on Firecrawl and keep the raw replies in a local JSONL.
Resumable (skips ids already answered), rate limited, and stops at a credit cap counted from a ledger of
every reply's creditsUsed. Raw replies stay in runs/ (never published); build_real.py trims them.

  python firecrawl_collect.py search --specs runs/rich_v2/queries_eval.jsonl --out runs/rich_v2/raw_eval.jsonl
  python firecrawl_collect.py scrape --specs runs/rich_v2/pages_eval.jsonl --out runs/rich_v2/raw_pages_eval.jsonl
"""

import argparse
import asyncio
import json
import os
import random
import time
from collections import deque
from pathlib import Path

import httpx

from web_filters import one_line

API = "https://api.firecrawl.dev/v2"
LEDGER = Path(__file__).resolve().parent / "runs" / "rich_v2" / "firecrawl_ledger.jsonl"
WEB_IMAGES_EVERY = 4  # one web-research query in four also asks for images


def load_jsonl(path):
    # split on "\n" only: scraped text may carry U+2028, which str.splitlines() treats as a line break
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()] if Path(path).exists() else []


def credits_spent():
    return sum(r["credits"] for r in load_jsonl(LEDGER))


def search_body(spec):
    kind = spec["kind"]
    if kind == "news":
        sources = ["news"]
    elif kind == "web" and int(spec["spec_id"].rsplit("-", 1)[1]) % WEB_IMAGES_EVERY:
        sources = ["web"]
    else:
        sources = ["web", "images"]
    return {"query": spec["search_query"], "limit": 10, "sources": sources, "country": spec["country"],
            "safe": True}  # excludeDomains returns redirect links and empty news; build_real.py filters domains


def scrape_body(spec):
    return {"url": spec["url"], "formats": ["markdown"], "onlyMainContent": True, "timeout": 45000}


class Limiter:
    """At most rpm request starts per minute; a 429 lowers the rate, a quiet stretch raises it again."""

    def __init__(self, rpm):
        self.rpm, self.starts, self.lock = rpm, deque(), asyncio.Lock()
        self.top, self.changed, self.throttled = rpm, time.monotonic(), 0

    async def slot(self):
        while True:
            async with self.lock:
                now = time.monotonic()
                if self.rpm < self.top and now - self.changed > 90:
                    self.rpm, self.changed = self.rpm + 1, now
                while self.starts and now - self.starts[0] > 60:
                    self.starts.popleft()
                if len(self.starts) < self.rpm and (not self.starts or now - self.starts[-1] >= 30 / self.rpm):
                    self.starts.append(now)
                    return
            await asyncio.sleep(0.2)

    def slow_down(self, message):
        self.throttled += 1
        if self.throttled <= 3 or self.throttled % 25 == 0:
            print(f"429 #{self.throttled} at {self.rpm} rpm: {message[:200]}", flush=True)
        if time.monotonic() - self.changed > 20:  # one cut per burst of 429s
            self.rpm, self.changed = max(6, self.rpm - 2), time.monotonic()


async def call(client, limiter, mode, spec, out, state, cap):
    async with state["sem"]:
        if state["spent"] >= cap or state["stop"]:
            return
        body = search_body(spec) if mode == "search" else scrape_body(spec)
        data, status = None, None
        for attempt in range(5):
            await limiter.slot()
            try:
                resp = await client.post(f"{API}/{mode}", json=body)
                status = resp.status_code
                if status == 429:
                    limiter.slow_down(resp.text)
                    await asyncio.sleep(float(resp.headers.get("retry-after") or 20) + random.random() * 5)
                    continue
                if status == 402:
                    state["stop"] = True
                    return
                if status >= 500 or status == 408:
                    await asyncio.sleep(5 * (attempt + 1))
                    continue
                data = resp.json()
                break
            except (httpx.HTTPError, json.JSONDecodeError):
                await asyncio.sleep(5 * (attempt + 1))
        if data is None:
            state["failed"] += 1
            return
        credits = data.get("creditsUsed") or (data.get("data") or {}).get("metadata", {}).get("creditsUsed") or 0
        state["spent"] += credits
        with open(LEDGER, "a") as fh:
            fh.write(json.dumps({"ts": round(time.time()), "mode": mode, "id": spec["spec_id"], "credits": credits,
                                 "status": status}) + "\n")
        if not data.get("success"):
            state["failed"] += 1
            state["errors"].append(str(data.get("error"))[:160])
        out.write(one_line({"spec_id": spec["spec_id"], "status": status, "retrieved_at": time.strftime("%Y-%m-%d"),
                            "credits": credits, "success": bool(data.get("success")), "data": data.get("data")}) + "\n")
        out.flush()
        state["done"] += 1


async def main_async(args):
    if "FIRECRAWL_API_KEY" not in os.environ:
        raise SystemExit("FIRECRAWL_API_KEY is not set (source the repo .env)")
    specs = load_jsonl(args.specs)
    done = {r["spec_id"] for r in load_jsonl(args.out)}
    todo = [s for s in specs if s["spec_id"] not in done]
    if args.limit:
        todo = todo[:: max(1, len(todo) // args.limit)][: args.limit]
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    state = {"sem": asyncio.Semaphore(args.concurrency), "spent": credits_spent(), "stop": False, "failed": 0,
             "done": 0, "errors": []}
    start, spent_before = time.monotonic(), state["spent"]
    limiter = Limiter(args.rpm)
    print(f"todo={len(todo)} credits_spent={spent_before} cap={args.cap_credits}", flush=True)
    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {os.environ['FIRECRAWL_API_KEY']}"}, timeout=90) as client:
        with open(args.out, "a") as out:
            await asyncio.gather(*(call(client, limiter, args.mode, s, out, state, args.cap_credits) for s in todo))
    print(json.dumps({"done": state["done"], "failed": state["failed"], "credits_this_run": state["spent"] - spent_before,
                      "credits_total": state["spent"], "seconds": round(time.monotonic() - start, 1),
                      "throttled_429": limiter.throttled, "final_rpm": limiter.rpm, "errors": state["errors"][:3]}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["search", "scrape"])
    ap.add_argument("--specs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rpm", type=int, default=60)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cap-credits", type=int, default=6000)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
