"""Baseten Model APIs client with a spend ledger: every call appends its tokens and US$ (at the prices
/v1/models lists) to a JSONL, and calls stop when a purpose reaches its cap. The key comes from the
environment (BASETEN_API_KEY)."""

import asyncio
import json
import os
import random
import re
import time
from collections import deque
from pathlib import Path

import httpx

BASE_URL = "https://inference.baseten.co/v1"
LEDGER = Path(__file__).resolve().parent / "runs" / "rich_v2" / "baseten_ledger.jsonl"
RETRYABLE = (408, 409, 429, 500, 502, 503, 504, 524, 529)


class CapReached(RuntimeError):
    pass


def spent(purpose=None, ledger=LEDGER):
    if not Path(ledger).exists():
        return 0.0
    rows = [json.loads(l) for l in Path(ledger).read_text().splitlines() if l.strip()]
    return sum(r["usd"] for r in rows if purpose is None or r["purpose"] == purpose)


class Baseten:
    def __init__(self, purpose, cap_usd, concurrency=8, rpm=100, timeout=600, ledger=LEDGER):
        if "BASETEN_API_KEY" not in os.environ:
            raise SystemExit("BASETEN_API_KEY is not set (source the repo .env)")
        self.purpose, self.cap, self.rpm, self.ledger = purpose, cap_usd, rpm, Path(ledger)
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.spent = spent(purpose, ledger)
        self.sem = asyncio.Semaphore(concurrency)
        self.starts = deque()
        self.client = httpx.AsyncClient(base_url=BASE_URL, timeout=timeout,
                                        headers={"Authorization": f"Bearer {os.environ['BASETEN_API_KEY']}"})
        self.prices = {}

    async def __aenter__(self):
        data = (await self.client.get("/models")).json()["data"]
        self.prices = {m["id"]: m["pricing"] for m in data}
        return self

    async def __aexit__(self, *exc):
        await self.client.aclose()

    async def _slot(self):
        while True:
            now = time.monotonic()
            while self.starts and now - self.starts[0] > 60:
                self.starts.popleft()
            if len(self.starts) < self.rpm:
                self.starts.append(now)
                return
            await asyncio.sleep(0.5)

    def _cost(self, model, usage):
        price = self.prices[model]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return ((usage["prompt_tokens"] - cached) * float(price["prompt"])
                + cached * float(price.get("input_cache_read") or price["prompt"])
                + usage["completion_tokens"] * float(price["completion"]))

    async def chat(self, model, messages, tag="", **params):
        """The first choice (message + finish_reason) and its usage. Raises CapReached at the purpose's cap."""
        async with self.sem:
            if self.spent >= self.cap:
                raise CapReached(f"{self.purpose}: US$ {self.spent:.4f} of {self.cap}")
            delay = 4.0
            for attempt in range(7):
                await self._slot()
                try:
                    resp = await self.client.post("/chat/completions", json={"model": model, "messages": messages, **params})
                    if resp.status_code in RETRYABLE:
                        raise httpx.HTTPStatusError(f"retryable {resp.status_code}", request=resp.request, response=resp)
                    data = resp.json()
                    break
                except (httpx.HTTPError, json.JSONDecodeError):
                    if attempt == 6:
                        raise
                    await asyncio.sleep(delay + random.random() * delay)
                    delay = min(delay * 2, 60)
            if not data.get("choices"):
                raise RuntimeError(f"{model}: {json.dumps(data)[:300]}")
            usage = data["usage"]
            usd = self._cost(model, usage)
            self.spent += usd
            with open(self.ledger, "a") as fh:
                fh.write(json.dumps({"ts": round(time.time()), "purpose": self.purpose, "tag": tag, "model": model,
                                     "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
                                     "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                                     "usd": usd}) + "\n")
            choice = data["choices"][0]
            return {**choice["message"], "finish_reason": choice.get("finish_reason")}, usage


def parse_json(text):
    """The first JSON object or array in a model reply (tolerates a fence or prose around it)."""
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text or "")
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    if start < 0:
        raise ValueError("no JSON in reply")
    return json.JSONDecoder().raw_decode(text[start:])[0]
