"""Rewrite target reasoning that cites the teacher's prompt, which the student never sees, as the model's own
judgment: "Per the rules, greetings should be plain text" -> "Greetings should be plain text".

First a regex (cite.regex_rewrite) for the "per the rules" clauses; what still cites or quotes the prompt goes to a
small Nebius model. A model rewrite is kept only if nothing cites or quotes the prompt and a second call reads the
same decision in it (interface, plain text or tool call) as in the reply the row actually has. Rows that fail twice
keep the original notes minus the sentences that cite. Resumable: one line per reasoning in --cache, keyed by the
sha1 of the original.

  python rewrite_reasoning.py --rows runs/sft_v1/train.jsonl runs/sft_v1/validation.jsonl \
      --extra runs/sft_v1/pairs_reasoning.jsonl --cache runs/sft_v1/reasoning_rewrites.jsonl
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from cite import citations, prompt_grams, quotes_prompt, regex_rewrite

PROMPTS = Path(__file__).resolve().parent.parent / "prompt"
BASE_URL = os.environ.get("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1/")
USD_PER_M = {"Qwen/Qwen3-30B-A3B-Instruct-2507": (0.10, 0.30), "openai/gpt-oss-120b": (0.15, 0.60)}
DECISIONS = {"INTERFACE": "AN INTERFACE (an openui-lang block)", "TEXT": "PLAIN TEXT, no interface", "TOOL": "A TOOL CALL"}

EDIT = (
    "You edit an assistant's private reasoning notes, which another model will learn to imitate. The notes mention a "
    'document that model will never see: "the rules", "the instructions", "the system prompt", "inline mode", "chat app '
    'rules", "the examples", "the system says", and sentences quoted from it.\n'
    "Rewrite the notes so that nothing mentions or quotes any such document. Each point becomes the assistant's own "
    "judgment about what suits this request.\n"
    '- "Per the rules, greetings should be plain text." -> "It\'s a greeting; plain text fits better than an interface."\n'
    '- "The system says to cite only tool data, so no invented prices." -> "I only have the tool data, so I won\'t '
    'invent prices."\n'
    "They stay NOTES written before replying (what the user wants, what to show, which format and why). Never write "
    "the reply itself. Keep the same final decision, facts, names, numbers, plan and language. Drop deliberation that "
    "is only about conflicting instructions. Add nothing new and do not make the notes longer.\n"
    "Keep the original voice: short plain sentences in the same paragraph style, no bullet points, no markdown, no "
    "headings, ordinary ASCII hyphens. Change only what has to change and keep the other sentences word for word. "
    "Output only the rewritten notes.")
JUDGE = (
    "These are an assistant's notes written before replying. What kind of reply do they settle on? INTERFACE (it builds "
    "a card, table, chart or other openui-lang UI), TEXT (it answers in plain text), TOOL (it calls a tool or function "
    "first), or UNCLEAR. Answer with one of those four words only.")


def sha(text):
    return hashlib.sha1(text.encode()).hexdigest()


def decision_of(message):
    if message.get("tool_calls"):
        return "TOOL"
    content = message.get("content") or ""
    return "INTERFACE" if "```openui" in content or re.search(r"^\s*root\s*=", content, re.M) else "TEXT"


def load(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().split("\n") if l.strip()] if p.exists() else []


class Rewriter:
    def __init__(self, args, grams):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(api_key=os.environ["NEBIUS_API_KEY"], base_url=BASE_URL, timeout=120, max_retries=4)
        self.args, self.grams = args, grams
        self.usage = Counter()

    def usd(self):
        return sum(self.usage[f"{m}|in"] * p[0] + self.usage[f"{m}|out"] * p[1] for m, p in USD_PER_M.items()) / 1e6

    async def call(self, model, system, user, max_tokens, temperature):
        if self.usd() >= self.args.budget:
            raise RuntimeError(f"budget of US$ {self.args.budget} reached")
        kwargs = {"extra_body": {"reasoning_effort": "low"}} if "gpt-oss" in model else {}
        r = await self.client.chat.completions.create(
            model=model, temperature=temperature, max_tokens=max_tokens, **kwargs,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        self.usage[f"{model}|in"] += r.usage.prompt_tokens
        self.usage[f"{model}|out"] += r.usage.completion_tokens
        self.usage["calls"] += 1
        return (r.choices[0].message.content or "").strip(), r.choices[0].finish_reason

    @staticmethod
    def tidy(text):
        return text.replace("\u2011", "-").replace("\u202f", " ").replace("\u00a0", " ").strip()

    def clean(self, text):
        return not citations(text) and not quotes_prompt(text, self.grams) and "openui mode" not in text.lower()

    @staticmethod
    def still_notes(out, original, reply):
        """A rewrite reuses the notes' own words, keeps their prose style and is not the reply copied out."""
        bullets = r"(?m)^\s*(?:[-*\u2022]|\d+\.)\s+"
        if len(re.findall(bullets, out)) > len(re.findall(bullets, original)) + 1:
            return False
        words, source = re.findall(r"\w+", out.lower()), set(re.findall(r"\w+", original.lower()))
        if len(out) < min(60, len(original) // 4) or sum(w in source for w in words) < 0.4 * len(words):
            return False
        grams = {tuple(words[i:i + 8]) for i in range(len(words) - 7)}
        answer = re.findall(r"\w+", reply.lower())
        copied = grams & {tuple(answer[i:i + 8]) for i in range(len(answer) - 7)}
        return len(copied) < max(3, 0.25 * len(grams))

    async def judge(self, notes):
        model = self.args.judge_model
        out, _ = await self.call(model, JUDGE, notes[-6000:], 400 if "gpt-oss" in model else 8, 0.0)
        found = re.findall(r"INTERFACE|TEXT|TOOL|UNCLEAR", out.upper())
        return found[0] if found else "UNCLEAR"

    async def one(self, job):
        original, decision = job["reasoning"], job["decision"]
        by_regex = regex_rewrite(original).strip()
        if by_regex and self.clean(by_regex):
            return {"rewritten": by_regex, "method": "regex"}
        user = (f"The user asked:\n{job['user'][:1500]}\n\nThe assistant's final reply is: {DECISIONS[decision]}.\n\n"
                f"Notes to rewrite:\n{by_regex or original}")
        limit = min(6000, len(original) // 2 + 600)  # gpt-oss gets twice this: its own reasoning comes out of it
        original_reads, fails = None, []
        tries = [(self.args.model, 0.2), (self.args.model, 0.7), (self.args.fallback_model, 0.2)]
        for attempt, (model, temperature) in enumerate(tries):
            out, finish = await self.call(model, EDIT, user, limit * (2 if "gpt-oss" in model else 1), temperature)
            out = self.tidy(out)
            why = ("cut" if finish != "stop" else "length" if len(out) < 15 or len(out) > 1.25 * len(original) + 200
                   else "still_cites" if not self.clean(out)
                   else "not_notes" if not self.still_notes(out, original, job.get("reply", "")) else None)
            if why:
                fails.append(why)
                continue
            reads = await self.judge(out)
            if reads != decision:
                original_reads = original_reads or await self.judge(original)
                # notes that never stated the decision cannot lose it
                if not (reads == "UNCLEAR" and original_reads != decision):
                    fails.append(f"decision:{reads}")
                    continue
            return {"rewritten": out, "method": f"model:{model}", "attempt": attempt + 1, "judge": reads, "fails": fails}
        # Last resort: drop the sentences that cite; where what is left no longer reads as the row's reply, say which
        # reply it is.
        kept = [s for s in re.split(r"(?<=[.!?])\s+|\n+", by_regex or original) if s and self.clean(s)]
        text = " ".join(kept).strip()
        closing = {"TEXT": "A plain-text reply fits this better than an interface.",
                   "INTERFACE": "An interface presents this best, so I'll build one.",
                   "TOOL": "I need data from a tool before answering."}[decision]
        if len(text) < 15:
            return {"rewritten": closing, "method": "fixed_sentence", "fails": fails}
        if await self.judge(text) != decision:
            return {"rewritten": f"{text} {closing}", "method": "sentences_dropped+closing", "fails": fails}
        return {"rewritten": text, "method": "sentences_dropped", "fails": fails}


async def run(args):
    grams = prompt_grams([(PROMPTS / n).read_text() for n in
                          ("teacher_prompt_v1.txt", "teacher_prompt_v2.txt", "openui_system_prompt.txt")])
    jobs = {}
    for path in args.rows:
        for row in load(path):
            if row["kind"] == "replay" or row.get("reasoning_rewritten"):
                continue
            last = row["messages"][-1]
            users = [m["content"] for m in row["messages"] if m["role"] == "user"]
            jobs[sha(last["reasoning_content"])] = {"reasoning": last["reasoning_content"], "decision": decision_of(last),
                                                    "user": users[-1], "kind": row["kind"], "reply": last.get("content") or ""}
    for extra in args.extra or []:
        for r in load(extra):
            jobs.setdefault(sha(r["reasoning"]), {**r, "kind": "rejected"})
    done = {r["key"] for r in load(args.cache)}
    rewriter = Rewriter(args, grams)
    todo = [(k, j) for k, j in sorted(jobs.items())
            if k not in done and (citations(j["reasoning"]) or quotes_prompt(j["reasoning"], grams))]
    print(f"{len(jobs)} reasonings, {len(todo)} to rewrite", flush=True)
    if args.limit:
        todo = todo[::max(1, len(todo) // args.limit)][:args.limit]
    Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
    gate, methods = asyncio.Semaphore(args.concurrency), Counter()
    with open(args.cache, "a") as fh:
        async def work(key, job):
            async with gate:
                try:
                    result = await rewriter.one(job)
                except Exception as e:  # left out of the cache: the next run retries it
                    methods[f"error:{type(e).__name__}"] += 1
                    return
            methods[result["method"]] += 1
            fh.write(json.dumps({"key": key, "kind": job["kind"], "decision": job["decision"], **result,
                                 "original": job["reasoning"]}, ensure_ascii=False) + "\n")
            fh.flush()
            if sum(methods.values()) % 200 == 0:
                print(sum(methods.values()), dict(methods), f"US$ {rewriter.usd():.4f}", flush=True)

        await asyncio.gather(*(work(k, j) for k, j in todo))
    report = {"this_run": dict(methods), "usd_this_run": round(rewriter.usd(), 5), "usage": dict(rewriter.usage)}
    with open(args.ledger, "a") as fh:
        fh.write(json.dumps(report) + "\n")
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--extra", nargs="*")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ledger", default="results/sft_v1/rewrite_ledger.jsonl")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--fallback-model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--judge-model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--budget", type=float, default=1.8)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if "NEBIUS_API_KEY" not in os.environ:
        sys.exit("NEBIUS_API_KEY is not set (source the repo .env)")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
