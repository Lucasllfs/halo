"""Generate TRAIN chat scenarios (requests, tools, mocked tool calls/results, gold facts) with an LLM.

Resumable (append-only JSONL + job ids), async with backoff, hard spending cap, internal dedup.
Only families with split: train in families.yaml are ever generated.

  python gen_scenarios.py --model zai-org/GLM-5.3-Flash --n 50 --out runs/pilot_glm --cap-usd 1
"""

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import yaml
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

HERE = Path(__file__).resolve().parent
FAMILIES = HERE / "families.yaml"
BASE_URL = os.environ.get("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1/")
PT_SHARE = 0.15
PER_CALL = 4
GROUP_WEIGHTS = {"tool": 0.62, "no_tool": 0.28, "text": 0.10}
TOOL_VARIANT_SHARE = 0.4      # tool families: LLM invents a realistic alternative API instead of the canonical one
EDGE_SHARE = 0.08             # tool families: empty / error / partial results
DISTRACTOR_SHARE = 0.3        # no_tool/text families: the app still declares some unrelated tools

PERSONAS = [
    "college student", "high-school teacher", "small business owner", "software engineer", "nurse on night shifts",
    "retired engineer", "freelance designer", "parent of two young kids", "startup founder", "data analyst",
    "marketing manager", "graduate researcher", "travel blogger", "personal trainer", "accountant",
    "real-estate agent", "restaurant owner", "product manager", "journalist", "musician", "lawyer",
    "logistics coordinator", "first-time home buyer", "expat who just moved abroad", "farmer", "pharmacist",
    "customer support lead", "HR generalist", "hobbyist photographer", "amateur runner", "gamer", "retiree on a budget",
]
STYLES = [
    "short and casual, lowercase, maybe a typo", "polite and detailed with context", "terse, like a search query",
    "conversational with a bit of backstory", "precise with explicit constraints (numbers, dates, limits)",
    "a bit stressed / in a hurry", "curious and open-ended",
]
TEXT_STYLES = [
    "one short line, casual", "a few words only", "one polite sentence", "short, lowercase, no punctuation",
    "two short sentences at most",
]
COMPLEXITY = ["simple", "medium", "rich"]
EDGE_KINDS = ["empty", "error", "partial"]

SYSTEM = """You write realistic, diverse test scenarios for a chat assistant that can render rich UI (cards, tables, charts, forms) in its replies.
Each scenario is ONE user turn in a chat app, plus (when tools are involved) the tool call the assistant made and the JSON the tool returned.
Never write scenarios about cooking recipes, quizzes or flashcards, package/shipment tracking, or sports standings/results/player stats (those topics are reserved).
Output ONLY a JSON object: {"scenarios": [ ... ]} with exactly the requested number of scenarios, in the requested order."""

SCENARIO_SPEC = """Each scenario object has these keys:
- "user_request": the user's message, written in {language}, as a real person would type it in a chat app. Vary length and tone per the seed. Never mention UI, components, cards, charts or "OpenUI" unless the seed explicitly says so; people ask for information, not widgets.
- "tools": {tools_rule}
- "tool_calls": {calls_rule}
- "tool_results": {results_rule}
- "required_facts": 2-6 short strings that a correct answer MUST show. {facts_rule}
- "ui_hint": one sentence (English) describing the most helpful layout for the answer, or "plain text" if no UI helps.
- "followups": exactly 2 objects {{"type": ..., "text": ...}} with what this user would plausibly send next, in {language}. Types: "click" (a natural follow-up action/question about the result), "edit" (asks to change the presentation, e.g. sort, filter, switch chart type, add a column), "question" (asks something about the shown result that needs a plain text answer), "form_submit" (only if the ideal answer is a form: the user's filled-in values as a short message).

Realism rules:
- Concrete, specific entities (real-sounding names, cities, products, tickers, airlines, dates consistent with today's date {today}).
- Numbers must look like real data: irregular values (e.g. 18.4, 1,237, $349.99), not round or repeating sequences; values vary across items.
- Tool results look like real API payloads (ids, ISO timestamps, units, currency codes, nested objects where natural, sometimes extra fields the user does not need). Keep each tool result compact: at most ~40 list items or time points, under ~1200 tokens.
- URLs in tool results look real (https, plausible domain and path). Image URLs, when the API would have them, use https://picsum.photos/seed/<short-keyword>/800/500 or a plausible CDN path.
- The persona shapes WHAT the user needs and HOW they write. Most people do not introduce themselves; mention who they are only when it matters for the request (at most one scenario in the batch).
- Do NOT reuse the same entities, numbers or phrasing across the scenarios of this batch."""

TOOL_RULES = {
    "canonical": ("copy exactly the tools given below (OpenAI function format).",
                  "1-2 calls the assistant made to answer, as [{{\"id\": \"call_1\", \"type\": \"function\", \"function\": {{\"name\": ..., \"arguments\": {{...}}}}}}] with arguments as a JSON object that matches the schema and the request."),
    "variant": ("invent a realistic alternative API for the same purpose (different function names, parameter names and response shape than the reference below, like a different vendor's API), 1-2 functions in OpenAI function format with JSON-schema parameters.",
                "1-2 calls to YOUR tools, as [{{\"id\": \"call_1\", \"type\": \"function\", \"function\": {{\"name\": ..., \"arguments\": {{...}}}}}}] with arguments as a JSON object."),
}
RESULTS_RULE = "one entry per call: [{{\"tool_call_id\": \"call_1\", \"name\": ..., \"content\": <the JSON object the tool returned>}}]."
EDGE_RULES = {
    "empty": "The tool returned NO matching results (empty list / zero matches) — a realistic empty payload. required_facts should then state that nothing was found and echo the search constraints.",
    "error": "The tool returned an error payload (e.g. rate limit, invalid location, service unavailable) with an error code and message. required_facts: the error meaning.",
    "partial": "The tool returned only partial data (some fields null or missing, fewer items than requested, a warning field). required_facts: what is available and what is missing.",
}


def load_families(split="train"):
    data = yaml.safe_load(FAMILIES.read_text())
    return [f for f in data["families"] if f["split"] == split], data


def scenario_id(family, text):
    return f"{family}-{hashlib.sha1(text.strip().lower().encode()).hexdigest()[:12]}"


def build_jobs(families, n_scenarios, seed, component_plan=None):
    """Deterministic job list: each job asks for PER_CALL scenarios of one family/language. With a component plan
    ({component: {"families": [...], "need": ...}}) the jobs cycle through its components, each on one of its families."""
    rng = random.Random(seed)
    if component_plan:
        return component_jobs(families, n_scenarios, rng, seed, component_plan)
    by_group = {}
    for fam in families:
        by_group.setdefault(fam["group"], []).append(fam)
    tool_fams = by_group.get("tool", [])
    n_jobs = -(-n_scenarios // PER_CALL)
    jobs = []
    for j in range(n_jobs):
        group = rng.choices(list(GROUP_WEIGHTS), weights=list(GROUP_WEIGHTS.values()))[0]
        fam = rng.choice(by_group[group])
        language = "Brazilian Portuguese" if rng.random() < PT_SHARE else "English"
        today = date(2026, 1, 5) + timedelta(days=rng.randrange(0, 360))
        seeds = []
        for _ in range(PER_CALL):
            seeds.append({
                "persona": rng.choice(PERSONAS),
                "subtopic": rng.choice(fam.get("subtopics") or ["general"]),
                "style": rng.choice(TEXT_STYLES if group == "text" else STYLES),
                "complexity": "simple" if group == "text" else rng.choice(COMPLEXITY),
            })
        job = {"job_id": f"j{seed}-{j:05d}", "family": fam["id"], "group": group, "language": language,
               "today": today.isoformat(), "seeds": seeds}
        if group == "tool":
            job["tool_mode"] = "variant" if rng.random() < TOOL_VARIANT_SHARE else "canonical"
            job["edge"] = [rng.choice(EDGE_KINDS) if rng.random() < EDGE_SHARE else None for _ in range(PER_CALL)]
        elif rng.random() < DISTRACTOR_SHARE and tool_fams:
            job["distractor_family"] = rng.choice(tool_fams)["id"]
        jobs.append(job)
    return jobs


def component_jobs(families, n_scenarios, rng, seed, plan):
    fam_by_id = {f["id"]: f for f in families}
    jobs = []
    for j in range(-(-n_scenarios // PER_CALL)):
        component = sorted(plan)[j % len(plan)]
        fam = fam_by_id[rng.choice(plan[component]["families"])]
        group = fam["group"]
        language = "Brazilian Portuguese" if rng.random() < PT_SHARE else "English"
        today = date(2026, 1, 5) + timedelta(days=rng.randrange(0, 360))
        seeds = [{"persona": rng.choice(PERSONAS), "subtopic": rng.choice(fam.get("subtopics") or ["general"]),
                  "style": rng.choice(STYLES), "complexity": rng.choice(["medium", "rich"])} for _ in range(PER_CALL)]
        job = {"job_id": f"c{seed}-{j:05d}", "family": fam["id"], "group": group, "language": language,
               "today": today.isoformat(), "seeds": seeds, "component": component, "need": plan[component]["need"]}
        if group == "tool":
            job["tool_mode"] = "variant" if rng.random() < TOOL_VARIANT_SHARE else "canonical"
            job["edge"] = [None] * PER_CALL
        jobs.append(job)
    return jobs


def build_prompt(job, fam_by_id):
    fam = fam_by_id[job["family"]]
    lang = job["language"]
    lines = [f"Family: {fam['id']} — {fam['description']}", f"Today's date: {job['today']}.", ""]
    if job["group"] == "tool":
        tools_rule, calls_rule = TOOL_RULES[job["tool_mode"]]
        results_rule = RESULTS_RULE
        facts_rule = "Copy them verbatim from the tool results (exact numbers with their formatting, names, dates)."
        ref = json.dumps(fam["tools"], ensure_ascii=False)
        lines.append(("Tools to copy exactly: " if job["tool_mode"] == "canonical" else "Reference API (do NOT copy it; write a different one): ") + ref)
    else:
        if job.get("distractor_family"):
            tools_rule = "copy exactly the tools given below; the app declares them but they are NOT needed for this request."
            lines.append("Declared tools (not needed here): " + json.dumps(fam_by_id[job["distractor_family"]]["tools"], ensure_ascii=False))
        else:
            tools_rule = "[] (no tools)."
        calls_rule = "[] (the assistant answers without tools)."
        results_rule = "[]."
        if fam["group"] == "text":
            facts_rule = "Key points of a good plain-text answer (short)."
        elif fam["id"] == "user_data_viz":
            facts_rule = "Copy values verbatim from the data pasted in the user_request (the request MUST contain the data: CSV, list or small table with 5-30 irregular values)."
        elif fam["id"] == "text_summary":
            facts_rule = "Key facts that appear verbatim in the pasted text (the request MUST contain the pasted text, 120-400 words, realistic)."
        else:
            facts_rule = "Key points a correct, complete answer must cover (well-established facts only; no invented statistics)."
    lines.append("")
    lines.append(SCENARIO_SPEC.format(language=lang, tools_rule=tools_rule, calls_rule=calls_rule,
                                      results_rule=results_rule, facts_rule=facts_rule, today=job["today"]))
    lines.append("")
    if job.get("need"):
        lines.append(f"Every scenario must be a request whose most helpful answer naturally needs {job['need']}. "
                     "The user still asks for information or a task, never for a widget or a layout; the data "
                     "(tool results or the request itself) must hold what that answer shows.")
        lines.append("")
    lines.append(f"Write {PER_CALL} scenarios, one per seed, in this order:")
    for i, s in enumerate(job["seeds"]):
        extra = ""
        if job.get("edge") and job["edge"][i]:
            extra = " EDGE CASE: " + EDGE_RULES[job["edge"][i]]
        lines.append(f"{i + 1}. persona: {s['persona']}; subtopic: {s['subtopic']}; writing style: {s['style']}; complexity: {s['complexity']}.{extra}")
    return "\n".join(lines)


def check_scenario(sc, job, fam_by_id):
    """Return an error string, or None when the scenario is well formed."""
    for key in ("tools", "tool_calls", "tool_results", "followups"):
        if sc.get(key) is None:
            sc[key] = []
    for key in ("user_request", "required_facts"):
        if key not in sc:
            return f"missing {key}"
    if not isinstance(sc["user_request"], str) or len(sc["user_request"].strip()) < 3:
        return "bad user_request"
    if not isinstance(sc["required_facts"], list) or not sc["required_facts"]:
        return "no required_facts"
    if job["group"] == "tool":
        if not sc["tools"] or not sc["tool_calls"] or len(sc["tool_results"]) != len(sc["tool_calls"]):
            return "tool family without tools/calls/results"
        names = {t.get("function", {}).get("name") for t in sc["tools"] if isinstance(t, dict)}
        if job["tool_mode"] == "canonical":
            sc["tools"] = fam_by_id[job["family"]]["tools"]
            names = {t["function"]["name"] for t in sc["tools"]}
        call_ids = set()
        for call in sc["tool_calls"]:
            fn = call.get("function", {}) if isinstance(call, dict) else {}
            if fn.get("name") not in names:
                return f"call to undeclared tool {fn.get('name')}"
            if isinstance(fn.get("arguments"), str):
                try:
                    fn["arguments"] = json.loads(fn["arguments"])
                except json.JSONDecodeError:
                    return "arguments not JSON"
            if not isinstance(fn.get("arguments"), dict):
                return "arguments not an object"
            call_ids.add(call.get("id"))
        for res in sc["tool_results"]:
            if res.get("tool_call_id") not in call_ids or "content" not in res:
                return "tool_result does not match a call"
    else:
        if sc["tool_calls"] or sc["tool_results"]:
            return "no-tool family with tool calls"
        if job.get("distractor_family"):
            sc["tools"] = fam_by_id[job["distractor_family"]]["tools"]
        else:
            sc["tools"] = []
    return None


def shingles(text, n=5):
    toks = re.findall(r"\w+", text.lower())
    return {" ".join(toks[i:i + n]) for i in range(max(1, len(toks) - n + 1))}


class Dedup:
    def __init__(self, threshold=0.6):
        self.threshold = threshold
        self.seen = {}

    def add(self, family, text):
        """False when text duplicates an earlier request of the same family."""
        sh = shingles(text)
        for other in self.seen.setdefault(family, []):
            inter = len(sh & other)
            if inter and inter / len(sh | other) >= self.threshold:
                return False
        self.seen[family].append(sh)
        return True


def fetch_prices(api_key):
    """USD per token for every Nebius model (from the models endpoint)."""
    resp = httpx.get(BASE_URL + "models", params={"verbose": "true"},
                     headers={"Authorization": f"Bearer {api_key}"}, timeout=30)
    resp.raise_for_status()
    out = {}
    for m in resp.json()["data"]:
        p = m.get("pricing") or {}
        out[m["id"]] = (float(p.get("prompt") or 0), float(p.get("completion") or 0))
    return out


class Runner:
    def __init__(self, args, fam_by_id, prices):
        self.args = args
        self.fam_by_id = fam_by_id
        self.price_in, self.price_out = prices[args.model]
        self.out_dir = Path(args.out)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.scen_path = self.out_dir / "scenarios.jsonl"
        self.calls_path = self.out_dir / "calls.jsonl"
        self.rejects_path = self.out_dir / "rejects.jsonl"
        self.client = AsyncOpenAI(api_key=os.environ["NEBIUS_API_KEY"], base_url=BASE_URL, timeout=args.timeout, max_retries=0)
        self.dedup = Dedup()
        self.done_jobs, self.spent, self.n_written = set(), 0.0, 0
        self.tokens_in = self.tokens_out = 0
        self.stop = False
        self._restore()

    def _restore(self):
        if self.calls_path.exists():
            for line in self.calls_path.read_text().splitlines():
                rec = json.loads(line)
                self.spent += rec["usd"]
                self.tokens_in += rec["prompt_tokens"]
                self.tokens_out += rec["completion_tokens"]
                if rec["status"] == "ok" and rec["kept"] > 0:
                    self.done_jobs.add(rec["job_id"])
        if self.scen_path.exists():
            for line in self.scen_path.read_text().splitlines():
                sc = json.loads(line)
                self.dedup.add(sc["family"], sc["user_request"])
                self.n_written += 1

    def _append(self, path, obj):
        with path.open("a") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    async def _call(self, prompt):
        delay = 2.0
        for attempt in range(8):
            try:
                kwargs = dict(model=self.args.model, temperature=self.args.temperature, max_tokens=self.args.max_tokens,
                              messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                              response_format={"type": "json_object"})
                if self.args.extra_body:
                    kwargs["extra_body"] = json.loads(self.args.extra_body)
                return await self.client.chat.completions.create(**kwargs)
            except APIStatusError as exc:
                if exc.status_code not in (408, 409, 429, 500, 502, 503, 504, 529) or attempt == 7:
                    raise
            except (APIConnectionError, APITimeoutError):
                if attempt == 7:
                    raise
            await asyncio.sleep(delay + random.random() * delay)
            delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")

    async def run_job(self, job, sem):
        async with sem:
            if self.stop:
                return
            prompt = build_prompt(job, self.fam_by_id)
            t0 = time.time()
            status, usage, content = "ok", None, ""
            try:
                resp = await self._call(prompt)
                usage = resp.usage
                content = resp.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001  (record and move on; the job is retried on resume)
                status = f"api_error: {type(exc).__name__}: {str(exc)[:200]}"
            p_tok = usage.prompt_tokens if usage else 0
            c_tok = usage.completion_tokens if usage else 0
            usd = p_tok * self.price_in + c_tok * self.price_out
            self.spent += usd
            self.tokens_in += p_tok
            self.tokens_out += c_tok
            kept = 0
            if status == "ok":
                try:
                    raw = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip()))
                    if isinstance(raw, dict) and "scenarios" not in raw:
                        lists = [v for v in raw.values() if isinstance(v, list)]
                        raw = lists[0] if len(lists) == 1 else ([raw] if "user_request" in raw else raw)
                    scenarios = raw["scenarios"] if isinstance(raw, dict) else raw
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    status = f"bad_json: {exc}"
                    scenarios = []
                for i, sc in enumerate(scenarios[:PER_CALL]):
                    if not isinstance(sc, dict):
                        continue
                    err = check_scenario(sc, job, self.fam_by_id)
                    if err is None and not self.dedup.add(job["family"], sc["user_request"]):
                        err = "duplicate"
                    if err:
                        self._append(self.rejects_path, {"job_id": job["job_id"], "reason": err, "scenario": sc})
                        continue
                    seed = job["seeds"][i] if i < len(job["seeds"]) else {}
                    fam = self.fam_by_id[job["family"]]
                    record = {
                        "id": scenario_id(job["family"], sc["user_request"]), "job_id": job["job_id"],
                        "family": job["family"], "group": job["group"], "split": "train",
                        "language": "pt" if job["language"].startswith("Brazilian") else "en",
                        "today": job["today"], **seed,
                        "tool_mode": job.get("tool_mode"), "edge_case": (job.get("edge") or [None] * PER_CALL)[i] if i < PER_CALL else None,
                        "distractor_tools": bool(job.get("distractor_family")),
                        "user_request": sc["user_request"], "tools": sc["tools"], "tool_calls": sc["tool_calls"],
                        "tool_results": sc["tool_results"], "required_facts": sc["required_facts"],
                        "expected_components": fam["expected_components"],
                        "expected_mode": "text" if fam["group"] == "text" else "ui",
                        "ui_hint": sc.get("ui_hint", ""), "followups": sc.get("followups", []),
                        "generator": f"nebius:{self.args.model}", "component": job.get("component"),
                    }
                    self._append(self.scen_path, record)
                    kept += 1
                    self.n_written += 1
            self._append(self.calls_path, {"job_id": job["job_id"], "family": job["family"], "status": status,
                                           "kept": kept, "prompt_tokens": p_tok, "completion_tokens": c_tok,
                                           "usd": round(usd, 6), "seconds": round(time.time() - t0, 1)})
            if self.spent >= self.args.cap_usd:
                self.stop = True
                print(f"[cap] spent ${self.spent:.4f} >= cap ${self.args.cap_usd}; stopping", flush=True)

    async def run(self, jobs):
        todo = [j for j in jobs if j["job_id"] not in self.done_jobs]
        print(f"model={self.args.model} jobs={len(jobs)} todo={len(todo)} written={self.n_written} spent=${self.spent:.4f}", flush=True)
        if self.spent >= self.args.cap_usd:
            print("[cap] already reached", flush=True)
            return
        sem = asyncio.Semaphore(self.args.concurrency)
        tasks = [asyncio.create_task(self.run_job(j, sem)) for j in todo]
        t0, last = time.time(), 0
        for i, fut in enumerate(asyncio.as_completed(tasks), 1):
            await fut
            if time.time() - last > 30 or i == len(tasks):
                last = time.time()
                print(f"[{time.strftime('%H:%M:%S')}] jobs {i}/{len(todo)} scenarios={self.n_written} "
                      f"tokens in/out={self.tokens_in}/{self.tokens_out} spent=${self.spent:.4f} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)
            if self.stop:
                for t in tasks:
                    t.cancel()
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, required=True, help="target number of scenarios (before rejects)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap-usd", type=float, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--extra-body", default="", help="JSON merged into the request body")
    ap.add_argument("--component-plan", default=None, help="JSON {component: {families, need}}: every job targets one")
    args = ap.parse_args()
    if "NEBIUS_API_KEY" not in os.environ:
        sys.exit("NEBIUS_API_KEY is not set (source the repo .env)")
    families, _ = load_families("train")
    fam_by_id = {f["id"]: f for f in families}
    plan = json.loads(Path(args.component_plan).read_text()) if args.component_plan else None
    jobs = build_jobs(families, args.n, args.seed, plan)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "config.json").write_text(json.dumps({**vars(args), "n_jobs": len(jobs)}, indent=1))
    runner = Runner(args, fam_by_id, fetch_prices(os.environ["NEBIUS_API_KEY"]))
    asyncio.run(runner.run(jobs))
    print(json.dumps({"scenarios": runner.n_written, "usd": round(runner.spent, 4),
                      "tokens_in": runner.tokens_in, "tokens_out": runner.tokens_out}), flush=True)


if __name__ == "__main__":
    main()
