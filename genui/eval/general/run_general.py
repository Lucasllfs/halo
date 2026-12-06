"""General-ability suite WITHOUT the trigger (no system message): does fine-tuning leave the model's general
behaviour alone? Fixed public sets, pinned by Hub revision; the seed changes only the sampling seed.

  ifeval  google/IFEval, all 541 prompts; graded by the original google-research checker (vendor/, pinned commit)
  mmlu    TIGER-Lab/MMLU-Pro test, 500 questions stratified by category (selection seed 0)
  gsm8k   openai/gsm8k main test, 500 problems (selection seed 0)
  bfcl    BFCL v3 simple 100, multiple 50, parallel 50, parallel_multiple 50, irrelevance 50 (selection seed 0);
          graded by a simplified AST check written here (function names, required and allowed arguments, values
          against the possible answers with BFCL's string normalization), not the official leaderboard scorer

  VLLM_SERVER_URL=http://localhost:8000/v1 python run_general.py --label base --seed 0
"""

import argparse
import asyncio
import copy
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import httpx
import nltk
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "vendor")]
from instruction_following_eval import evaluation_lib  # noqa: E402
from run_eval import bootstrap_ci, load_jsonl, mean, resolve_model, sample_config  # noqa: E402

DATA = {
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84"),
    "mmlu": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"),
    "bfcl": ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"),
}
MAX_TOKENS = {"ifeval": 4096, "mmlu": 4096, "gsm8k": 3072, "bfcl": 2048}
BFCL_PARTS = {"simple": 100, "multiple": 50, "parallel": 50, "parallel_multiple": 50, "irrelevance": 50}
LETTERS = "ABCDEFGHIJ"
BFCL_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def fetch(bench, filename):
    repo, rev = DATA[bench]
    return hf_hub_download(repo, filename, repo_type="dataset", revision=rev)


# ------------------------------------------------------------------------------------------------ items

def ifeval_items():
    rows = load_jsonl(fetch("ifeval", "ifeval_input_data.jsonl"))
    return [{"id": f"ifeval-{r['key']}", "user_request": r["prompt"], "ref": r} for r in rows]


def mmlu_items(n=500):
    table = pq.read_table(fetch("mmlu", "data/test-00000-of-00001.parquet")).to_pylist()
    by_cat = defaultdict(list)
    for r in table:
        by_cat[r["category"]].append(r)
    rng, picked = random.Random(0), []
    cats = sorted(by_cat)
    for i, cat in enumerate(cats):
        k = n // len(cats) + (i < n % len(cats))
        picked += rng.sample(by_cat[cat], k)
    items = []
    for r in picked:
        opts = "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(r["options"]))
        prompt = (f"The following is a multiple choice question about {r['category']}.\n\n{r['question']}\n\n{opts}\n\n"
                  "Think it through, then finish with \"The answer is (X)\" where X is the letter of the correct option.")
        items.append({"id": f"mmlu-{r['question_id']}", "user_request": prompt, "ref": {"answer": r["answer"]}})
    return items


def gsm8k_items(n=500):
    rows = pq.read_table(fetch("gsm8k", "main/test-00000-of-00001.parquet")).to_pylist()
    idx = sorted(random.Random(0).sample(range(len(rows)), n))
    return [{"id": f"gsm8k-{i}", "user_request": rows[i]["question"] + "\n\nSolve it step by step and finish with "
             "\"The final answer is N\" where N is a number.", "ref": {"answer": rows[i]["answer"].split("####")[-1].strip()}}
            for i in idx]


def _bfcl_schema(obj):
    if isinstance(obj, dict):
        out = {k: _bfcl_schema(v) for k, v in obj.items()}
        if isinstance(out.get("type"), str):
            out["type"] = BFCL_TYPES.get(out["type"], out["type"])
        return out
    if isinstance(obj, list):
        return [_bfcl_schema(v) for v in obj]
    return obj


def bfcl_items():
    rng, items = random.Random(0), []
    for part, n in BFCL_PARTS.items():
        rows = load_jsonl(fetch("bfcl", f"BFCL_v3_{part}.json"))
        answers = {} if part == "irrelevance" else {
            r["id"]: r["ground_truth"] for r in load_jsonl(fetch("bfcl", f"possible_answer/BFCL_v3_{part}.json"))}
        for r in rng.sample(rows, n):
            names = {f["name"].replace(".", "_"): f["name"] for f in r["function"]}
            tools = [{"type": "function", "function": {"name": f["name"].replace(".", "_"),
                                                       "description": f.get("description", ""),
                                                       "parameters": _bfcl_schema(f["parameters"])}} for f in r["function"]]
            msgs = r["question"][0]
            items.append({"id": f"bfcl-{r['id']}", "user_request": msgs[-1]["content"], "history": msgs[:-1],
                          "tools": tools, "ref": {"part": part, "names": names, "answer": answers.get(r["id"])}})
    return items


BUILDERS = {"ifeval": ifeval_items, "mmlu": mmlu_items, "gsm8k": gsm8k_items, "bfcl": bfcl_items}


# ------------------------------------------------------------------------------------------------ grading

def grade_ifeval(items, responses):
    strict, loose, inst_strict, inst_loose, per_item = [], [], [], [], {}
    for it in items:
        ref = it["ref"]
        inp = evaluation_lib.InputExample(key=ref["key"], instruction_id_list=ref["instruction_id_list"],
                                          prompt=ref["prompt"],
                                          kwargs=[{k: v for k, v in kw.items() if v is not None} for kw in ref["kwargs"]])
        p2r = {ref["prompt"]: responses.get(it["id"], {}).get("content", "")}
        s = evaluation_lib.test_instruction_following_strict(inp, p2r)
        lo = evaluation_lib.test_instruction_following_loose(inp, p2r)
        strict.append(float(s.follow_all_instructions))
        loose.append(float(lo.follow_all_instructions))
        inst_strict += [float(x) for x in s.follow_instruction_list]
        inst_loose += [float(x) for x in lo.follow_instruction_list]
        per_item[it["id"]] = s.follow_all_instructions
    return {"score": mean(strict), "prompt_strict": mean(strict), "prompt_loose": mean(loose),
            "instruction_strict": mean(inst_strict), "instruction_loose": mean(inst_loose),
            "ci95": bootstrap_ci(strict)}, per_item


def _mmlu_letter(text):
    hits = re.findall(r"answer is \(?\**([A-J])\b", text) or re.findall(r"[Aa]nswer:?\s*\**\(?([A-J])\b", text)
    return hits[-1] if hits else None


def _last_number(text):
    tail = re.split(r"final answer is", text, flags=re.I)[-1]
    nums = re.findall(r"-?\d[\d,]*\.?\d*", tail)
    if not nums:
        return None
    try:
        return float(nums[0 if len(tail) < len(text) else -1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def grade_simple(items, responses, check):
    per_item = {it["id"]: bool(check(it, responses.get(it["id"], {}).get("content", ""))) for it in items}
    vals = [float(v) for v in per_item.values()]
    return {"score": mean(vals), "ci95": bootstrap_ci(vals)}, per_item


def _norm(v):
    if isinstance(v, str):
        return re.sub(r"[ ,./\-_*^]", "", v).lower()
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def _call_matches(name, args, expected):
    """expected: {func_name: {param: [allowed values, "" meaning it may be omitted]}}."""
    (exp_name, params), = expected.items()
    if name != exp_name:
        return False
    for p, allowed in params.items():
        if p not in args:
            if "" not in allowed:
                return False
            continue
        if _norm(args[p]) not in [_norm(a) for a in allowed if a != ""]:
            return False
    return set(args) <= set(params)


def grade_bfcl(items, responses):
    per_item, by_part = {}, defaultdict(list)
    for it in items:
        ref, resp = it["ref"], responses.get(it["id"], {})
        calls = []
        for c in resp.get("tool_calls") or []:
            fn = c.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = None
            calls.append((ref["names"].get(fn.get("name"), fn.get("name")), args))
        if ref["part"] == "irrelevance":
            ok = not calls
        elif any(a is None or not isinstance(a, dict) for _, a in calls) or len(calls) != len(ref["answer"]):
            ok = False
        else:
            remaining = list(ref["answer"])
            ok = True
            for name, args in calls:
                hit = next((e for e in remaining if _call_matches(name, args, e)), None)
                if hit is None:
                    ok = False
                    break
                remaining.remove(hit)
        per_item[it["id"]] = ok
        by_part[ref["part"]].append(float(ok))
    vals = [float(v) for v in per_item.values()]
    return {"score": mean(vals), "ci95": bootstrap_ci(vals), "by_part": {p: mean(v) for p, v in by_part.items()}}, per_item


def grade(bench, items, responses):
    if bench == "ifeval":
        return grade_ifeval(items, responses)
    if bench == "mmlu":
        return grade_simple(items, responses, lambda it, t: _mmlu_letter(t) == it["ref"]["answer"])
    if bench == "gsm8k":
        return grade_simple(items, responses, lambda it, t: (n := _last_number(t)) is not None
                            and abs(n - float(it["ref"]["answer"].replace(",", ""))) < 1e-6)
    return grade_bfcl(items, responses)


# ------------------------------------------------------------------------------------------------ main

def ensure_nltk_data(root):
    nltk.data.path.insert(0, str(root))
    for pkg in ("punkt",):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            nltk.download(pkg, download_dir=str(root), quiet=True)


async def main_async(args):
    benches = [b.strip() for b in args.benches.split(",") if b.strip()]
    out_dir = Path(args.out_dir or Path(args.out_root) / args.label / f"general_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {os.environ.get(args.api_key_env, 'EMPTY')}"}
    summary = {"label": args.label, "seed": args.seed, "server": args.server_url, "data": DATA,
               "sampling": {"temperature": args.temperature, "top_p": args.top_p, "reasoning_effort": args.reasoning_effort,
                            "max_tokens": MAX_TOKENS, "system": None}, "timings": {}, "benches": {}}
    items = {b: BUILDERS[b]() for b in benches}
    if args.limit:
        items = {b: v[:: max(1, len(v) // args.limit)][: args.limit] for b, v in items.items()}
    async with httpx.AsyncClient(base_url=args.server_url.rstrip("/"), headers=headers, timeout=args.timeout,
                                 limits=httpx.Limits(max_connections=args.concurrency + 4)) as client:
        model = await resolve_model(client, args.model)
        summary["model"] = model
        for b in benches:
            bargs = copy.copy(args)
            bargs.max_tokens = MAX_TOKENS[b]
            print(f"[general {args.label} seed {args.seed}] {b} ({len(items[b])} prompts)", flush=True)
            summary["timings"][b] = await sample_config(bargs, client, model, "none", items[b], out_dir / f"responses_{b}.jsonl")
    ensure_nltk_data(Path(os.environ.get("GENUI_EVAL_DEPS", HERE.parent / ".deps")) / "nltk_data")
    for b in benches:
        resp = {r["item_id"]: r for r in load_jsonl(out_dir / f"responses_{b}.jsonl") if "error" not in r}
        res, per_item = grade(b, items[b], resp)
        res.update(n=len(items[b]), api_errors=len(items[b]) - sum(it["id"] in resp for it in items[b]),
                   finish_length=mean([float(r.get("finish_reason") == "length") for r in resp.values()]),
                   completion_tokens_mean=mean([r.get("completion_tokens") for r in resp.values()]))
        summary["benches"][b] = res
        (out_dir / f"graded_{b}.json").write_text(json.dumps(per_item))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({b: {k: v for k, v in r.items() if k != "ci95"} for b, r in summary["benches"].items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seed", type=int, required=True, help="sampling seed (the item sets are fixed)")
    ap.add_argument("--benches", default="ifeval,mmlu,gsm8k,bfcl")
    ap.add_argument("--server-url", default=os.environ.get("VLLM_SERVER_URL"))
    ap.add_argument("--api-key-env", default="VLLM_API_KEY")
    ap.add_argument("--model", default=os.environ.get("VLLM_MODEL"))
    ap.add_argument("--out-root", default=str(HERE.parent / "runs"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--limit", type=int, default=0, help="evenly spaced subset per bench (pilots only)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--extra-body", type=json.loads, default={})
    args = ap.parse_args()
    if not args.server_url:
        sys.exit("set VLLM_SERVER_URL (for example http://localhost:8000/v1) or pass --server-url")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
