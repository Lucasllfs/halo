"""Assemble the SFT rows (v1) from scored samples: the student sees only the one-line trigger.

Row kinds: ui (final answer after tools or without tools), text (trigger on, plain text), toolcall (UI mode,
the model calls a tool), followup (second turn), replay (no trigger, base model's own answer).
Candidates come from three sampling rounds: S0 (runs/samples), S1 (runs/sampling_s1/out_full) and S2.5
(runs/rich_v2, real and enriched scenarios). One answer per scenario: among the ones that pass the filters, a ui row
takes the richest (richness_key) and a text row the shortest. A scenario S2.5 enriched changed its tool results, so its
ui row uses only the new version, and drops when that version has no passing answer.
The final assistant turn carries the teacher's own reasoning as reasoning_content; reasoning that cites the teacher's
prompt is replaced by the rewrite in --rewrites (rewrite_reasoning.py). Only normalization of targets: a bare OpenUI
program is wrapped in an ```openui-lang fence (inline mode format). Rows over --max-length tokens drop whole.
5% of scenario ids go to the validation split, every row of a scenario on the same side (checkpoint selection; never
the eval). Tool-call arguments and the tools column are stored as JSON text: Halo parses both before rendering, and a
float stored as a JSON number comes back from `datasets` with another last digit.

  .cache/tfvenv/bin/python assemble_sft.py --out runs/sft_v1     (needs transformers for the token counts)
"""

import argparse
import hashlib
import json
import pickle
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval" / "validator"))
from metrics import load_taxonomy, score  # noqa: E402
from openui_validator import validate_many  # noqa: E402

from ab_report import items_shown  # noqa: E402
from analyze_samples import LEAK_MARKERS, passes  # noqa: E402
from build_turns import first_turn_history  # noqa: E402
from cite import citations  # noqa: E402
from rewrite_reasoning import decision_of  # noqa: E402
from images import URL_RE, _walk, image_urls, uses_image  # noqa: E402
from reserved import reserved_topic  # noqa: E402

TRIGGER = (Path(__file__).resolve().parent.parent / "prompt" / "trigger.txt").read_text().strip()
FENCE_RE = re.compile(r"^[ \t]*```", re.M)
# self-correction left in a final answer (any mode): "wait, ...", "let me be precise", "hmm"
SELF_CORRECTION_RE = re.compile(r"\bwait\b(?:\s*[,—–:]|\s+-)|\blet me (?:re|be precise|double|correct)|\bhmm+\b|\brecheck", re.I)
VAL_SHARE = 0.05
REPLAY_SHARE = 0.20
FIRST_TURN_SAMPLES = {
    "S0": ("samples/full_prompt_low_flex.jsonl", "samples/teacher_v1_low_flex.jsonl", "samples/teacher_v1_retry1_low_flex.jsonl"),
    "S1": ("sampling_s1/out_full/teacher_v1_retry2_low_local.jsonl", "sampling_s1/out_full/teacher_v1_onepass_n4_low_local.jsonl"),
    "S2.5": ("rich_v2/full_out/full_teacher_v2_low.jsonl",),
}
REPLAY_FILES = {
    "S0": ("replay/prompts.jsonl", "replay/responses_high_flex.jsonl"),
    "S1": ("sampling_s1/replay_ext1.jsonl", "sampling_s1/out_full/replay_ext1_high_local.jsonl"),
}


def load(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def split_of(key):
    return "validation" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 1000 < VAL_SHARE * 1000 else "train"


def normalize(content, verdict):
    content = content.strip()
    if verdict["has_code"] and not verdict["fenced"]:
        return "```openui-lang\n" + content + "\n```"
    return content


def canonical_messages(msgs):
    """Tool-call arguments as the JSON text of an object (the OpenAI wire form, which Halo and vLLM both parse)."""
    out = []
    for m in msgs:
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                args = c["function"]["arguments"]
                obj = json.loads(args) if isinstance(args, str) else args
                assert isinstance(obj, dict), obj
                calls.append({**c, "function": {**c["function"], "arguments": json.dumps(obj, ensure_ascii=False)}})
            m = {**m, "tool_calls": calls}
        out.append(m)
    return out


def richness_key(c):
    """Among passing ui answers: uses an image when the data has one, then shows more of the result (share of records,
    then required facts), then more distinct components, then ui_score; ties go to reasoning that needs no rewrite
    and to the shorter answer."""
    m, v = c["metrics"], c["verdict"]
    return (bool(c["image_urls"]) and uses_image(v, c["image_urls"]), c["items_shown"] or 0.0, m.get("coverage") or 0.0,
            len(set(v["components"])), m["ui_score"], not citations(c["reasoning"]), -c["completion_tokens"])


def text_key(c):
    m = c["metrics"]
    return (m["ui_score"], m["strict_valid"], not citations(c["reasoning"]), -c["completion_tokens"])


def first_turn_candidates(rounds, scen, stats):
    """Every first-turn answer of the three rounds that passes the filters, grouped by scenario id."""
    out = defaultdict(list)
    for stage, answers in rounds.items():
        for s, v, m in answers:
            sc = scen[s["scenario_id"]]
            stats[f"candidates_{stage}"] += 1
            if (not passes(m, sc) or s.get("finish_reason") != "stop" or s.get("tool_calls")
                    or SELF_CORRECTION_RE.search(s["content"]) or not (s.get("reasoning") or "").strip()):
                continue
            stats[f"passing_{stage}"] += 1
            context = [u for r in sc.get("tool_results") or [] for u in image_urls(r["content"])]
            out[s["scenario_id"]].append({
                "stage": stage, "content": s["content"], "reasoning": s["reasoning"], "system": s["system"],
                "sample_idx": s["sample_idx"], "reasoning_effort": s["reasoning_effort"],
                "completion_tokens": s["completion_tokens"], "metrics": m, "verdict": v, "image_urls": context,
                "items_shown": items_shown(sc, s["content"]) if v["has_code"] else None})
    return out


_TAXONOMY = None


def _score_one(job):
    verdict, scenario = job
    global _TAXONOMY
    _TAXONOMY = _TAXONOMY or load_taxonomy()
    families, classes = _TAXONOMY
    return score(verdict, scenario, families[scenario["family"]], classes)


def scored_round(runs, files, scen, cache_dir):
    """(sample, verdict, metrics) of every answer of a round, scored once with the ruler in genui/eval and cached:
    numeric fidelity takes tens of milliseconds an answer, so the work is spread over processes."""
    samples = [s for f in files for s in load(runs / f)]
    samples = [s for s in samples if "error" not in s and s["scenario_id"] in scen]
    digest = hashlib.sha1((Path(__file__).resolve().parent.parent / "eval" / "metrics.py").read_bytes())
    for s in samples:
        digest.update((s["scenario_id"] + "\0" + s["content"]).encode())
    cache = cache_dir / f"{digest.hexdigest()[:16]}.pkl"
    if cache.exists():
        verdicts, metrics = pickle.loads(cache.read_bytes())
    else:
        verdicts = validate_many([s["content"] for s in samples], timeout=3600)
        with ProcessPoolExecutor() as pool:
            metrics = list(pool.map(_score_one, [(v, scen[s["scenario_id"]]) for s, v in zip(samples, verdicts)], chunksize=64))
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps((verdicts, metrics)))
    for s, v, m in zip(samples, verdicts, metrics):
        m = {**m, "leak": v["has_code"] and any(k in s["content"].lower() for k in LEAK_MARKERS)}
        yield s, v, m


def urls_of(value):
    """Every URL in the strings of a JSON value."""
    return {u.rstrip(".,;:\\") for _, text in _walk(value) for u in URL_RE.findall(text)}


def rejected_by_scenario(rounds, scen, passing_ids):
    """One failing answer per scenario and sampling round, for the preference pairs (the chosen one is the SFT
    target): the lowest ui_score of that round."""
    out = {}
    for stage, answers in rounds.items():
        for s, v, m in answers:
            if (s["scenario_id"] not in passing_ids or not s["content"].strip() or s.get("finish_reason") != "stop"
                    or s.get("tool_calls") or passes(m, scen[s["scenario_id"]])):
                continue
            key = (s["scenario_id"], stage)
            if not (s.get("reasoning") or "").strip():
                continue
            if key not in out or m["ui_score"] < out[key]["ui_score"]:
                out[key] = {"content": normalize(s["content"], v), "ui_score": m["ui_score"], "reasoning": s["reasoning"]}
    return out


def row_of(kind, rid, scenario_id, family, language, stage, teacher_system, effort, messages, tools, reasoning, **extra):
    return {"id": rid, "kind": kind, "scenario_id": scenario_id, "family": family, "language": language,
            "split": split_of(scenario_id), "source_stage": stage, "teacher_system": teacher_system,
            "reasoning_effort": effort, "messages": messages, "tools": tools, "reasoning": reasoning, **extra}


def finalize(row, rewrites):
    """The stored form: reasoning on the final assistant turn (rewritten where it cited the teacher's prompt), tool
    arguments and tools as JSON text."""
    reasoning = row["reasoning"].strip()
    rewritten = rewrites.get(hashlib.sha1(reasoning.encode()).hexdigest())
    if rewritten:
        reasoning = rewritten["rewritten"]
    msgs = canonical_messages(row["messages"])
    msgs[-1] = {**msgs[-1], "reasoning_content": reasoning}
    out = {k: v for k, v in row.items() if k != "reasoning"}
    out.update(messages=msgs, tools=json.dumps(row["tools"] or [], ensure_ascii=False), reasoning_rewritten=bool(rewritten))
    return out


def tool_call_ok(sample, sc):
    calls = sample.get("tool_calls") or []
    if not calls or (sample.get("content") or "").strip():
        return False, []
    params = {t["function"]["name"]: t["function"].get("parameters") or {} for t in sc["tools"]}
    clean = []
    for c in calls:
        fn = c.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            return False, []
        p = params.get(fn.get("name"))
        if p is None or not isinstance(args, dict):
            return False, []
        if any(r not in args for r in p.get("required") or []):
            return False, []
        if p.get("properties") and not set(args) <= set(p["properties"]):
            return False, []
        clean.append({"id": c.get("id") or f"call_{len(clean) + 1}", "type": "function",
                      "function": {"name": fn["name"], "arguments": args}})
    return True, clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/sft_v1")
    ap.add_argument("--rewrites", default="runs/sft_v1/reasoning_rewrites.jsonl")
    ap.add_argument("--eval-real", default="../eval/real/items.jsonl")
    ap.add_argument("--exclude", default="results/sft_v1/excluded_scenarios.json",
                    help="JSON list of scenario ids to leave out (flagged by the contamination reports)")
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--pairs", default="runs/pairs_v1.jsonl")
    args = ap.parse_args()
    from render import load_tokenizer, token_ids, render_text  # transformers only where rows are measured

    runs = Path(args.runs)
    base = {s["id"]: s for s in load(runs / "clean" / "scenarios.jsonl")}
    rich = {s["id"]: s for s in load(runs / "rich_v2" / "full_inputs" / "full.jsonl")}
    enriched_bases = {s["base_id"] for s in load(runs / "rich_v2" / "enriched.jsonl")}
    scen = {**base, **rich}
    stats = Counter()
    rows = []

    # ui + text turns: one answer per scenario, scored here so the selection is reproducible
    rounds = {stage: list(scored_round(runs, files, scen, runs / "score_cache"))
              for stage, files in FIRST_TURN_SAMPLES.items()}
    candidates = first_turn_candidates(rounds, scen, stats)
    chosen = {}
    for sid, sc in scen.items():
        base_id = sc.get("base_id") or sid
        kind = "text" if sc["group"] == "text" else "ui"
        if kind == "ui" and sid in enriched_bases:
            stats["ui_replaced_by_enriched"] += 1
            continue
        if not candidates.get(sid):
            stats[f"no_passing_{kind}"] += 1
            continue
        c = max(candidates[sid], key=text_key if kind == "text" else richness_key)
        chosen[sid] = c
        hist = first_turn_history(sc, normalize(c["content"], c["verdict"]))
        rows.append(row_of(kind, f"{kind}-{sid}", base_id, sc["family"], sc["language"], c["stage"], c["system"],
                           c["reasoning_effort"], [{"role": "system", "content": TRIGGER}] + hist, sc["tools"],
                           c["reasoning"], has_image_data=bool(c["image_urls"]),
                           uses_image=bool(c["image_urls"]) and uses_image(c["verdict"], c["image_urls"]),
                           real_data=sc.get("source") == "firecrawl", enriched="base_id" in sc))
    stats["enriched_without_any_answer"] = sum(f"{b}-rich" not in chosen for b in enriched_bases)

    # tool-call turns in UI mode (S0)
    for s in load(runs / "turns" / "toolcall_low_flex.jsonl"):
        sc = base.get(s["scenario_id"].removeprefix("tc-"))
        if "error" in s or sc is None:
            continue
        ok, calls = tool_call_ok(s, sc)
        stats["toolcall_seen"] += 1
        if not ok or not (s.get("reasoning") or "").strip():
            continue
        msgs = [{"role": "system", "content": TRIGGER}, {"role": "user", "content": sc["user_request"]},
                {"role": "assistant", "content": "", "tool_calls": calls}]
        rows.append(row_of("toolcall", f"toolcall-{sc['id']}", sc["id"], sc["family"], sc["language"], "S0", s["system"],
                           s["reasoning_effort"], msgs, sc["tools"], s["reasoning"]))

    # follow-up turns (S0)
    fu_items = {r["id"]: r for r in load(runs / "turns" / "followup.jsonl")}
    fu_samples = [s for s in load(runs / "turns" / "followup_low_flex.jsonl") if "error" not in s and s["scenario_id"] in fu_items]
    fu_verdicts = validate_many([s["content"] for s in fu_samples],
                                bases=[fu_items[s["scenario_id"]]["base_program"] if fu_items[s["scenario_id"]]["expected_mode"] == "ui_patch" else None
                                       for s in fu_samples])
    for s, v in zip(fu_samples, fu_verdicts):
        item = fu_items[s["scenario_id"]]
        stats["followup_seen"] += 1
        mode = item["expected_mode"]
        if s.get("finish_reason") != "stop" or SELF_CORRECTION_RE.search(s["content"]) or not (s.get("reasoning") or "").strip():
            continue
        if s.get("tool_calls"):
            ok = False  # a turn that needs fresh data: left for a later multi-step builder
        elif mode == "text":
            ok = not v["has_code"] and bool(s["content"].strip())
        elif item["followup_type"] == "click":
            ok = v["valid"] if v["has_code"] else bool(s["content"].strip())  # a click may be answered in a sentence
        else:
            ok = v["has_code"] and v["valid"]
        if not ok:
            continue
        msgs = [{"role": "system", "content": TRIGGER}] + item["history"] + [
            {"role": "user", "content": item["user_request"]}, {"role": "assistant", "content": normalize(s["content"], v)}]
        rows.append(row_of("followup", item["id"], item["first_turn_id"], item["family"], item["language"], "S0", s["system"],
                           s["reasoning_effort"], msgs, item["tools"], s["reasoning"], followup_type=item["followup_type"]))

    # replay without trigger (S0 + S1): a reply cut by length (reasoning or content) or empty drops
    replay_seen = set()
    for stage, (prompts, responses) in REPLAY_FILES.items():
        replay_items = {r["id"]: r for r in load(runs / prompts)}
        for s in load(runs / responses):
            item = replay_items.get(s["scenario_id"])
            if item is None or s["scenario_id"] in replay_seen:
                continue
            replay_seen.add(s["scenario_id"])
            stats[f"replay_seen_{stage}"] += 1
            if "error" in s or s.get("finish_reason") not in ("stop", "tool_calls") or not (s.get("reasoning") or "").strip():
                stats["replay_dropped_cut_or_no_reasoning"] += 1
                continue
            msgs = ([{"role": "system", "content": item["system"]}] if item["system"] else []) + item["history"] + [
                {"role": "user", "content": item["user_request"]}]
            content = (s.get("content") or "").strip()
            if item.get("stop_before_tools"):
                ok, calls = tool_call_ok(s, item)
                if ok:
                    msgs.append({"role": "assistant", "content": "", "tool_calls": calls})
                elif content and not s.get("tool_calls"):
                    msgs.append({"role": "assistant", "content": content})
                else:
                    stats["replay_dropped_empty_or_bad_call"] += 1
                    continue
            else:
                if not content or FENCE_RE.search(content) and "openui" in content:
                    stats["replay_dropped_empty_or_openui"] += 1
                    continue
                msgs.append({"role": "assistant", "content": content})
            source = item["source"]
            scenario_id = source.removeprefix("scenario:") if source.startswith("scenario:") else item["id"]
            rows.append(row_of("replay", item["id"], scenario_id, item["family"], "en", stage, "none",
                               s["reasoning_effort"], msgs, item["tools"], s["reasoning"], source=source))

    # eval-only things stay out of every row, replay included; so does any URL of the real eval items
    real_urls = set().union(*(urls_of(json.loads(l)) for l in Path(args.eval_real).read_text().splitlines() if l.strip()))
    excluded = set(json.loads(Path(args.exclude).read_text())) if Path(args.exclude).exists() else set()
    dropped = defaultdict(list)
    kept, seen_messages = [], set()
    for r in rows:
        why = reserved_topic(r["messages"], r["tools"])
        blob = json.dumps(r["messages"], ensure_ascii=False)
        digest = hashlib.sha1(blob.encode()).hexdigest()
        if why:
            dropped["reserved_" + why].append(r["id"])
        elif real_urls & urls_of(r["messages"]):
            dropped["url_of_a_real_eval_item"].append(r["id"])
        elif digest in seen_messages:
            dropped["duplicate"].append(r["id"])
        elif r["scenario_id"] in excluded:
            dropped["flagged_by_contamination_report"].append(r["id"])
        else:
            seen_messages.add(digest)
            kept.append(r)

    # whole rows over the length limit drop (never cut)
    rewrites = {r["key"]: r for r in load(args.rewrites)}
    tok = load_tokenizer()
    final, too_long = [], Counter()
    for r in kept:
        row = finalize(r, rewrites)
        row["tokens"] = len(token_ids(tok, row))
        if row["tokens"] > args.max_length:
            too_long[row["kind"]] += 1
            dropped["over_max_length"].append(r["id"])
        else:
            final.append(row)
    stats["over_max_length"] = sum(too_long.values())

    # replay is ~20% of the total: every native tool call stays, the rest is drawn with a seed
    others = [r for r in final if r["kind"] != "replay"]
    replay = sorted((r for r in final if r["kind"] == "replay"), key=lambda r: r["id"])
    target = round(len(others) * REPLAY_SHARE / (1 - REPLAY_SHARE))
    calls = [r for r in replay if r["messages"][-1].get("tool_calls")]
    plain = [r for r in replay if not r["messages"][-1].get("tool_calls")]
    drawn = calls + random.Random(args.seed).sample(plain, min(len(plain), max(0, target - len(calls))))
    stats.update(replay_available=len(replay), replay_native_tool_calls=len(calls), replay_target=target, replay_kept=len(drawn))
    final = others + sorted(drawn, key=lambda r: r["id"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    by_split = defaultdict(list)
    for r in final:
        by_split[r["split"]].append(r)
    # Every row carries every column, empty of its type where a kind has none: loaders infer the schema from the
    # first rows, and a column that starts all-null is typed null.
    empty = {}
    for r in final:
        for k, v in r.items():
            empty.setdefault(k, type(v)())
    for split, items in by_split.items():
        items.sort(key=lambda r: r["id"])
        random.Random(args.seed).shuffle(items)  # loaders infer the schema from the first rows: mix the kinds
        with open(out / f"{split}.jsonl", "w") as fh:
            for r in items:
                fh.write(json.dumps({k: r.get(k, e) for k, e in empty.items()}, ensure_ascii=False) + "\n")

    # preference pairs for a possible DPO round: the SFT target x a failing answer of the same system, rendered as text
    pair_rows = [r for r in final if r["kind"] in ("ui", "text")]
    ids = {r["id"].split("-", 1)[1]: r for r in pair_rows}
    rejected = rejected_by_scenario(rounds, scen, set(ids))
    pairs = 0
    pair_reasoning = out / "pairs_reasoning.jsonl"  # the rejected answers' notes, for rewrite_reasoning.py --extra
    with open(args.pairs, "w") as fh, open(pair_reasoning, "w") as notes:
        for sid, r in sorted(ids.items()):
            bad = rejected.get((sid, r["source_stage"]))
            if bad is None:
                continue
            notes.write(json.dumps({"reasoning": bad["reasoning"].strip(), "user": r["messages"][-2]["content"]
                                    if r["messages"][-2]["role"] == "user" else r["messages"][1]["content"],
                                    "decision": decision_of({"content": bad["content"]})}, ensure_ascii=False) + "\n")
            fh.write(json.dumps({"id": r["id"], "split": r["split"], "family": r["family"], "kind": r["kind"],
                                 **render_pair(tok, render_text, r, bad, rewrites),
                                 "rejected_ui_score": bad["ui_score"], "source_stage": r["source_stage"],
                                 "reasoning_effort": r["reasoning_effort"]}, ensure_ascii=False) + "\n")
            pairs += 1

    tokens = [r["tokens"] for r in final]
    ui = [r for r in final if r["kind"] == "ui"]
    with_image = [r for r in ui if r["has_image_data"]]
    report = {
        "rows": len(final), "by_split": {k: len(v) for k, v in by_split.items()},
        "by_kind": dict(Counter(r["kind"] for r in final)),
        "by_stage": dict(Counter(r["source_stage"] for r in final)),
        "by_kind_stage": dict(sorted(Counter(f"{r['kind']}|{r['source_stage']}" for r in final).items())),
        "by_family": dict(sorted(Counter(r["family"] for r in final).items())),
        "ui_by_family": dict(sorted(Counter(r["family"] for r in ui).items())),
        "by_language": dict(Counter(r["language"] for r in final)),
        "ui_real_data": sum(r["real_data"] for r in ui), "ui_enriched": sum(r["enriched"] for r in ui),
        "ui_with_image_data": len(with_image), "ui_using_image_when_data_has": sum(r["uses_image"] for r in with_image),
        "reasoning_rewritten": dict(Counter(r["kind"] for r in final if r["reasoning_rewritten"])),
        "reasoning_still_citing": sum(bool(citations(r["messages"][-1]["reasoning_content"]))
                                      for r in final if r["kind"] != "replay"),
        "tokens_total": sum(tokens), "tokens_total_by_split": {k: sum(r["tokens"] for r in v) for k, v in by_split.items()},
        "tokens_by_kind": {k: sum(r["tokens"] for r in final if r["kind"] == k) for k in sorted({r["kind"] for r in final})},
        "tokens_max": max(tokens), "tokens_median": sorted(tokens)[len(tokens) // 2],
        "over_max_length_by_kind": dict(too_long),
        "over_max_length_share": round(stats["over_max_length"] / max(1, len(kept)), 5),
        "dropped": {k: len(v) for k, v in sorted(dropped.items())}, "counters": dict(stats), "pairs": pairs,
        "trigger": TRIGGER}
    (out / "stats.json").write_text(json.dumps(report, indent=1))
    (out / "dropped_ids.json").write_text(json.dumps(dropped, indent=1))
    print(json.dumps(report, indent=1))


def render_pair(tok, render_text, row, rejected, rewrites):
    """prompt / chosen / rejected as strings: the preference script renders a prompt with tool turns wrongly (S1)."""
    chosen = row["messages"][-1]
    prompt_messages = row["messages"][:-1]
    prompt = render_text(tok, {**row, "messages": prompt_messages}, add_generation_prompt=True)
    full = render_text(tok, row)
    reasoning = rejected["reasoning"].strip()
    reasoning = rewrites.get(hashlib.sha1(reasoning.encode()).hexdigest(), {}).get("rewritten", reasoning)
    other = render_text(tok, {**row, "messages": prompt_messages + [
        {"role": "assistant", "content": rejected["content"], "reasoning_content": reasoning}]})
    assert chosen["role"] == "assistant" and full.startswith(prompt) and other.startswith(prompt)
    return {"prompt": prompt, "chosen": full[len(prompt):], "rejected": other[len(prompt):]}


if __name__ == "__main__":
    main()
