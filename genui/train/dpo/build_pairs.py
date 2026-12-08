"""Pick the DPO pairs by the rules fixed in S4_TRAIN.md ("Rodada 2"), with the frozen validator and metrics only (no
LLM judge). Writes one spec per pair (chat up to the answer, chosen and rejected assistant turns, the rule that fired);
render_pairs.py turns the specs into prompt / chosen / rejected text.

  (a) correction: the 642's sample on a train row is an invalid UI, text for a UI target, or a UI for a text target
  (b) richness:   both valid UIs, right decision, the SFT target clearly richer (image, items shown, components)
  (c) rare:       teacher_v2 sample on a new scenario that uses the asked component x the 642's sample, if worse
  (d) anchor:     no trigger; the 642 is cut or far longer than the base on the same replay prompt

    python build_pairs.py --pool pool/items.jsonl --r642 S/pool642/seed20261208 --rbase S/poolbase/seed20261208 \
        [--rare-items rare/items.jsonl --rare-teacher S/rareteacher/seed20261208 --rare-642 S/rare642/seed20261208] \
        --out pairs/specs.jsonl
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
GENUI = HERE.parents[1]
sys.path[:0] = [str(GENUI / "eval"), str(GENUI / "eval" / "validator"), str(GENUI / "data"), str(GENUI / "train" / "probe")]
import run_eval  # noqa: E402
from ab_report import items_shown, records  # noqa: E402
from images import image_urls, uses_image  # noqa: E402
from metrics import component_fit, load_taxonomy  # noqa: E402
from openui_validator import validate_many  # noqa: E402
from run_probe import predicted_action  # noqa: E402
from sample_responses import build_messages  # noqa: E402

SEED = 20261208
MAX_PAIRS = 2500
RICH_SHARE = 0.40
ITEMS_GAIN, ITEMS_MIN_RECORDS = 0.25, 2
COMPONENTS_GAIN = 3
ANCHOR_RATIO, ANCHOR_MIN_EXTRA = 1.5, 400
TRIGGER = (GENUI / "prompt" / "trigger.txt").read_text().strip()


def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def responses(path):
    return {r["item_id"]: r for r in load(path) if "error" not in r} if Path(path).exists() else {}


def turn(resp):
    return {"role": "assistant", "content": resp.get("content") or "", "reasoning_content": (resp.get("reasoning") or "").strip()}


def spec(item, messages, chosen, rejected, rule, why, effort):
    return {"id": f"{rule}-{item['id']}", "item_id": item["id"], "rule": rule, "why": why, "family": item["family"],
            "kind": item["probe_kind"], "messages": messages, "tools": item.get("tools") or None,
            "reasoning_effort": effort, "chosen": chosen, "rejected": rejected}


def records_of(item):
    return sum(len(records(r["content"])) for r in item.get("tool_results") or [])


def richness(item, content, verdict, families, classes):
    context = [u for r in item.get("tool_results") or [] for u in image_urls(r["content"])]
    shown = items_shown(item, content)
    records = round(shown * n) if (shown is not None and (n := records_of(item))) else 0
    fam = {"expected_components": item["expected_slots"]}
    return {"has_image_data": bool(context), "uses_image": uses_image(verdict, context), "items_shown": shown,
            "records_shown": records, "components": len(set(verdict["components"])),
            "component_fit": component_fit(verdict, fam, classes)}


def richer(target, ours):
    """The criteria the target wins (image > items > components), or [] if it loses any of them."""
    wins, loses = [], False
    if target["has_image_data"]:
        wins += ["image"] if target["uses_image"] and not ours["uses_image"] else []
        loses |= ours["uses_image"] and not target["uses_image"]
    if target["items_shown"] is not None and ours["items_shown"] is not None:
        gain = target["items_shown"] - ours["items_shown"]
        more = target["records_shown"] - ours["records_shown"]
        wins += ["items"] if gain >= ITEMS_GAIN and more >= ITEMS_MIN_RECORDS else []
        loses |= -gain >= ITEMS_GAIN and -more >= ITEMS_MIN_RECORDS
    fit_t, fit_o = target["component_fit"], ours["component_fit"]
    fit_ok = fit_t is None or fit_o is None or fit_t >= fit_o
    wins += ["components"] if target["components"] - ours["components"] >= COMPONENTS_GAIN and fit_ok else []
    loses |= ours["components"] - target["components"] >= COMPONENTS_GAIN and (fit_t is None or fit_o is None or fit_o >= fit_t)
    return [] if loses else wins


def score(item, content, verdict, families, classes):
    return run_eval.score_item(verdict, item, {"content": content}, "trigger", families, classes)


def correction_and_richness(items, rows, r642, families, classes, counts):
    picked = {"a": [], "b": []}
    todo = [it for it in items if it["probe_kind"] != "replay" and it["id"] in r642]
    counts["a_b_sampled"] = len(todo)
    counts["a_b_missing_response"] = sum(it["probe_kind"] != "replay" and it["id"] not in r642 for it in items)
    ours = validate_many([r642[it["id"]].get("content") or "" for it in todo], bases=[it.get("base_program") for it in todo])
    for it, v in zip(todo, ours):
        resp, row = r642[it["id"]], rows[it["id"]]
        pred, want = predicted_action(resp, v), it["expected_action"]
        chosen = row["messages"][-1]
        messages = row["messages"][:-1]
        if pred == "tool":
            counts["a_skip_tool_call"] += 1
            continue
        why = ("invalid_ui" if want == "ui" and pred == "ui" and not v["valid"] else
               "text_for_ui" if want == "ui" and pred == "text" else
               "ui_for_text" if want == "text" and pred == "ui" else None)
        if why:
            counts[f"a_{why}{'_cut' if resp.get('finish_reason') == 'length' else ''}"] += 1
            picked["a"].append(spec(it, messages, chosen, turn(resp), "a", [why], it["reasoning_effort"]))
            continue
        if it["probe_kind"] != "ui" or want != "ui" or not v["valid"]:
            continue
        counts["b_candidates"] += 1
        target = chosen["content"]
        tv = validate_many([target])[0]
        if not tv["valid"]:
            counts["b_target_invalid"] += 1
            continue
        if score(it, target, tv, families, classes)["ui_score"] < score(it, resp["content"], v, families, classes)["ui_score"]:
            counts["b_target_lower_ui_score"] += 1
            continue
        wins = richer(richness(it, target, tv, families, classes), richness(it, resp["content"], v, families, classes))
        if wins:
            picked["b"].append(spec(it, messages, chosen, turn(resp), "b", wins, it["reasoning_effort"]))
    return picked


def anchors(items, rows, r642, rbase, counts):
    out = []
    for it in items:
        if it["probe_kind"] != "replay":
            continue
        ours, base = r642.get(it["id"]), rbase.get(it["id"])
        if not ours or not base:
            counts["d_missing_response"] += 1
            continue
        if base.get("finish_reason") != "stop" or base.get("tool_calls") or ours.get("tool_calls"):
            counts["d_skip_base_not_clean_or_tool"] += 1
            continue
        cut = ours.get("finish_reason") == "length"
        longer = (ours["completion_tokens"] >= ANCHOR_RATIO * base["completion_tokens"]
                  and ours["completion_tokens"] - base["completion_tokens"] >= ANCHOR_MIN_EXTRA)
        if cut or longer:
            out.append(spec(it, rows[it["id"]]["messages"][:-1], turn(base), turn(ours), "d",
                            ["cut" if cut else "longer"], it["reasoning_effort"]))
    counts["d_pairs_raw"] = len(out)
    return out


def rare(items, teacher, r642, families, classes, counts):
    out = []
    todo = [it for it in items if it["id"] in teacher and it["id"] in r642]
    counts["c_items_with_both_samples"] = len(todo)
    tv = validate_many([teacher[it["id"]].get("content") or "" for it in todo])
    ov = validate_many([r642[it["id"]].get("content") or "" for it in todo])
    for it, t, o in zip(todo, tv, ov):
        tresp, oresp = teacher[it["id"]], r642[it["id"]]
        tm = score(it, tresp["content"], t, families, classes)
        passed = predicted_action(tresp, t) == "ui" and t["valid"] and all(
            tm.get(k) is None or tm[k] >= lo for k, lo in (("fidelity", 0.95), ("coverage", 0.5),
                                                           ("component_fit", 0.5), ("url_fidelity", 1.0)))
        uses = it["component"] in t["components"]
        if not (passed and uses):
            counts["c_teacher_rejected" if not passed else "c_teacher_without_component"] += 1
            continue
        pred = predicted_action(oresp, o)
        messages = build_messages(it, TRIGGER)
        if pred != "ui":
            why = ["wrong_decision"]
        elif not o["valid"]:
            why = ["invalid_ui"]
        else:
            om = score(it, oresp["content"], o, families, classes)
            if tm["ui_score"] < om["ui_score"]:
                counts["c_teacher_lower_ui_score"] += 1
                continue
            why = richer(richness(it, tresp["content"], t, families, classes),
                         richness(it, oresp["content"], o, families, classes))
            if it["component"] not in o["components"]:
                why = why + ["no_component"]
        if not why:
            counts["c_no_difference"] += 1
            continue
        out.append(spec(it, messages, turn(tresp), turn(oresp), "c", why, it["reasoning_effort"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(HERE / "pool" / "items.jsonl"))
    ap.add_argument("--train", default=str(GENUI / "data" / "runs" / "sft_v1" / "train.jsonl"))
    ap.add_argument("--r642", required=True)
    ap.add_argument("--rbase", required=True)
    ap.add_argument("--rare-items")
    ap.add_argument("--rare-teacher")
    ap.add_argument("--rare-642")
    ap.add_argument("--out", default=str(HERE / "pairs" / "specs.jsonl"))
    args = ap.parse_args()
    families, classes = load_taxonomy()
    items = load(args.pool)
    rows = {r["id"]: r for r in load(args.train)}
    r642 = responses(Path(args.r642) / "responses_trigger.jsonl") | responses(Path(args.r642) / "responses_replay_none.jsonl")
    rbase = responses(Path(args.rbase) / "responses_replay_none.jsonl")
    counts = Counter()
    picked = correction_and_richness(items, rows, r642, families, classes, counts)
    picked["d"] = anchors(items, rows, r642, rbase, counts)
    picked["c"] = []
    if args.rare_items:
        picked["c"] = rare(load(args.rare_items), responses(Path(args.rare_teacher) / "responses_teacher_v2.jsonl"),
                           responses(Path(args.rare_642) / "responses_trigger.jsonl"), families, classes, counts)
    raw = {k: len(v) for k, v in picked.items()}
    rng = random.Random(SEED)
    # (b) at most RICH_SHARE of the total, by priority image > items > components, then a seeded draw
    others = len(picked["a"]) + len(picked["c"]) + len(picked["d"])
    cap_b = int(RICH_SHARE / (1 - RICH_SHARE) * min(others, MAX_PAIRS * (1 - RICH_SHARE)))
    order = {"image": 0, "items": 1, "components": 2}
    b = sorted(picked["b"], key=lambda s: (order[s["why"][0]], rng.random()))
    picked["b"] = b[:cap_b]
    # over MAX_PAIRS: cut (a), drawn evenly across families with the same seed
    room = MAX_PAIRS - len(picked["b"]) - len(picked["c"]) - len(picked["d"])
    if len(picked["a"]) > room:
        by_fam = {}
        for s in sorted(picked["a"], key=lambda s: rng.random()):
            by_fam.setdefault(s["family"], []).append(s)
        kept = []
        while len(kept) < room:
            for fam in sorted(by_fam):
                if by_fam[fam] and len(kept) < room:
                    kept.append(by_fam[fam].pop())
        picked["a"] = kept
    specs = [s for k in ("a", "b", "c", "d") for s in picked[k]]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in specs))
    stats = {"pairs": len(specs), "raw_by_rule": raw, "by_rule": Counter(s["rule"] for s in specs),
             "by_rule_why": Counter(f"{s['rule']}:{'+'.join(s['why'])}" for s in specs),
             "by_family": dict(sorted(Counter(s["family"] for s in specs).items())),
             "by_rule_family": dict(sorted(Counter(f"{s['rule']}:{s['family']}" for s in specs).items())),
             "counts": dict(sorted(counts.items())), "cap_b": cap_b, "seed": SEED}
    out.with_name("specs_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
