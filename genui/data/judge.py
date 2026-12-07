"""Visual-quality judge: rank, by the written rubric, answers that already passed the data filters. It only
orders approved candidates; it never approves a rejected one. Its agreement with a person's choices is
measured before it is used.

  python judge.py cases --scenarios s.jsonl --scored scored.jsonl --n 50 --out runs/rich_v2/judge/cases.json
  python judge.py rank --scenarios s.jsonl --scored scored.jsonl --out runs/rich_v2/judge/ranking.jsonl --cap-usd 25
  python judge.py agreement --ranking runs/rich_v2/judge/ranking.jsonl --choices runs/rich_v2/judge/choices.json
"""

import argparse
import asyncio
import json
import random
from collections import defaultdict
from pathlib import Path

from baseten import Baseten, CapReached, parse_json

MODEL = "moonshotai/Kimi-K3"
RUBRIC = Path(__file__).resolve().parent.parent / "prompt" / "judge_rubric.txt"


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []


def approved(scored_paths):
    """{scenario_id: passing samples, one per distinct answer} for scenarios with at least two."""
    groups = defaultdict(dict)
    for path in scored_paths:
        for r in load_jsonl(path):
            if r["pass"]:
                key = r.get("key") or f"{Path(path).stem}|{r.get('sample_idx', r.get('variant'))}"
                groups[r["scenario_id"]].setdefault(r["content"], {**r, "key": key})
    return {sid: list(v.values()) for sid, v in groups.items() if len(v) > 1}


def shuffled(scenario_id, candidates):
    order = sorted(candidates, key=lambda c: c["key"])
    random.Random(scenario_id).shuffle(order)
    return order


def cases(args):
    scenarios = {s["id"]: s for s in load_jsonl(args.scenarios)}
    groups = approved(args.scored)
    ids = sorted(i for i in groups if i in scenarios)
    random.Random(args.seed).shuffle(ids)
    items = [{"id": sid, "family": scenarios[sid]["family"], "language": scenarios[sid]["language"], "source": "",
              "user_request": scenarios[sid]["user_request"], "tool_calls": scenarios[sid].get("tool_calls") or [],
              "tool_results": scenarios[sid].get("tool_results") or [],
              "candidates": [{"key": c["key"], "label": "", "content": c["content"], "notes": ""}
                             for c in shuffled(sid, groups[sid])]} for sid in ids[: args.n]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"title": "Qual é a melhor?", "mode": "best", "blind": True, "items": items},
                                         ensure_ascii=False))
    print(json.dumps({"cases": len(items)}))


async def judge_one(api, args, scenario, candidates, out):
    order = shuffled(scenario["id"], candidates)
    data = [r["content"] for r in scenario.get("tool_results") or []]
    answers = "\n\n".join(f"=== Answer {i} ===\n{c['content']}" for i, c in enumerate(order, 1))
    user = (f"Request: {scenario['user_request']}\n\nData the tools returned: "
            f"{json.dumps(data, ensure_ascii=False)[:12000]}\n\n{answers}")
    for _ in range(2):
        try:
            message, _usage = await api.chat(args.model, [{"role": "system", "content": RUBRIC.read_text()},
                                                          {"role": "user", "content": user}], tag="judge",
                                             temperature=0.0, max_tokens=4000, reasoning_effort="low")
            ranking = [int(x) for x in parse_json(message.get("content"))["ranking"]]
        except CapReached:
            return
        except (ValueError, KeyError, TypeError, RuntimeError):
            continue
        if sorted(ranking) == list(range(1, len(order) + 1)):
            out.write(json.dumps({"scenario_id": scenario["id"], "model": args.model,
                                  "ranking": [order[i - 1]["key"] for i in ranking]}) + "\n")
            out.flush()
            return


async def rank_async(args):
    scenarios = {s["id"]: s for s in load_jsonl(args.scenarios)}
    groups = approved(args.scored)
    done = {r["scenario_id"] for r in load_jsonl(args.out)}
    wanted = set(args.only_ids and [i["id"] for i in json.loads(Path(args.only_ids).read_text())["items"]] or groups)
    todo = [sid for sid in groups if sid in scenarios and sid in wanted and sid not in done]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    async with Baseten("judge", args.cap_usd, concurrency=12) as api:
        with open(args.out, "a") as out:
            await asyncio.gather(*(judge_one(api, args, scenarios[s], groups[s], out) for s in todo))
        print(json.dumps({"requested": len(todo), "ranked_total": len(load_jsonl(args.out)),
                          "usd_judge_total": round(api.spent, 4)}))


def agreement(args):
    """Share of cases where the judge's first answer is one the person picked. Only cases where the person picked
    some of the ranked answers and not all of them can tell a judge apart from chance."""
    ranking = {r["scenario_id"]: r["ranking"] for r in load_jsonl(args.ranking)}
    picked = {k: [x for x in v if x in ranking[k]]
              for k, v in json.loads(Path(args.choices).read_text()).items() if k in ranking}
    picked = {k: v for k, v in picked.items() if 0 < len(v) < len(ranking[k])}
    if not picked:
        raise SystemExit("no case has both a choice and a ranking")
    top = sum(ranking[k][0] in v for k, v in picked.items())
    chance = sum(len(v) / len(ranking[k]) for k, v in picked.items()) / len(picked)
    print(json.dumps({"cases": len(picked), "judge_top_is_person_pick": top,
                      "agreement": round(top / len(picked), 4), "chance": round(chance, 4)}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("cases", "rank"):
        p = sub.add_parser(name)
        p.add_argument("--scenarios", required=True)
        p.add_argument("--scored", nargs="+", required=True)
        p.add_argument("--out", required=True)
        if name == "cases":
            p.add_argument("--n", type=int, default=50)
            p.add_argument("--seed", type=int, default=0)
        else:
            p.add_argument("--only-ids", help="a cases.json: rank only its scenarios")
            p.add_argument("--model", default=MODEL)
            p.add_argument("--cap-usd", type=float, default=25.0)
    p = sub.add_parser("agreement")
    p.add_argument("--ranking", required=True)
    p.add_argument("--choices", required=True)
    args = ap.parse_args()
    if args.command == "rank":
        asyncio.run(rank_async(args))
    else:
        {"cases": cases, "agreement": agreement}[args.command](args)


if __name__ == "__main__":
    main()
