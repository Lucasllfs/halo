"""Design examples for the teacher prompt: pick varied training scenarios, have open models on Baseten write
three UIs for each, check them with the frozen parser and the data filters, and lay them out for a human to pick.

  python design_examples.py select --real runs/rich_v2/real_train_partial.jsonl --out runs/rich_v2/design/scenarios.jsonl
  python design_examples.py generate --model deepseek-ai/DeepSeek-V4-Pro-0813 --scenarios ... --out ... --cap-usd 8
  python design_examples.py review --scenarios ... --samples ... --out runs/rich_v2/design/compare.json
"""

import argparse
import asyncio
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from analyze_samples import LEAK_MARKERS, passes
from baseten import Baseten, CapReached
from images import image_urls, uses_image
from sample_responses import build_messages

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval" / "validator"))
from metrics import load_taxonomy, score  # noqa: E402
from openui_validator import validate_many  # noqa: E402

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompt"
# a strong model writes "actually" in ordinary prose; the training filter keeps the marker
DESIGN_LEAK_MARKERS = tuple(m for m in LEAK_MARKERS if m != "actually ")
STYLE_RULES = PROMPT_DIR / "design_rules.txt"
# scenarios per family; the reserved eval families are not listed
QUOTA = {
    "real": {"web_search": 5, "news_feed": 6, "product_search": 6, "hotel_search": 5, "local_places": 5},
    "enriched": {"weather_forecast": 3, "stock_market": 3, "flight_search": 3, "calendar_agenda": 2, "expense_tracker": 2,
                 "database_query": 2, "fitness_health": 2, "currency_crypto": 1, "project_tasks": 1, "inbox_messages": 1},
    "no_tool": {"comparison": 3, "how_to_guide": 2, "travel_itinerary": 2, "info_collection_form": 3,
                "planning_calculator": 2, "user_data_viz": 2, "concept_explainer": 1, "text_summary": 1},
}
MAX_DATA_CHARS = 6000  # short data keeps each few-shot example small
DIRECTIONS = {
    "a": "",
    "b": "\n\nFor this answer lead with what can be seen at a glance: image cards, carousels or galleries when the data "
         "has images, metric cards or charts when it has numbers.",
    "c": "\n\nFor this answer use a different structure from the most obvious one (for example tabs or sections, an "
         "overview before the detail, steps, or follow-up suggestions), adding nothing the data does not support.",
}


# a family whose defining behaviour a strong model tends to skip
FAMILY_DIRECTION = {"info_collection_form": "\n\nThis request leaves preferences open: collect them with a compact Form "
                                            "with a submit button instead of recommending now."}


# without this, a strong model given no tool list writes more tool calls as text
TOOLS_DONE = ("\n\nThe tools have already run and no further tool calls are possible: answer now, from these results only.")


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []


def system_prompt():
    return (PROMPT_DIR / "teacher_prompt_v1.txt").read_text().strip() + "\n\n" + STYLE_RULES.read_text().strip()


def has_images(sc):
    return any(image_urls(r["content"]) for r in sc.get("tool_results") or [])


def data_chars(sc):
    return len(json.dumps(sc.get("tool_results") or sc["user_request"], ensure_ascii=False))


def select(args):
    rng = random.Random(args.seed)
    pools = {"real": load_jsonl(args.real), "enriched": load_jsonl(args.enriched),
             "no_tool": [s for s in load_jsonl(args.clean) if s["group"] == "no_tool" and s.get("expected_mode") == "ui"]}
    chosen = []
    for source, quota in QUOTA.items():
        for family, n in quota.items():
            pool = [s for s in pools[source] if s["family"] == family and data_chars(s) <= MAX_DATA_CHARS
                    and not s.get("edge_case")]
            rng.shuffle(pool)
            pool.sort(key=lambda s: not has_images(s))  # image cases first, shuffled within
            picked = pool[:n]
            portuguese = [s for s in pool[n:] if s["language"] == "pt"]
            if n >= 3 and portuguese and not any(s["language"] == "pt" for s in picked):
                picked[-1] = portuguese[0]
            chosen += [{**s, "design_source": source} for s in picked]
            if len(picked) < n:
                print(f"{source}/{family}: only {len(picked)} of {n}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in chosen))
    print(json.dumps({"scenarios": len(chosen), "with_images": sum(map(has_images, chosen)),
                      "languages": Counter(s["language"] for s in chosen)}))


async def one(api, args, sc, variant, system, out):
    try:
        direction = DIRECTIONS[variant] + FAMILY_DIRECTION.get(sc["family"], "") + (TOOLS_DONE if sc.get("tool_calls") else "")
        message, usage = await api.chat(args.model, build_messages(sc, system + direction), tag=f"design:{variant}",
                                        temperature=0.7, max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort)
    except CapReached:
        return
    except RuntimeError as exc:
        print(f"{sc['id']} {variant}: {str(exc)[:200]}", flush=True)
        return
    details = usage.get("completion_tokens_details") or {}
    out.write(json.dumps({"scenario_id": sc["id"], "variant": variant, "model": args.model,
                          "finish_reason": message["finish_reason"], "content": message.get("content") or "",
                          "completion_tokens": usage["completion_tokens"],
                          "reasoning_tokens": details.get("reasoning_tokens") or 0}, ensure_ascii=False) + "\n")
    out.flush()


async def generate_async(args):
    scenarios = load_jsonl(args.scenarios)
    if args.limit:
        scenarios = scenarios[:args.limit]
    done = {(r["scenario_id"], r["variant"], r["model"]) for r in load_jsonl(args.out)}
    todo = [(s, v) for s in scenarios for v in args.variants if (s["id"], v, args.model) not in done]
    system = system_prompt()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    async with Baseten("design", args.cap_usd, concurrency=args.concurrency) as api:
        with open(args.out, "a") as out:
            await asyncio.gather(*(one(api, args, s, v, system, out) for s, v in todo))
        print(json.dumps({"model": args.model, "requested": len(todo), "usd_design_total": round(api.spent, 4)}))


def checked(scenarios, samples):
    """Each sample with its verdict, metrics, pass flag and richness measures."""
    families, classes = load_taxonomy()
    verdicts = validate_many([s["content"] for s in samples])
    rows = []
    for sample, verdict in zip(samples, verdicts):
        sc = scenarios[sample["scenario_id"]]
        metrics = score(verdict, sc, families[sc["family"]], classes)
        metrics["leak"] = any(k in sample["content"].lower() for k in DESIGN_LEAK_MARKERS) and verdict["has_code"]
        context = [u for r in sc.get("tool_results") or [] for u in image_urls(r["content"])]
        rows.append({**sample, "pass": passes(metrics, sc), "metrics": metrics, "errors": verdict["errors"][:5],
                     "components": sorted(set(verdict["components"])), "has_image_data": bool(context),
                     "uses_image": uses_image(verdict, context)})
    return rows


def review(args):
    scenarios = {s["id"]: s for s in load_jsonl(args.scenarios)}
    samples = [r for path in args.samples for r in load_jsonl(path) if r["scenario_id"] in scenarios]
    rows = checked(scenarios, samples)
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    for model, group in by_model.items():
        with_data = [r for r in group if r["has_image_data"]]
        print(json.dumps({
            "model": model, "n": len(group), "pass": sum(r["pass"] for r in group),
            "mean_components": round(sum(len(r["components"]) for r in group) / len(group), 1),
            "uses_image_when_data_has": f"{sum(r['uses_image'] for r in with_data)}/{len(with_data)}",
            "mean_completion_tokens": round(sum(r["completion_tokens"] for r in group) / len(group)),
            "mean_reasoning_tokens": round(sum(r["reasoning_tokens"] for r in group) / len(group)),
            "failed_checks": Counter(
                key for r in group if not r["pass"] for key, bad in (
                    ("mode", not r["metrics"]["mode_ok"]), ("invalid", not r["metrics"]["valid"]), ("leak", r["metrics"]["leak"]),
                    ("fidelity", (r["metrics"].get("fidelity") or 1) < 0.95), ("coverage", (r["metrics"].get("coverage") or 1) < 0.5),
                    ("fit", (r["metrics"].get("component_fit") or 1) < 0.5), ("url", (r["metrics"].get("url_fidelity") or 1) < 1),
                ) if bad)}))
    Path(args.out).with_suffix(".scored.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    items = []
    for sid, sc in scenarios.items():
        passed = [r for r in rows if r["scenario_id"] == sid and r["pass"]]
        if not passed:
            continue
        random.Random(sid).shuffle(passed)
        items.append({
            "id": sid, "family": sc["family"], "language": sc["language"], "source": sc.get("design_source", ""),
            "user_request": sc["user_request"], "tool_calls": sc.get("tool_calls") or [],
            "tool_results": sc.get("tool_results") or [],
            "candidates": [{"key": f"{r['model']}|{r['variant']}", "label": f"{r['model'].split('/')[-1]} · {r['variant']}",
                            "content": r["content"],
                            "notes": f"{len(r['components'])} componentes" + (" · com imagem" if r["uses_image"] else "")}
                           for r in passed]})
    Path(args.out).write_text(json.dumps({"title": args.title, "mode": "pick", "blind": False, "items": items},
                                         ensure_ascii=False))
    print(json.dumps({"items": len(items), "candidates": sum(len(i["candidates"]) for i in items),
                      "scenarios_without_a_pass": len(scenarios) - len(items)}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("select")
    p.add_argument("--real", required=True)
    p.add_argument("--enriched", default="runs/rich_v2/enriched.jsonl")
    p.add_argument("--clean", default="runs/clean/scenarios.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("generate")
    p.add_argument("--model", required=True)
    p.add_argument("--scenarios", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--variants", nargs="+", default=list(DIRECTIONS))
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--max-tokens", type=int, default=12000)
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--cap-usd", type=float, required=True)
    p = sub.add_parser("review")
    p.add_argument("--scenarios", required=True)
    p.add_argument("--samples", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="Exemplos de design")
    args = ap.parse_args()
    if args.command == "generate":
        asyncio.run(generate_async(args))
    else:
        {"select": select, "review": review}[args.command](args)


if __name__ == "__main__":
    main()
