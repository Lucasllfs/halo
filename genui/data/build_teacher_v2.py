"""Assemble teacher_prompt_v2 = teacher_prompt_v1 + design rules + few-shot examples a person picked in the
compare view. Examples are chosen greedily for component and family variety inside a token budget, and the
choice is written next to the prompt.

  python build_teacher_v2.py --choices runs/rich_v2/design/choices.json \
      --scored runs/rich_v2/design/compare.scored.jsonl --scenarios runs/rich_v2/design/scenarios.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

GENUI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GENUI / "eval"))
sys.path.insert(0, str(GENUI / "eval" / "validator"))
from metrics import _numbers_in, numeric_fidelity  # noqa: E402
from openui_validator import validate_many  # noqa: E402

PROMPT_DIR = GENUI / "prompt"
TOKENIZER = GENUI / ".cache" / "inkling-tok" / "tokenizer.json"
MIN_IMAGE, MAX_NO_TOOL = 4, 3
BROWSING = ("hotel_search", "product_search", "local_places", "news_feed")
HEADER = ("## Examples of good answers\nEach example shows a request, what the tools returned and the answer. Copy the "
          "style, never the content: every value and URL in your answer comes from the current conversation.")


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def used_by(value, answer, numbers):
    """True when a scalar of the tool data shows up in the answer."""
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, int | float):
        return any(abs(value - n) < 1e-9 for n in numbers)
    return len(value) > 1 and value[:60] in answer


def short(value, limit=120):
    if isinstance(value, str) and len(value) > limit and not value.startswith("http"):
        return value[:limit].rsplit(" ", 1)[0] + "…"
    return value


def abridge(value, answer, numbers):
    """The records and series the answer draws on, with unused URLs and empty fields dropped and prose cut.
    None when nothing in the value is used."""
    if isinstance(value, dict):
        nested = {k: abridge(v, answer, numbers) for k, v in value.items() if isinstance(v, dict | list)}
        scalars = {k: v for k, v in value.items() if not isinstance(v, dict | list)}
        if not any(used_by(v, answer, numbers) for v in scalars.values()) and all(v is None for v in nested.values()):
            return None
        kept = {k: short(v) for k, v in scalars.items()
                if v not in (None, "") and (not str(v).startswith("http") or used_by(v, answer, numbers))}
        kept |= {k: v for k, v in nested.items() if v is not None}
        return {k: kept[k] for k in value if k in kept}
    if isinstance(value, list):
        if not any(isinstance(v, dict | list) for v in value):  # a series stays whole
            return [short(v) for v in value] if any(used_by(v, answer, numbers) for v in value) else None
        kept = [x for x in (abridge(v, answer, numbers) for v in value) if x is not None]
        return kept or None
    return short(value) if used_by(value, answer, numbers) else None


def compact(value):
    """Nulls and empty containers dropped, long prose cut; URLs and every record are kept."""
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items() if v not in (None, "", [], {})}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return short(value, 160)


def render(scenario, sample, verdict):
    """The example's text. The data is abridged only if every number it supported in full is still supported."""
    lines = [f"User: {scenario['user_request']}"]
    if scenario.get("tool_results"):
        answer = sample["content"]
        numbers = [v for reads in _numbers_in(answer) for v, _ in reads]
        cut = [abridge(r["content"], answer, numbers) or {} for r in scenario["tool_results"]]
        as_cut = {**scenario, "tool_results": [{**r, "content": c} for r, c in zip(scenario["tool_results"], cut)]}
        label = "Tool results (the records this answer used)"
        if set(numeric_fidelity(verdict, as_cut)[2]) - set(numeric_fidelity(verdict, scenario)[2]):
            cut, label = [compact(r["content"]) for r in scenario["tool_results"]], "Tool results"
        lines.append(f"{label}: " + json.dumps(cut, ensure_ascii=False, separators=(",", ":")))
    lines.append("Assistant:\n" + sample["content"].strip())
    return "\n".join(lines)


def pick(candidates, budget):
    """Greedy: the example adding the most per token (unseen components; a new family and, up to MIN_IMAGE of
    them, an image answer count extra), with at most MAX_NO_TOOL examples without tool data."""
    chosen, seen_components, seen_families, used = [], set(), set(), 0
    pool = list(candidates)
    for family in BROWSING:  # one each of the families where pictures and cards matter most
        options = [c for c in pool if c["family"] == family and used + c["tokens"] <= budget]
        if not options:
            continue
        best = max(options, key=lambda c: (c["uses_image"], len(c["components"] - seen_components) / c["tokens"] ** 0.5,
                                           c["scenario_id"]))
        chosen.append(best)
        seen_components |= best["components"]
        seen_families.add(family)
        used += best["tokens"]
        pool = [c for c in pool if c["scenario_id"] != best["scenario_id"]]
    while pool:
        no_tool_full = sum(not c["has_tool"] for c in chosen) >= MAX_NO_TOOL
        fitting = [c for c in pool if used + c["tokens"] <= budget and (c["has_tool"] or not no_tool_full)]
        if not fitting:
            break
        wants_image = sum(c["uses_image"] for c in chosen) < MIN_IMAGE
        best = max(fitting, key=lambda c: ((1 + len(c["components"] - seen_components)
                                            + 4 * (c["family"] not in seen_families)
                                            + 8 * c["uses_image"] * wants_image
                                            + 12 * (c["language"] == "pt" and not any(x["language"] == "pt" for x in chosen)))
                                           / c["tokens"] ** 0.5, c["scenario_id"]))
        chosen.append(best)
        seen_components |= best["components"]
        seen_families.add(best["family"])
        used += best["tokens"]
        pool = [c for c in pool if c["scenario_id"] != best["scenario_id"]]
    return chosen, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--choices", required=True)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--budget-tokens", type=int, default=20000)
    ap.add_argument("--max-example-tokens", type=int, default=2800, help="longer examples would crowd out variety")
    ap.add_argument("--out", default=str(PROMPT_DIR / "teacher_prompt_v2.txt"))
    args = ap.parse_args()
    tokenizer = Tokenizer.from_file(str(TOKENIZER))

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    scenarios = {s["id"]: s for s in load_jsonl(args.scenarios)}
    samples = {(r["scenario_id"], f"{r['model']}|{r['variant']}"): r for r in load_jsonl(args.scored)}
    candidates = []
    for scenario_id, keys in json.loads(Path(args.choices).read_text()).items():
        for key in keys:
            sample, scenario = samples[(scenario_id, key)], scenarios[scenario_id]
            if not sample["pass"]:
                raise SystemExit(f"{scenario_id} {key} did not pass the filters")
            text = render(scenario, sample, validate_many([sample["content"]])[0])
            candidates.append({"scenario_id": scenario_id, "key": key, "family": scenario["family"], "text": text,
                               "tokens": count(text), "components": set(sample["components"]),
                               "uses_image": sample["uses_image"], "model": sample["model"],
                               "has_tool": bool(scenario.get("tool_results")), "language": scenario["language"]})
    chosen, used = pick([c for c in candidates if c["tokens"] <= args.max_example_tokens], args.budget_tokens)
    base = (PROMPT_DIR / "teacher_prompt_v1.txt").read_text().strip()
    rules = (PROMPT_DIR / "design_rules.txt").read_text().strip()
    examples = "\n\n".join(f"### Example {i}\n{c['text']}" for i, c in enumerate(chosen, 1))
    prompt = f"{base}\n\n{rules}\n\n{HEADER}\n\n{examples}\n"
    Path(args.out).write_text(prompt)
    meta = {"prompt_tokens": count(prompt), "example_tokens": used, "budget_tokens": args.budget_tokens,
            "picked_by_person": len(candidates), "in_prompt": len(chosen),
            "examples": [{k: c[k] for k in ("scenario_id", "key", "family", "tokens", "uses_image")} for c in chosen],
            "components_shown": sorted(set().union(*(c["components"] for c in chosen))) if chosen else []}
    Path(args.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("examples", "components_shown")}))


if __name__ == "__main__":
    main()
