"""Assemble teacher_prompt_v2 = teacher_prompt_v1 + design rules + few-shot examples a person picked in the
compare view. Examples are chosen greedily for component and family variety inside a token budget, and the
choice is written next to the prompt.

  python build_teacher_v2.py --choices runs/rich_v2/design/choices.json \
      --scored runs/rich_v2/design/compare.scored.jsonl --scenarios runs/rich_v2/design/scenarios.jsonl
"""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

GENUI = Path(__file__).resolve().parent.parent
PROMPT_DIR = GENUI / "prompt"
TOKENIZER = GENUI / ".cache" / "inkling-tok" / "tokenizer.json"
HEADER = ("## Examples of good answers\nEach example shows a request, what the tools returned and the answer. Copy the "
          "style, never the content: every value and URL in your answer comes from the current conversation.")


def load_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def compact(value):
    """Nulls and empty containers dropped, long prose cut; URLs and every record are kept."""
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items() if v not in (None, "", [], {})}
    if isinstance(value, list):
        return [compact(v) for v in value]
    if isinstance(value, str) and len(value) > 160 and not value.startswith("http"):
        return value[:160].rsplit(" ", 1)[0] + "…"
    return value


def render(scenario, sample):
    lines = [f"User: {scenario['user_request']}"]
    if scenario.get("tool_results"):
        data = [compact(r["content"]) for r in scenario["tool_results"]]
        lines.append("Tool results: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    lines.append("Assistant:\n" + sample["content"].strip())
    return "\n".join(lines)


def pick(candidates, budget):
    """Greedy: the example adding the most unseen components (a new family counts double) per token."""
    chosen, seen_components, seen_families, used = [], set(), set(), 0
    pool = list(candidates)
    while pool:
        fitting = [c for c in pool if used + c["tokens"] <= budget]
        if not fitting:
            break
        best = max(fitting, key=lambda c: ((1 + len(c["components"] - seen_components)
                                            + 4 * (c["family"] not in seen_families)
                                            + 3 * c["uses_image"] * (not any(x["uses_image"] for x in chosen)))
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
    ap.add_argument("--budget-tokens", type=int, default=14000)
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
            text = render(scenario, sample)
            candidates.append({"scenario_id": scenario_id, "key": key, "family": scenario["family"], "text": text,
                               "tokens": count(text), "components": set(sample["components"]),
                               "uses_image": sample["uses_image"], "model": sample["model"]})
    chosen, used = pick(candidates, args.budget_tokens)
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
