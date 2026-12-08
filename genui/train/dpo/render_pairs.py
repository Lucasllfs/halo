"""Write the pair specs of build_pairs.py as Halo DPO rows in the SFT rows' shape: ``prompt`` the chat up to the answer,
``chosen`` / ``rejected`` the assistant turn, ``tools`` (JSON text) and ``reasoning_effort``, which Halo renders with
the release's chat template. Beside them, the texts data/render.py renders (``text_*``), which tools/check_pairs.py
compares with Halo's own rendering in the image. Drops a pair whose prompt plus longer answer passes --max-length
tokens, and a (c) pair whose chosen reasoning cites the teacher prompt (data/cite.py). Needs transformers 5.24
(genui/.cache/tfvenv).

    .cache/tfvenv/bin/python train/dpo/render_pairs.py --specs pairs/specs.jsonl --out pairs/train.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
GENUI = HERE.parents[1]
sys.path[:0] = [str(GENUI / "data"), str(HERE)]
from cite import citations  # noqa: E402
from build_pairs import RICH_SHARE  # noqa: E402
from render import load_tokenizer, render_text  # noqa: E402


def render(tok, spec):
    row = {"messages": spec["messages"], "tools": spec["tools"], "reasoning_effort": spec["reasoning_effort"]}
    prompt = render_text(tok, row, add_generation_prompt=True)
    texts = {}
    for side in ("chosen", "rejected"):
        full = render_text(tok, {**row, "messages": spec["messages"] + [spec[side]]})
        if not full.startswith(prompt):
            raise ValueError(f"{spec['id']}: the rendered {side} does not extend the prompt")
        texts[side] = full[len(prompt):]
    return prompt, texts["chosen"], texts["rejected"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", default=str(HERE / "pairs" / "specs.jsonl"))
    ap.add_argument("--out", default=str(HERE / "pairs" / "train.jsonl"))
    ap.add_argument("--max-length", type=int, default=6144)  # the DPO recipe max_length
    args = ap.parse_args()
    tok = load_tokenizer()
    specs = [json.loads(l) for l in Path(args.specs).read_text().splitlines() if l.strip()]
    kept, dropped = [], Counter()
    for s in specs:
        if s["rule"] == "c" and citations(s["chosen"]["reasoning_content"]):
            dropped["c_chosen_cites_prompt"] += 1
            continue
        prompt, chosen, rejected = render(tok, s)
        n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
        n_long = max(len(tok(x, add_special_tokens=False)["input_ids"]) for x in (chosen, rejected))
        if n_prompt + n_long > args.max_length:
            dropped[f"{s['rule']}_over_max_length"] += 1
            continue
        tools = s["tools"]
        kept.append({"id": s["id"], "rule": s["rule"], "why": "+".join(s["why"]), "family": s["family"], "kind": s["kind"],
                     "prompt": s["messages"], "chosen": [s["chosen"]], "rejected": [s["rejected"]],
                     "tools": tools if tools is None or isinstance(tools, str) else json.dumps(tools, ensure_ascii=False),
                     "reasoning_effort": s["reasoning_effort"], "tokens": n_prompt + n_long,
                     "text_prompt": prompt, "text_chosen": chosen, "text_rejected": rejected})
    # The (b) cap (RICH_SHARE of the total) again after the drops above; specs keep build_pairs' priority order.
    others = sum(r["rule"] != "b" for r in kept)
    cap_b = int(RICH_SHARE / (1 - RICH_SHARE) * others)
    b_ids = [r["id"] for r in kept if r["rule"] == "b"][cap_b:]
    dropped["b_over_share_after_drops"] = len(b_ids)
    kept = [r for r in kept if r["id"] not in set(b_ids)]
    out = Path(args.out)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
    lengths = sorted(r["tokens"] for r in kept)
    stats = {"pairs": len(kept), "by_rule": Counter(r["rule"] for r in kept), "dropped": dropped,
             "by_family": dict(sorted(Counter(r["family"] for r in kept).items())),
             "by_rule_why": dict(sorted(Counter(f"{r['rule']}:{r['why']}" for r in kept).items())),
             "tokens_prompt_plus_longer": {"median": lengths[len(lengths) // 2] if lengths else None,
                                           "max": lengths[-1] if lengths else None, "sum": sum(lengths)}}
    out.with_name(out.stem + "_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
