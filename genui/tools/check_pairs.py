"""Run inside the Halo image (CPU is enough): does Halo's DPO train on the pairs as they are written?

Loads the first rows as run_dpo.sh does, renders them with Halo's own preference path (prepare_preference_datasets,
the recipe's template columns), tokenizes them as the DPO trainer does (tokenize_preference_row, with the end-of-turn
ids it resolves) and checks per pair: Halo's prompt / chosen / rejected texts equal data/render.py's (the text_*
columns), and prompt + completion ids are exactly the ids of that text: no token merged across the boundary, no second
terminator. Writes a JSON report; exits 1 on any problem.

    PYTHONPATH=/workspace python check_pairs.py --pairs train.jsonl --model <dir> --n 64 --out report.json
"""

import argparse
import itertools
import json
import sys
import tempfile
from pathlib import Path

from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.pipeline.preferences import prepare_preference_datasets, tokenize_preference_row
from halo.data.turn_markers import resolve_eos_token_ids

COLUMNS = ["prompt", "chosen", "rejected", "tools", "reasoning_effort"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    eos = resolve_eos_token_ids(tok, AutoConfig.from_pretrained(args.model), GenerationConfig.from_pretrained(args.model))
    with open(args.pairs) as fh:
        head = [json.loads(line) for line in itertools.islice(fh, args.n)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "head.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in head))
        ds = load_dataset("json", data_files={"train": str(path)})["train"].select_columns(COLUMNS)
        rendered, _ = prepare_preference_datasets(ds, ds, tok, num_proc=1, tools_field="tools",
                                                  reasoning_effort_field="reasoning_effort")
    problems = []
    for want, got in zip(head, rendered):
        for field in ("prompt", "chosen", "rejected"):
            if got[field] != want[f"text_{field}"]:
                problems.append({"id": want["id"], "field": field, "problem": "text differs",
                                 "got_tail": got[field][-120:], "want_tail": want[f"text_{field}"][-120:]})
        ids = tokenize_preference_row(got, tok, max_prompt_length=None, max_completion_length=None,
                                      truncation_mode="keep_end", eos_token_ids=eos)
        for side in ("chosen", "rejected"):
            text = want["text_prompt"] + want[f"text_{side}"]
            if ids["prompt_input_ids"] + ids[f"{side}_input_ids"] != tok(text, add_special_tokens=False)["input_ids"]:
                problems.append({"id": want["id"], "field": side, "problem": "ids differ",
                                 "got_tail": tok.decode(ids[f"{side}_input_ids"][-4:])})
    report = {"pairs_checked": len(head), "rules": sorted({r["rule"] for r in head}), "eos_token_ids": sorted(eos),
              "problems": problems}
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({k: v if k != "problems" else len(v) for k, v in report.items()}))
    sys.exit(1 if problems or not head else 0)


if __name__ == "__main__":
    main()
