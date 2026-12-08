"""Run inside the Halo image (CPU is enough): does Halo's DPO train on the pairs as they are written?

Tokenizes each text pair with Halo's own preference path (tokenize_preference_row, with the end-of-turn ids the DPO
trainer resolves) and checks that prompt + chosen and prompt + rejected are exactly the ids of the rendered texts: no
token merged across the boundary, no second terminator appended. Writes a JSON report; exits 1 on any problem.

    PYTHONPATH=/workspace python check_pairs.py --pairs train.jsonl --model <dir> --n 64 --out report.json
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.pipeline.preferences import tokenize_preference_row
from halo.data.turn_markers import resolve_eos_token_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    eos = resolve_eos_token_ids(tok, AutoConfig.from_pretrained(args.model), GenerationConfig.from_pretrained(args.model))
    problems, checked = [], 0
    with open(args.pairs) as fh:
        for line in itertools.islice(fh, args.n):
            row = json.loads(line)
            ids = tokenize_preference_row(row, tok, max_prompt_length=None, max_completion_length=None,
                                          truncation_mode="keep_end", eos_token_ids=eos)
            for side in ("chosen", "rejected"):
                want = tok(row["prompt"] + row[side], add_special_tokens=False)["input_ids"]
                got = ids["prompt_input_ids"] + ids[f"{side}_input_ids"]
                if got != want:
                    problems.append({"id": row.get("id"), "side": side, "len_got": len(got), "len_want": len(want),
                                     "tail_got": tok.decode(got[-4:]), "tail_want": tok.decode(want[-4:])})
            checked += 1
    report = {"pairs_checked": checked, "eos_token_ids": sorted(eos), "problems": problems}
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v if k != "problems" else len(v) for k, v in report.items()}))
    sys.exit(1 if problems or not checked else 0)


if __name__ == "__main__":
    main()
