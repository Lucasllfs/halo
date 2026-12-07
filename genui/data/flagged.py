"""Add the scenarios of every training row flagged by eval/dedup.py reports to the exclusion list that
assemble_sft.py reads. Only the ids of the training rows are used; no eval item is read.

  python flagged.py results/sft_v1/dedup_*.json --rows runs/sft_v1/train.jsonl runs/sft_v1/validation.jsonl \
      --out results/sft_v1/excluded_scenarios.json
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    scenario_of = {r["id"]: r["scenario_id"] for p in args.rows for r in map(json.loads, Path(p).read_text().split("\n")[:-1])}
    ids = [pair["nearest_cosine_train_id"] if pair["nearest_cosine"] >= rep["cosine_flag"] else pair["nearest_train_id"]
           for rep in (json.loads(Path(p).read_text()) for p in args.reports) for pair in rep["flagged_pairs"]]
    out = Path(args.out)
    known = set(json.loads(out.read_text())) if out.exists() else set()
    new = {scenario_of[i] for i in ids} - known
    out.write_text(json.dumps(sorted(known | new), indent=1) + "\n")
    print(f"flagged pairs {len(ids)}, new scenarios excluded {len(new)}, total {len(known | new)}")


if __name__ == "__main__":
    main()
