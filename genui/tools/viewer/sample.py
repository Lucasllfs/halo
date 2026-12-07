#!/usr/bin/env python3
"""Sorteia N linhas de UI do dataset (padrão: SFT v1) e grava data.json para o visualizador."""
import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("-n", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--input", type=Path, default=HERE / "../../data/runs/sft_v1/train.jsonl")
p.add_argument("--kinds", default="ui")
args = p.parse_args()

with args.input.open(encoding="utf-8") as f:
    rows = [r for r in map(json.loads, f) if r["kind"] in args.kinds.split(",")]
sample = random.Random(args.seed).sample(rows, min(args.n, len(rows)))
keys = ("id", "kind", "family", "language", "messages")
out = {"seed": args.seed, "total": len(rows), "rows": [{k: r.get(k) for k in keys} for r in sample]}
(HERE / "data.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(f"data.json: {len(sample)} de {len(rows)} linhas (seed={args.seed})")
