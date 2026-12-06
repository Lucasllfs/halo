"""Train x eval duplicate check: exact matches and n-gram overlap (genui/data/contamination_check.py) plus nearest
neighbours by embedding cosine (minishlab/potion-base-8M static embeddings, mean-pooled and normalized, as model2vec
computes them). Compares the user request of every eval item with the last user message of every training row,
and writes one JSON report with the flagged pairs.

  python dedup.py --train ../data/runs/sft_v0/train.jsonl --eval runs/items/seed0.jsonl --out dedup_seed0.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from contamination_check import load_rows, report, text_of  # noqa: E402

EMBED_REPO, EMBED_REV = "minishlab/potion-base-8M", "bf8b056651a2c21b8d2565580b8569da283cab23"


def embed(texts):
    tok = Tokenizer.from_file(hf_hub_download(EMBED_REPO, "tokenizer.json", revision=EMBED_REV))
    table = next(iter(load_file(hf_hub_download(EMBED_REPO, "model.safetensors", revision=EMBED_REV)).values()))
    out = np.zeros((len(texts), table.shape[1]), dtype=np.float32)
    for i, enc in enumerate(tok.encode_batch([t[:4000] for t in texts], add_special_tokens=False)):
        if enc.ids:
            out[i] = table[enc.ids].mean(axis=0)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jaccard-flag", type=float, default=0.5)
    ap.add_argument("--cosine-flag", type=float, default=0.95)
    args = ap.parse_args()
    train, evals = load_rows(args.train), load_rows(args.eval)
    rep = report(train, evals, args.jaccard_flag)
    tr, ev = embed([text_of(r) for r in train]), embed([text_of(e) for e in evals])
    for rec, row in zip(rep["items"], ev @ tr.T):
        j = int(row.argmax())
        rec.update(nearest_cosine=round(float(row[j]), 4), nearest_cosine_train_id=train[j].get("id"))
    cos = [r["nearest_cosine"] for r in rep["items"]]
    flagged = [r for r in rep["items"] if r["exact"] or r["nearest_jaccard_5gram"] >= args.jaccard_flag
               or r["nearest_cosine"] >= args.cosine_flag]
    rep.update(embedding=f"{EMBED_REPO}@{EMBED_REV}", cosine_flag=args.cosine_flag, jaccard_flag=args.jaccard_flag,
               flagged=len(flagged), max_nearest_cosine=max(cos, default=0.0),
               mean_nearest_cosine=round(float(np.mean(cos)), 4) if cos else 0.0,
               nearest_cosine_quantiles={q: round(float(np.quantile(cos, q)), 4) for q in (0.5, 0.9, 0.99)} if cos else {},
               flagged_pairs=[{**r, "eval_text": text_of(next(e for e in evals if e["id"] == r["id"]))[:300],
                               "train_text": text_of(next(t for t in train if t.get("id") == r["nearest_cosine_train_id"]))[:300]}
                              for r in flagged])
    Path(args.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("items", "flagged_pairs")}, indent=1))


if __name__ == "__main__":
    main()
