"""Test (c) across engines: per-token log-probs of the 20 fixed prompts' assistant tokens, from transformers (base,
base + PEFT adapter, merged) and from vLLM (base, merged). Prints the mean per variant, the share of the adapter's
gain each merged variant keeps, and the |difference| distribution between pairs.

    python compare_logprobs.py --prompts P.json --hf hf_logprobs.json --vllm-base B.json --vllm-merged M.json
"""

import argparse
import json


def assistant(items, rows):
    return [x for it, row in zip(items, rows) for m, x in zip(it["assistant_mask"], row) if m and x is not None]


def dist(a, b):
    d = sorted(abs(x - y) for x, y in zip(a, b))
    n = len(d)
    return {"n": n, "mean": sum(d) / n, "median": d[n // 2], "p90": d[int(n * 0.9)], "p99": d[int(n * 0.99)],
            "max": d[-1], "over_1": sum(x > 1 for x in d)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--vllm-base", required=True)
    ap.add_argument("--vllm-merged", required=True)
    args = ap.parse_args()
    items = json.load(open(args.prompts))
    hf = json.load(open(args.hf))
    v = {"hf_base": hf["hf_base"], "hf_base_plus_adapter": hf["hf_base_plus_adapter"], "hf_merged": hf["hf_merged"],
         "vllm_base": json.load(open(args.vllm_base)), "vllm_merged": json.load(open(args.vllm_merged))}
    flat = {k: assistant(items, rows) for k, rows in v.items()}
    assert len({len(x) for x in flat.values()}) == 1, {k: len(x) for k, x in flat.items()}
    mean = {k: sum(x) / len(x) for k, x in flat.items()}
    gain_hf = mean["hf_base_plus_adapter"] - mean["hf_base"]
    out = {
        "assistant_tokens": len(flat["hf_base"]),
        "mean_logprob": mean,
        "gain_kept": {
            "hf_merged": (mean["hf_merged"] - mean["hf_base"]) / gain_hf,
            "vllm_merged_over_vllm_base": (mean["vllm_merged"] - mean["vllm_base"]) / gain_hf,
        },
        "abs_diff": {f"{a}|{b}": dist(flat[a], flat[b]) for a, b in [
            ("hf_base", "vllm_base"), ("hf_merged", "vllm_merged"), ("hf_base_plus_adapter", "vllm_merged"),
            ("hf_base_plus_adapter", "hf_merged"), ("hf_base", "hf_base_plus_adapter")]},
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
