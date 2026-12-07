"""Compare the prompt token ids vLLM built (render_probe.json, written by render_probe.py in the serving job) with
the ids of the SFT renderer (data/render.py: the release's chat template, as Halo renders a row).

    .cache/tfvenv/bin/python tools/check_render.py eval/runs/hf/eval_base_s3/render_probe.json --out results.json
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))
from render import load_tokenizer, token_ids  # noqa: E402
from render_probe import cases  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    probe, tok = json.loads(Path(args.probe).read_text()), load_tokenizer()
    report = {}
    for name, (messages, tools, effort) in cases().items():
        served = probe["cases"][name]["prompt_token_ids"]
        local = token_ids(tok, {"messages": messages, "tools": tools, "reasoning_effort": effort},
                          add_generation_prompt=True)
        first = next((i for i, (a, b) in enumerate(zip(served, local)) if a != b), None)
        equal = served == local
        report[name] = {"equal": equal, "served_tokens": len(served), "local_tokens": len(local), "effort": effort}
        if not equal:
            i = first if first is not None else min(len(served), len(local))
            report[name].update(first_difference=i, served_around=tok.decode(served[max(0, i - 15):i + 15]),
                                local_around=tok.decode(local[max(0, i - 15):i + 15]))
        line = tok.decode(served)
        j = line.find("Thinking effort level: ")
        report[name]["served_effort_line"] = line[j:line.find("<|end_message|>", j)] if j >= 0 else None
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
