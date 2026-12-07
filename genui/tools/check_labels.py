"""Run inside the Halo image (CPU is enough): what does Halo train on, for every SFT row?

Loads the rows with `datasets` as the trainer does, renders and tokenizes them with Halo's own code, masks them with
the packing collator under train_on_last_assistant_only, and checks per row: the ids equal data/render.py's, tools
are declared when the row has them, the effort line is the one vLLM injects, and the trained tokens are exactly the
final assistant turn (reasoning, then the answer or tool call, then the end-of-sampling token). Prints one decoded
example per kind and writes a JSON report.

    PYTHONPATH=/workspace python check_labels.py --rows train.jsonl validation.jsonl --model <dir> --out report.json
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

EFFORT = {"low": "Thinking effort level: 0.2<|end_message|>", "high": "Thinking effort level: 0.9<|end_message|>"}


def expected_target(row):
    """How the final assistant turn starts as the template writes it, and the header of each of its tool calls."""
    last = row["messages"][-1]
    out = ""
    if last.get("reasoning_content"):
        out += "<|message_model|><|content_thinking|>" + last["reasoning_content"] + "<|end_message|>"
    if last.get("content"):
        out += "<|message_model|><|content_text|>" + last["content"] + "<|end_message|>"
    headers = [f"<|message_model|>{c['function']['name']}<|content_invoke_tool_json|>" for c in last.get("tool_calls") or []]
    return out + "".join(headers[:1]), headers


def main():
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from halo.data.chat_render import render_conversation, tokenize_rendered
    from halo.data.collators.packing import DataCollatorForCompletionOnlyLMWithPacking
    from render import token_ids

    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = "<|endoftext|>"
    collator = DataCollatorForCompletionOnlyLMWithPacking("<|message_model|>", tok, train_on_last_assistant_only=True)
    import halo

    report = {"rows": 0, "by_kind": Counter(), "problems": Counter(), "examples": {}, "problem_ids": {},
              "trained_tokens": 0, "total_tokens": 0, "halo": halo.__file__,
              "train_on_last_assistant_only": True, "segment_closer": getattr(collator.span_bounds, "segment_closer", None)}
    for path in args.rows:
        stored = [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]
        loaded = load_dataset("json", data_files=path, split="train")
        assert len(loaded) == len(stored)
        for plain, row in zip(stored, loaded):
            report["rows"] += 1
            report["by_kind"][row["kind"]] += 1
            problems = []
            if row["messages"] != plain["messages"] or row["tools"] != plain["tools"]:
                problems.append("datasets_changed_the_row")
            text = render_conversation(tok, row["messages"], row, conversation_field="messages", tools_field="tools",
                                       reasoning_effort_field="reasoning_effort")
            ids = tokenize_rendered(tok, text, truncation=False, padding=False)["input_ids"]
            if ids != token_ids(tok, plain):
                problems.append("ids_differ_from_render_py")
            if len(ids) > args.max_length:
                problems.append("over_max_length")
            if ("tool_declare" in text) != bool(json.loads(plain["tools"])):
                problems.append("tools_declaration")
            if EFFORT[plain["reasoning_effort"]] not in text or text.count("Thinking effort level") != 1:
                problems.append("effort_line")
            x = torch.tensor(ids)
            labels = collator._mask_sequence(x.clone(), input_ids=x)
            on = (labels != -100).nonzero().flatten().tolist()
            trained = tok.decode([ids[i] for i in on])
            target, headers = expected_target(plain)
            if not on or on != list(range(on[0], on[-1] + 1)) or on[-1] != len(ids) - 1:
                problems.append("span_not_one_block_to_the_end")
            if (not trained.startswith(target) or not trained.endswith("<|content_model_end_sampling|>")
                    or any(trained.count(h) < headers.count(h) for h in headers)):
                problems.append("trained_text_is_not_the_final_turn")
            if "<|content_thinking|>" not in trained:
                problems.append("reasoning_not_in_loss")
            report["trained_tokens"] += len(on)
            report["total_tokens"] += len(ids)
            for p in problems:
                report["problems"][p] += 1
                report["problem_ids"].setdefault(p, []).append(plain["id"])
            if row["kind"] not in report["examples"]:
                report["examples"][row["kind"]] = {"id": plain["id"], "not_trained_head": text[:600],
                                                  "trained_head": trained[:600], "trained_tail": trained[-300:]}
    report["problem_ids"] = {k: v[:20] for k, v in report["problem_ids"].items()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=1))
    print(json.dumps(report["examples"], indent=1, ensure_ascii=False))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
