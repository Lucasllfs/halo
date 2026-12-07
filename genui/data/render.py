"""Render an SFT row the way Halo does (halo/data/chat_render.py): tool-call arguments and the tools column parsed
from their JSON text, the row's reasoning_effort passed to the chat template of the pinned release, and the rendered
text tokenized without added specials. Needs transformers 5.24 (genui/.cache/tfvenv); the token ids are checked
against Halo's own code in the image (tools/check_labels.py)."""

import json
from pathlib import Path

TOKENIZER_DIR = Path(__file__).resolve().parents[1] / ".cache" / "inkling-tok"


def load_tokenizer(path=TOKENIZER_DIR):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    assert not tok("", add_special_tokens=True)["input_ids"], "this tokenizer adds specials; mirror tokenize_rendered"
    return tok


def parsed(messages):
    out = []
    for m in messages:
        if m.get("tool_calls"):
            calls = [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])
                                        if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"]}}
                     for c in m["tool_calls"]]
            m = {**m, "tool_calls": calls}
        out.append(m)
    return out


def render_text(tok, row, add_generation_prompt=False):
    tools = row.get("tools")
    tools = json.loads(tools) if isinstance(tools, str) else tools
    kwargs = {} if tools is None else {"tools": tools}
    if row.get("reasoning_effort"):
        kwargs["reasoning_effort"] = row["reasoning_effort"]
    return tok.apply_chat_template(parsed(row["messages"]), tokenize=False,
                                   add_generation_prompt=add_generation_prompt, **kwargs)


def token_ids(tok, row, add_generation_prompt=False):
    return tok(render_text(tok, row, add_generation_prompt), add_special_tokens=False)["input_ids"]
