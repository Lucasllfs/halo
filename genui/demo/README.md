# Demo recording

`examples.json`: the 64 requests of `requests.jsonl` (drawn by `select_requests.py` from generator seed 20261213 before
any response existed), each answered by our model with the trigger and by the base model with the official OpenUI
prompt. Every drawn request is in the file, wrong answers included. Recorded by `record.py`, one request at a time on
vLLM (RTX PRO 6000, prefix caching on), temperature 0.8, top_p 0.95, reasoning effort low, `max_tokens` 8192.

`{"meta": {...}, "examples": [...]}`. Each example:

| Field | Meaning |
|---|---|
| `id`, `family`, `reserved_family`, `language` | Generator item; reserved families never appear in training |
| `kind` | `ui`, `text`, `tool_call` (the turn before the tool result), `followup`, `no_trigger` (no system prompt on either side) |
| `expected` | `ui`, `text` or `tool` |
| `request` | The user message (for `followup`, the second one; the first is the `parent_id` example) |
| `tools`, `tool_results` | Declared tool names and the mocked results sent to the model |
| `ours`, `base_official` | One side: `system`, `reasoning`, `content`, `tool_calls`, `finish_reason`, `prompt_tokens`, `completion_tokens`, `ttft_s`, `latency_s`, `validator` (`has_ui`, `valid`, `errors`) |

A follow-up is answered after each model's own first answer, and its UI is validated as a patch of that program.

## Text-only answers

`text_only.json` (`record_text.py`): the base model with no system prompt on the same 64 requests, one sample each,
through OpenRouter (`primeintellect/flex`, no fallbacks) with the recording's sampling. No timings are kept.

## Showcase

`showcase.json` (`build_showcase.py`): the six answers the site shows, hand-picked from the demo recording and from the
final eval on real search data, each next to the base model's answer with no system prompt.

## Site (writeup and demo)

`site/` is a static Vite + React app with the pinned OpenUI packages. It renders `examples.json` as recorded; the
writeup text is `site/writeup.md`, and the chart values are `site/src/results.js`.

```bash
cd genui/demo/site
npm ci && npm run build          # dist/, about 4 MB
npm run preview                  # local check
python publish.py                # private HF Space Lucasllfs/inkling-ui; needs HF_TOKEN and huggingface_hub
```
