# Validation probe: dpo2

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 0.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.776 |
| UI Score, first-turn UI items | 0.763 |
| Valid UI, first-turn UI items | 0.813 (122/150) |
| Valid UI, every item expecting UI | 0.805 (128/159) |
| Valid among answers with UI (first turn) | 0.859 (122/142) |
| Decision UI / text / tool | 0.938 (197/210) |
| Decision, expected ui | 0.943 (150/159) |
| Decision, expected text | 0.879 (29/33) |
| Decision, expected tool | 1.000 (18/18) |
| Completion tokens (median) | 978.500 |
| Reasoning tokens (median) | 62.000 |
| Hit max_tokens | 1 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.033 (1/30) |
| Completion / reasoning tokens (median) | 543.0 / 236.5 |

- `trigger` confusion (expected->predicted): {'text->text': 29, 'text->ui': 4, 'tool->tool': 18, 'ui->text': 9, 'ui->ui': 150}; invalid UI, first error: {'type-mismatch': 9, 'unknown-component': 5, 'unresolved-reference': 4, 'excess-args': 4}
