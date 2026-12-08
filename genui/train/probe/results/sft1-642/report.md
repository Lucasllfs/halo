# Validation probe: sft1-642

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 0.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.805 |
| UI Score, first-turn UI items | 0.787 |
| Valid UI, first-turn UI items | 0.833 (125/150) |
| Valid UI, every item expecting UI | 0.837 (133/159) |
| Valid among answers with UI (first turn) | 0.886 (125/141) |
| Decision UI / text / tool | 0.933 (196/210) |
| Decision, expected ui | 0.937 (149/159) |
| Decision, expected text | 0.879 (29/33) |
| Decision, expected tool | 1.000 (18/18) |
| Completion tokens (median) | 963.000 |
| Reasoning tokens (median) | 57.000 |
| Hit max_tokens | 0 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.033 (1/30) |
| Completion / reasoning tokens (median) | 534.5 / 231.0 |

- `trigger` confusion (expected->predicted): {'text->text': 29, 'text->ui': 4, 'tool->tool': 18, 'ui->text': 9, 'ui->tool': 1, 'ui->ui': 149}; invalid UI, first error: {'unknown-component': 7, 'type-mismatch': 5, 'excess-args': 3, 'missing-required': 1}
