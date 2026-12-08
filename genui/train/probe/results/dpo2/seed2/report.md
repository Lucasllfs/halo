# Validation probe: dpo2

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 2.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.790 |
| UI Score, first-turn UI items | 0.762 |
| Valid UI, first-turn UI items | 0.800 (120/150) |
| Valid UI, every item expecting UI | 0.805 (128/159) |
| Valid among answers with UI (first turn) | 0.839 (120/143) |
| Decision UI / text / tool | 0.943 (198/210) |
| Decision, expected ui | 0.950 (151/159) |
| Decision, expected text | 0.909 (30/33) |
| Decision, expected tool | 0.944 (17/18) |
| Completion tokens (median) | 1007.500 |
| Reasoning tokens (median) | 57.000 |
| Hit max_tokens | 2 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 0.900 (9/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.067 (2/30) |
| Completion / reasoning tokens (median) | 556.0 / 266.0 |

- `trigger` confusion (expected->predicted): {'text->text': 30, 'text->ui': 3, 'tool->text': 1, 'tool->tool': 17, 'ui->text': 6, 'ui->tool': 2, 'ui->ui': 151}; invalid UI, first error: {'type-mismatch': 10, 'unknown-component': 6, 'excess-args': 6, 'missing-required': 1}
