# Validation probe: sft1-712

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 2.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.781 |
| UI Score, first-turn UI items | 0.768 |
| Valid UI, first-turn UI items | 0.820 (123/150) |
| Valid UI, every item expecting UI | 0.830 (132/159) |
| Valid among answers with UI (first turn) | 0.879 (123/140) |
| Decision UI / text / tool | 0.919 (193/210) |
| Decision, expected ui | 0.937 (149/159) |
| Decision, expected text | 0.818 (27/33) |
| Decision, expected tool | 0.944 (17/18) |
| Completion tokens (median) | 960.500 |
| Reasoning tokens (median) | 56.000 |
| Hit max_tokens | 2 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.000 (0/30) |
| Completion / reasoning tokens (median) | 514.0 / 266.5 |

- `trigger` confusion (expected->predicted): {'text->text': 27, 'text->ui': 6, 'tool->text': 1, 'tool->tool': 17, 'ui->text': 9, 'ui->tool': 1, 'ui->ui': 149}; invalid UI, first error: {'type-mismatch': 7, 'excess-args': 3, 'unknown-component': 3, 'unresolved-reference': 2, 'null-required': 1, 'missing-required': 1}
