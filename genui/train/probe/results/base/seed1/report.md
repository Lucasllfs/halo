# Validation probe: base

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 1.

| Trigger-mode items | official |
|---|---|
| Probe UI Score (ui + text + followup) | 0.729 |
| UI Score, first-turn UI items | 0.682 |
| Valid UI, first-turn UI items | 0.727 (109/150) |
| Valid UI, every item expecting UI | 0.736 (117/159) |
| Valid among answers with UI (first turn) | 0.886 (109/123) |
| Decision UI / text / tool | 0.848 (178/210) |
| Decision, expected ui | 0.824 (131/159) |
| Decision, expected text | 0.909 (30/33) |
| Decision, expected tool | 0.944 (17/18) |
| Completion tokens (median) | 905.500 |
| Reasoning tokens (median) | 72.500 |
| Hit max_tokens | 1 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.033 (1/30) |
| Completion / reasoning tokens (median) | 518.0 / 284.0 |

- `official` confusion (expected->predicted): {'text->text': 30, 'text->ui': 3, 'tool->text': 1, 'tool->tool': 17, 'ui->text': 20, 'ui->tool': 8, 'ui->ui': 131}; invalid UI, first error: {'unresolved-reference': 9, 'type-mismatch': 3, 'incomplete': 1, 'excess-args': 1}
