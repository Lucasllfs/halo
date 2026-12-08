# Validation probe: base

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 2.

| Trigger-mode items | official |
|---|---|
| Probe UI Score (ui + text + followup) | 0.751 |
| UI Score, first-turn UI items | 0.706 |
| Valid UI, first-turn UI items | 0.747 (112/150) |
| Valid UI, every item expecting UI | 0.755 (120/159) |
| Valid among answers with UI (first turn) | 0.933 (112/120) |
| Decision UI / text / tool | 0.848 (178/210) |
| Decision, expected ui | 0.811 (129/159) |
| Decision, expected text | 0.939 (31/33) |
| Decision, expected tool | 1.000 (18/18) |
| Completion tokens (median) | 911.000 |
| Reasoning tokens (median) | 72.500 |
| Hit max_tokens | 0 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.033 (1/30) |
| Completion / reasoning tokens (median) | 821.0 / 343.5 |

- `official` confusion (expected->predicted): {'text->text': 31, 'text->ui': 2, 'tool->tool': 18, 'ui->text': 23, 'ui->tool': 7, 'ui->ui': 129}; invalid UI, first error: {'unresolved-reference': 8, 'type-mismatch': 1}
