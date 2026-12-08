# Validation probe: sft1-535

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 0.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.775 |
| UI Score, first-turn UI items | 0.770 |
| Valid UI, first-turn UI items | 0.827 (124/150) |
| Valid UI, every item expecting UI | 0.824 (131/159) |
| Valid among answers with UI (first turn) | 0.886 (124/140) |
| Decision UI / text / tool | 0.914 (192/210) |
| Decision, expected ui | 0.924 (147/159) |
| Decision, expected text | 0.818 (27/33) |
| Decision, expected tool | 1.000 (18/18) |
| Completion tokens (median) | 1005.000 |
| Reasoning tokens (median) | 47.000 |
| Hit max_tokens | 4 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.000 (0/30) |
| Completion / reasoning tokens (median) | 585.0 / 246.0 |

- `trigger` confusion (expected->predicted): {'text->text': 27, 'text->ui': 6, 'tool->tool': 18, 'ui->text': 11, 'ui->tool': 1, 'ui->ui': 147}; invalid UI, first error: {'type-mismatch': 6, 'unresolved-reference': 4, 'excess-args': 4, 'null-required': 1, 'unknown-component': 1}
