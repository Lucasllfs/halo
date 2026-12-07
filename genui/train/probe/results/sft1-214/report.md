# Validation probe: sft1-214

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 0.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.572 |
| UI Score, first-turn UI items | 0.550 |
| Valid UI, first-turn UI items | 0.593 (89/150) |
| Valid UI, every item expecting UI | 0.604 (96/159) |
| Valid among answers with UI (first turn) | 0.610 (89/146) |
| Decision UI / text / tool | 0.924 (194/210) |
| Decision, expected ui | 0.975 (155/159) |
| Decision, expected text | 0.636 (21/33) |
| Decision, expected tool | 1.000 (18/18) |
| Completion tokens (median) | 1023.500 |
| Reasoning tokens (median) | 62.000 |
| Hit max_tokens | 0 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.033 (1/30) |
| Completion / reasoning tokens (median) | 512.5 / 244.0 |

- `trigger` confusion (expected->predicted): {'text->text': 21, 'text->ui': 12, 'tool->tool': 18, 'ui->text': 3, 'ui->tool': 1, 'ui->ui': 155}; invalid UI, first error: {'type-mismatch': 27, 'unknown-component': 19, 'excess-args': 11, 'unresolved-reference': 2}
