# Validation probe: sft1-535

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 2.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.780 |
| UI Score, first-turn UI items | 0.770 |
| Valid UI, first-turn UI items | 0.813 (122/150) |
| Valid UI, every item expecting UI | 0.811 (129/159) |
| Valid among answers with UI (first turn) | 0.878 (122/139) |
| Decision UI / text / tool | 0.919 (193/210) |
| Decision, expected ui | 0.931 (148/159) |
| Decision, expected text | 0.849 (28/33) |
| Decision, expected tool | 0.944 (17/18) |
| Completion tokens (median) | 980.500 |
| Reasoning tokens (median) | 50.000 |
| Hit max_tokens | 1 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 0.900 (9/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.033 (1/30) |
| Completion / reasoning tokens (median) | 560.5 / 250.5 |

- `trigger` confusion (expected->predicted): {'text->text': 28, 'text->ui': 5, 'tool->text': 1, 'tool->tool': 17, 'ui->text': 10, 'ui->tool': 1, 'ui->ui': 148}; invalid UI, first error: {'type-mismatch': 10, 'unknown-component': 4, 'excess-args': 3, 'no-root': 1, 'unresolved-reference': 1}
