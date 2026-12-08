# Validation probe: sft1-712

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 0.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.774 |
| UI Score, first-turn UI items | 0.768 |
| Valid UI, first-turn UI items | 0.820 (123/150) |
| Valid UI, every item expecting UI | 0.818 (130/159) |
| Valid among answers with UI (first turn) | 0.891 (123/138) |
| Decision UI / text / tool | 0.900 (189/210) |
| Decision, expected ui | 0.912 (145/159) |
| Decision, expected text | 0.818 (27/33) |
| Decision, expected tool | 0.944 (17/18) |
| Completion tokens (median) | 1008.000 |
| Reasoning tokens (median) | 47.000 |
| Hit max_tokens | 0 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.000 (0/30) |
| Completion / reasoning tokens (median) | 508.5 / 263.5 |

- `trigger` confusion (expected->predicted): {'text->text': 27, 'text->ui': 6, 'tool->text': 1, 'tool->tool': 17, 'ui->text': 12, 'ui->tool': 2, 'ui->ui': 145}; invalid UI, first error: {'unknown-component': 5, 'type-mismatch': 4, 'excess-args': 3, 'unresolved-reference': 3}
