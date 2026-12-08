# Validation probe: sft1-642

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 1.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.779 |
| UI Score, first-turn UI items | 0.761 |
| Valid UI, first-turn UI items | 0.820 (123/150) |
| Valid UI, every item expecting UI | 0.811 (129/159) |
| Valid among answers with UI (first turn) | 0.891 (123/138) |
| Decision UI / text / tool | 0.919 (193/210) |
| Decision, expected ui | 0.912 (145/159) |
| Decision, expected text | 0.909 (30/33) |
| Decision, expected tool | 1.000 (18/18) |
| Completion tokens (median) | 973.500 |
| Reasoning tokens (median) | 53.000 |
| Hit max_tokens | 0 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 0.900 (9/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.000 (0/30) |
| Completion / reasoning tokens (median) | 652.5 / 242.0 |

- `trigger` confusion (expected->predicted): {'text->text': 30, 'text->ui': 3, 'tool->tool': 18, 'ui->text': 10, 'ui->tool': 4, 'ui->ui': 145}; invalid UI, first error: {'type-mismatch': 8, 'unknown-component': 4, 'excess-args': 1, 'unresolved-reference': 1, 'incomplete': 1, 'missing-required': 1}
