# Validation probe: sft1-642

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 2.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.796 |
| UI Score, first-turn UI items | 0.782 |
| Valid UI, first-turn UI items | 0.827 (124/150) |
| Valid UI, every item expecting UI | 0.830 (132/159) |
| Valid among answers with UI (first turn) | 0.879 (124/141) |
| Decision UI / text / tool | 0.929 (195/210) |
| Decision, expected ui | 0.937 (149/159) |
| Decision, expected text | 0.849 (28/33) |
| Decision, expected tool | 1.000 (18/18) |
| Completion tokens (median) | 1013.500 |
| Reasoning tokens (median) | 55.000 |
| Hit max_tokens | 0 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 0.900 (9/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.033 (1/30) |
| Completion / reasoning tokens (median) | 741.5 / 348.5 |

- `trigger` confusion (expected->predicted): {'text->text': 28, 'text->ui': 5, 'tool->tool': 18, 'ui->text': 8, 'ui->tool': 2, 'ui->ui': 149}; invalid UI, first error: {'type-mismatch': 8, 'excess-args': 4, 'unresolved-reference': 3, 'unknown-component': 2}
