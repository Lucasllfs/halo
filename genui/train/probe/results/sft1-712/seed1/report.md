# Validation probe: sft1-712

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 1.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.798 |
| UI Score, first-turn UI items | 0.792 |
| Valid UI, first-turn UI items | 0.853 (128/150) |
| Valid UI, every item expecting UI | 0.849 (135/159) |
| Valid among answers with UI (first turn) | 0.908 (128/141) |
| Decision UI / text / tool | 0.929 (195/210) |
| Decision, expected ui | 0.937 (149/159) |
| Decision, expected text | 0.849 (28/33) |
| Decision, expected tool | 1.000 (18/18) |
| Completion tokens (median) | 995.500 |
| Reasoning tokens (median) | 56.000 |
| Hit max_tokens | 0 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 0.900 (9/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.067 (2/30) |
| Completion / reasoning tokens (median) | 646.0 / 232.0 |

- `trigger` confusion (expected->predicted): {'text->text': 28, 'text->ui': 5, 'tool->tool': 18, 'ui->text': 9, 'ui->tool': 1, 'ui->ui': 149}; invalid UI, first error: {'type-mismatch': 6, 'excess-args': 4, 'unknown-component': 3, 'unresolved-reference': 1}
