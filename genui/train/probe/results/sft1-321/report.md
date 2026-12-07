# Validation probe: sft1-321

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 0.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.755 |
| UI Score, first-turn UI items | 0.765 |
| Valid UI, first-turn UI items | 0.807 (121/150) |
| Valid UI, every item expecting UI | 0.805 (128/159) |
| Valid among answers with UI (first turn) | 0.846 (121/143) |
| Decision UI / text / tool | 0.914 (192/210) |
| Decision, expected ui | 0.950 (151/159) |
| Decision, expected text | 0.727 (24/33) |
| Decision, expected tool | 0.944 (17/18) |
| Completion tokens (median) | 1017.500 |
| Reasoning tokens (median) | 49.500 |
| Hit max_tokens | 3 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.000 (0/30) |
| Completion / reasoning tokens (median) | 587.5 / 272.0 |

- `trigger` confusion (expected->predicted): {'text->text': 24, 'text->ui': 9, 'tool->tool': 17, 'tool->ui': 1, 'ui->text': 7, 'ui->tool': 1, 'ui->ui': 151}; invalid UI, first error: {'type-mismatch': 9, 'excess-args': 6, 'unknown-component': 6, 'unresolved-reference': 1, 'missing-required': 1}
