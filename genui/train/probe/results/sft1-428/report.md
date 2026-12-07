# Validation probe: sft1-428

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 0.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.751 |
| UI Score, first-turn UI items | 0.738 |
| Valid UI, first-turn UI items | 0.787 (118/150) |
| Valid UI, every item expecting UI | 0.792 (126/159) |
| Valid among answers with UI (first turn) | 0.825 (118/143) |
| Decision UI / text / tool | 0.933 (196/210) |
| Decision, expected ui | 0.956 (152/159) |
| Decision, expected text | 0.788 (26/33) |
| Decision, expected tool | 1.000 (18/18) |
| Completion tokens (median) | 999.500 |
| Reasoning tokens (median) | 49.500 |
| Hit max_tokens | 1 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.000 (0/30) |
| Completion / reasoning tokens (median) | 634.0 / 194.0 |

- `trigger` confusion (expected->predicted): {'text->text': 26, 'text->ui': 7, 'tool->tool': 18, 'ui->text': 6, 'ui->tool': 1, 'ui->ui': 152}; invalid UI, first error: {'type-mismatch': 13, 'unknown-component': 6, 'excess-args': 6, 'unresolved-reference': 1}
