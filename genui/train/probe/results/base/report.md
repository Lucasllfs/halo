# Validation probe: base

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 0.

| Trigger-mode items | trigger | official |
|---|---|---|
| Probe UI Score (ui + text + followup) | 0.187 | 0.796 |
| UI Score, first-turn UI items | 0.000 | 0.756 |
| Valid UI, first-turn UI items | 0.000 (0/150) | 0.807 (121/150) |
| Valid UI, every item expecting UI | 0.044 (7/159) | 0.811 (129/159) |
| Valid among answers with UI (first turn) | 0.000 (0/34) | 0.953 (121/127) |
| Decision UI / text / tool | 0.414 (87/210) | 0.881 (185/210) |
| Decision, expected ui | 0.264 (42/159) | 0.849 (135/159) |
| Decision, expected text | 0.909 (30/33) | 0.970 (32/33) |
| Decision, expected tool | 0.833 (15/18) | 1.000 (18/18) |
| Completion tokens (median) | 458.500 | 936.500 |
| Reasoning tokens (median) | 83.500 | 71.500 |
| Hit max_tokens | 0 | 0 |
| API errors | 0 | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.000 (0/30) |
| Completion / reasoning tokens (median) | 569.0 / 278.5 |

- `trigger` confusion (expected->predicted): {'text->text': 30, 'text->ui': 3, 'tool->text': 3, 'tool->tool': 15, 'ui->text': 109, 'ui->tool': 8, 'ui->ui': 42}; invalid UI, first error: {'fatal': 33, 'no-root': 1, 'unknown-component': 1}
- `official` confusion (expected->predicted): {'text->text': 32, 'text->ui': 1, 'tool->tool': 18, 'ui->text': 20, 'ui->tool': 4, 'ui->ui': 135}; invalid UI, first error: {'unresolved-reference': 6}
