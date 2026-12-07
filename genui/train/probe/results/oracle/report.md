# Validation probe: oracle

Model `targets`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 0.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.976 |
| UI Score, first-turn UI items | 0.974 |
| Valid UI, first-turn UI items | 1.000 (150/150) |
| Valid UI, every item expecting UI | 1.000 (159/159) |
| Valid among answers with UI (first turn) | 1.000 (150/150) |
| Decision UI / text / tool | 1.000 (210/210) |
| Decision, expected ui | 1.000 (159/159) |
| Decision, expected text | 1.000 (33/33) |
| Decision, expected tool | 1.000 (18/18) |
| Completion tokens (median) | 1.000 |
| Reasoning tokens (median) | 1.000 |
| Hit max_tokens | 0 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.033 (1/30) |
| Completion / reasoning tokens (median) | 1.0 / 1.0 |

- `trigger` confusion (expected->predicted): {'text->text': 33, 'tool->tool': 18, 'ui->ui': 159}; invalid UI, first error: {}
