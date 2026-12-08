# Validation probe: sft1-535

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 1.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.785 |
| UI Score, first-turn UI items | 0.775 |
| Valid UI, first-turn UI items | 0.820 (123/150) |
| Valid UI, every item expecting UI | 0.818 (130/159) |
| Valid among answers with UI (first turn) | 0.885 (123/139) |
| Decision UI / text / tool | 0.909 (191/210) |
| Decision, expected ui | 0.918 (146/159) |
| Decision, expected text | 0.849 (28/33) |
| Decision, expected tool | 0.944 (17/18) |
| Completion tokens (median) | 987.500 |
| Reasoning tokens (median) | 52.000 |
| Hit max_tokens | 1 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.000 (0/30) |
| Completion / reasoning tokens (median) | 668.5 / 202.5 |

- `trigger` confusion (expected->predicted): {'text->text': 28, 'text->ui': 5, 'tool->text': 1, 'tool->tool': 17, 'ui->text': 11, 'ui->tool': 2, 'ui->ui': 146}; invalid UI, first error: {'type-mismatch': 12, 'unknown-component': 3, 'unresolved-reference': 1}
