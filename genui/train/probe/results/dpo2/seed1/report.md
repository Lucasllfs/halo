# Validation probe: dpo2

Model `inkling-2-mini`, items `items.jsonl` (sha256 fdd81243f116), sampling seed 1.

| Trigger-mode items | trigger |
|---|---|
| Probe UI Score (ui + text + followup) | 0.758 |
| UI Score, first-turn UI items | 0.754 |
| Valid UI, first-turn UI items | 0.813 (122/150) |
| Valid UI, every item expecting UI | 0.818 (130/159) |
| Valid among answers with UI (first turn) | 0.859 (122/142) |
| Decision UI / text / tool | 0.919 (193/210) |
| Decision, expected ui | 0.943 (150/159) |
| Decision, expected text | 0.758 (25/33) |
| Decision, expected tool | 1.000 (18/18) |
| Completion tokens (median) | 973.500 |
| Reasoning tokens (median) | 54.500 |
| Hit max_tokens | 0 |
| API errors | 0 |

| Chat without the trigger (replay, effort high) | |
|---|---|
| Reasons | 1.000 (30/30) |
| Calls the tool when the target does | 1.000 (10/10) |
| Calls a tool when the target does not | 0.000 (0/20) |
| OpenUI without the trigger | 0.000 (0/30) |
| Any code block the validator flags (incl. Python) | 0.000 (0/30) |
| Completion / reasoning tokens (median) | 595.5 / 296.0 |

- `trigger` confusion (expected->predicted): {'text->text': 25, 'text->ui': 8, 'tool->tool': 18, 'ui->text': 7, 'ui->tool': 2, 'ui->ui': 150}; invalid UI, first error: {'type-mismatch': 13, 'excess-args': 4, 'unknown-component': 3}
