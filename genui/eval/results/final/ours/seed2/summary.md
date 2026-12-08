# UI eval: ours, seed 2

Model `inkling-2-mini` at `http://localhost:8000/v1`; 396 items (300 seen families, 96 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | trigger |
|---|---|
| UI Score (all items) | 0.727 |
| UI Score without component fit | 0.749 |
| UI Score, seen families | 0.775 |
| UI Score, reserved families | 0.577 |
| Mode conformity (protocol) | 0.914 |
| UI items answered with UI | 0.909 |
| Text items answered as text | 1.000 |
| OpenUI in any answer | 0.854 |
| Answers given with UI (n) | 338 |
| Given UI: quality | 0.780 |
| Given UI: valid | 0.817 |
| Given UI: strict_valid | 0.796 |
| Given UI: fidelity | 0.984 |
| Given UI: fidelity_strict | 0.927 |
| Given UI: coverage | 0.968 |
| Given UI: component_fit | 0.842 |
| Given UI: url_fidelity | 0.942 |
| Given UI: quality, seen | 0.837 |
| Given UI: quality, reserved | 0.622 |
| Called a tool instead of answering | 0.013 |
| Hit max_tokens | 0.015 |
| Prompt tokens (median) | 446.500 |
| Completion tokens (median) | 886.000 |
| Latency under load, s (median) | 32.485 |
| API errors | 0 |
