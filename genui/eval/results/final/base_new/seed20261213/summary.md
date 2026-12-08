# UI eval: base, seed 20261213

Model `inkling-2-mini` at `http://localhost:8000/v1`; 396 items (300 seen families, 96 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | trigger | official |
|---|---|---|
| UI Score (all items) | 0.061 | 0.756 |
| UI Score without component fit | 0.061 | 0.780 |
| UI Score, seen families | 0.080 | 0.740 |
| UI Score, reserved families | 0.000 | 0.806 |
| Mode conformity (protocol) | 0.217 | 0.818 |
| UI items answered with UI | 0.167 | 0.809 |
| Text items answered as text | 1.000 | 0.958 |
| OpenUI in any answer | 0.157 | 0.763 |
| Answers given with UI (n) | 62 | 301 |
| Given UI: quality | 0.000 | 0.918 |
| Given UI: valid | 0.000 | 0.973 |
| Given UI: strict_valid | 0.000 | 0.874 |
| Given UI: fidelity | — | 0.978 |
| Given UI: fidelity_strict | — | 0.922 |
| Given UI: coverage | 0.594 | 0.951 |
| Given UI: component_fit | 0.000 | 0.874 |
| Given UI: url_fidelity | — | 0.972 |
| Given UI: quality, seen | 0.000 | 0.921 |
| Given UI: quality, reserved | 0.000 | 0.910 |
| Called a tool instead of answering | 0.061 | 0.068 |
| Hit max_tokens | 0.000 | 0.000 |
| Prompt tokens (median) | 369.000 | 17011.000 |
| Completion tokens (median) | 358.000 | 766.000 |
| Latency under load, s (median) | 14.730 | 38.940 |
| API errors | 0 | 0 |
