# UI eval: base, seed 1

Model `inkling-2-mini` at `http://localhost:8000/v1`; 396 items (300 seen families, 96 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | none | trigger | official | teacher |
|---|---|---|---|---|
| UI Score (all items) | 0.061 | 0.082 | 0.782 | 0.883 |
| UI Score without component fit | 0.062 | 0.093 | 0.807 | 0.900 |
| UI Score, seen families | 0.080 | 0.105 | 0.776 | 0.871 |
| UI Score, reserved families | 0.004 | 0.012 | 0.802 | 0.919 |
| Mode conformity (protocol) | 0.998 | 0.222 | 0.831 | 0.929 |
| UI items answered with UI | 0.003 | 0.172 | 0.820 | 0.927 |
| Text items answered as text | 1.000 | 1.000 | 1.000 | 0.958 |
| OpenUI in any answer | 0.003 | 0.162 | 0.770 | 0.874 |
| Answers given with UI (n) | 1 | 64 | 305 | 345 |
| Given UI: quality | 0.333 | 0.135 | 0.937 | 0.947 |
| Given UI: valid | 0.000 | 0.000 | 0.964 | 0.962 |
| Given UI: strict_valid | 0.000 | 0.000 | 0.830 | 0.904 |
| Given UI: fidelity | — | — | 0.986 | 0.986 |
| Given UI: fidelity_strict | — | — | 0.932 | 0.942 |
| Given UI: coverage | 1.000 | 0.527 | 0.963 | 0.958 |
| Given UI: component_fit | 0.000 | 0.000 | 0.861 | 0.904 |
| Given UI: url_fidelity | — | — | 1.000 | 1.000 |
| Given UI: quality, seen | — | 0.152 | 0.941 | 0.954 |
| Given UI: quality, reserved | 0.333 | 0.078 | 0.927 | 0.929 |
| Called a tool instead of answering | 0.048 | 0.058 | 0.045 | 0.043 |
| Hit max_tokens | 0.000 | 0.000 | 0.000 | 0.000 |
| Prompt tokens (median) | 426.500 | 447.500 | 17089.500 | 17274.500 |
| Completion tokens (median) | 325.000 | 363.500 | 839.000 | 790.500 |
| Latency under load, s (median) | 31.490 | 28.585 | 65.205 | 60.140 |
| API errors | 0 | 0 | 0 | 0 |
