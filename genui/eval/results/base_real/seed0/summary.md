# UI eval: base_real, seed 0

Model `inkling-2-mini` at `http://localhost:8000/v1`; 150 items (150 seen families, 0 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | none | trigger | official | teacher | teacher_v2 |
|---|---|---|---|---|---|
| UI Score (all items) | 0.000 | 0.000 | 0.612 | 0.627 | 0.727 |
| UI Score without component fit | 0.000 | 0.000 | 0.626 | 0.641 | 0.729 |
| UI Score, seen families | 0.000 | 0.000 | 0.612 | 0.627 | 0.727 |
| UI Score, reserved families | — | — | — | — | — |
| Mode conformity (protocol) | 1.000 | 0.020 | 0.680 | 0.727 | 0.787 |
| UI items answered with UI | 0.000 | 0.020 | 0.680 | 0.727 | 0.787 |
| Text items answered as text | — | — | — | — | — |
| OpenUI in any answer | 0.000 | 0.020 | 0.680 | 0.727 | 0.787 |
| Answers given with UI (n) | 0 | 3 | 102 | 109 | 118 |
| Given UI: quality | — | 0.000 | 0.900 | 0.863 | 0.924 |
| Given UI: valid | — | 0.000 | 0.980 | 0.936 | 0.975 |
| Given UI: strict_valid | — | 0.000 | 0.814 | 0.725 | 0.949 |
| Given UI: fidelity | — | — | 0.995 | 0.998 | 0.996 |
| Given UI: fidelity_strict | — | — | 0.870 | 0.951 | 0.936 |
| Given UI: coverage | — | 0.333 | 0.778 | 0.791 | 0.820 |
| Given UI: component_fit | — | 0.000 | 0.843 | 0.830 | 0.936 |
| Given UI: url_fidelity | — | — | 0.994 | 0.998 | 0.999 |
| Given UI: quality, seen | — | 0.000 | 0.900 | 0.863 | 0.924 |
| Given UI: quality, reserved | — | — | — | — | — |
| Called a tool instead of answering | 0.307 | 0.267 | 0.140 | 0.207 | 0.127 |
| Hit max_tokens | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Prompt tokens (median) | 1963.500 | 1984.500 | 18626.500 | 18811.500 | 39143.500 |
| Completion tokens (median) | 297.500 | 303.000 | 1077.500 | 1118.500 | 1139.500 |
| Latency under load, s (median) | 72.165 | 37.895 | 65.975 | 60.150 | 76.525 |
| API errors | 0 | 0 | 0 | 0 | 0 |
