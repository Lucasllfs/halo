# UI eval: base_real, seed 2

Model `inkling-2-mini` at `http://localhost:8000/v1`; 150 items (150 seen families, 0 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | none | trigger | official | teacher | teacher_v2 |
|---|---|---|---|---|---|
| UI Score (all items) | 0.000 | 0.000 | 0.599 | 0.637 | 0.725 |
| UI Score without component fit | 0.000 | 0.000 | 0.609 | 0.652 | 0.727 |
| UI Score, seen families | 0.000 | 0.000 | 0.599 | 0.637 | 0.725 |
| UI Score, reserved families | — | — | — | — | — |
| Mode conformity (protocol) | 1.000 | 0.047 | 0.707 | 0.713 | 0.780 |
| UI items answered with UI | 0.000 | 0.047 | 0.707 | 0.713 | 0.780 |
| Text items answered as text | — | — | — | — | — |
| OpenUI in any answer | 0.000 | 0.047 | 0.707 | 0.713 | 0.780 |
| Answers given with UI (n) | 0 | 7 | 106 | 107 | 117 |
| Given UI: quality | — | 0.000 | 0.847 | 0.893 | 0.929 |
| Given UI: valid | — | 0.000 | 0.924 | 0.972 | 0.983 |
| Given UI: strict_valid | — | 0.000 | 0.726 | 0.785 | 0.932 |
| Given UI: fidelity | — | — | 0.998 | 1.000 | 0.989 |
| Given UI: fidelity_strict | — | — | 0.895 | 0.943 | 0.957 |
| Given UI: coverage | — | 0.698 | 0.754 | 0.773 | 0.821 |
| Given UI: component_fit | — | 0.000 | 0.849 | 0.846 | 0.932 |
| Given UI: url_fidelity | — | — | 0.995 | 0.996 | 0.997 |
| Given UI: quality, seen | — | 0.000 | 0.847 | 0.893 | 0.929 |
| Given UI: quality, reserved | — | — | — | — | — |
| Called a tool instead of answering | 0.273 | 0.200 | 0.107 | 0.233 | 0.167 |
| Hit max_tokens | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Prompt tokens (median) | 1963.500 | 1984.500 | 18626.500 | 18811.500 | 39143.500 |
| Completion tokens (median) | 295.000 | 318.500 | 1068.500 | 972.500 | 1120.500 |
| Latency under load, s (median) | 14.140 | 15.140 | 52.505 | 46.275 | 68.715 |
| API errors | 0 | 0 | 0 | 0 | 0 |
