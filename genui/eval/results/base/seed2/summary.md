# UI eval: base, seed 2

Model `inkling-2-mini` at `http://localhost:8000/v1`; 396 items (300 seen families, 96 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | none | trigger | official | teacher |
|---|---|---|---|---|
| UI Score (all items) | 0.061 | 0.058 | 0.740 | 0.891 |
| UI Score without component fit | 0.061 | 0.058 | 0.762 | 0.907 |
| UI Score, seen families | 0.080 | 0.077 | 0.733 | 0.880 |
| UI Score, reserved families | 0.000 | 0.000 | 0.764 | 0.926 |
| Mode conformity (protocol) | 1.000 | 0.232 | 0.831 | 0.950 |
| UI items answered with UI | 0.000 | 0.185 | 0.825 | 0.946 |
| Text items answered as text | 1.000 | 0.958 | 0.917 | 1.000 |
| OpenUI in any answer | 0.000 | 0.177 | 0.780 | 0.889 |
| Answers given with UI (n) | 0 | 69 | 307 | 352 |
| Given UI: quality | — | 0.000 | 0.883 | 0.934 |
| Given UI: valid | — | 0.000 | 0.935 | 0.972 |
| Given UI: strict_valid | — | 0.000 | 0.834 | 0.912 |
| Given UI: fidelity | — | — | 0.980 | 0.973 |
| Given UI: fidelity_strict | — | — | 0.900 | 0.917 |
| Given UI: coverage | — | 0.608 | 0.943 | 0.958 |
| Given UI: component_fit | — | 0.000 | 0.870 | 0.919 |
| Given UI: url_fidelity | — | — | 0.971 | 1.000 |
| Given UI: quality, seen | — | 0.000 | 0.891 | 0.938 |
| Given UI: quality, reserved | — | 0.000 | 0.863 | 0.926 |
| Called a tool instead of answering | 0.068 | 0.056 | 0.048 | 0.048 |
| Hit max_tokens | 0.000 | 0.000 | 0.000 | 0.000 |
| Prompt tokens (median) | 425.500 | 446.500 | 17088.500 | 17273.500 |
| Completion tokens (median) | 330.500 | 386.000 | 843.500 | 872.000 |
| Latency under load, s (median) | 19.805 | 22.180 | 63.220 | 58.645 |
| API errors | 0 | 0 | 0 | 0 |
