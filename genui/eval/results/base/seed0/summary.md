# UI eval: base, seed 0

Model `inkling-2-mini` at `http://localhost:8000/v1`; 396 items (300 seen families, 96 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | none | trigger | official | teacher |
|---|---|---|---|---|
| UI Score (all items) | 0.061 | 0.061 | 0.760 | 0.891 |
| UI Score without component fit | 0.061 | 0.061 | 0.774 | 0.913 |
| UI Score, seen families | 0.080 | 0.080 | 0.754 | 0.882 |
| UI Score, reserved families | 0.000 | 0.000 | 0.780 | 0.919 |
| Mode conformity (protocol) | 1.000 | 0.189 | 0.806 | 0.944 |
| UI items answered with UI | 0.000 | 0.137 | 0.801 | 0.941 |
| Text items answered as text | 1.000 | 1.000 | 0.875 | 1.000 |
| OpenUI in any answer | 0.000 | 0.129 | 0.760 | 0.884 |
| Answers given with UI (n) | 0 | 51 | 298 | 350 |
| Given UI: quality | — | 0.000 | 0.940 | 0.940 |
| Given UI: valid | — | 0.000 | 0.980 | 0.980 |
| Given UI: strict_valid | — | 0.000 | 0.846 | 0.906 |
| Given UI: fidelity | — | — | 0.983 | 0.985 |
| Given UI: fidelity_strict | — | — | 0.926 | 0.930 |
| Given UI: coverage | — | 0.610 | 0.953 | 0.962 |
| Given UI: component_fit | — | 0.000 | 0.916 | 0.903 |
| Given UI: url_fidelity | — | — | 1.000 | 1.000 |
| Given UI: quality, seen | — | 0.000 | 0.950 | 0.948 |
| Given UI: quality, reserved | — | 0.000 | 0.914 | 0.919 |
| Called a tool instead of answering | 0.058 | 0.048 | 0.043 | 0.051 |
| Hit max_tokens | 0.000 | 0.000 | 0.000 | 0.000 |
| Prompt tokens (median) | 441.500 | 462.500 | 17104.500 | 17289.500 |
| Completion tokens (median) | 340.500 | 381.500 | 849.500 | 815.500 |
| Latency under load, s (median) | 39.620 | 27.695 | 64.975 | 60.575 |
| API errors | 0 | 0 | 0 | 0 |
