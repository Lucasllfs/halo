# UI eval: base_real, seed 1

Model `inkling-2-mini` at `http://localhost:8000/v1`; 150 items (150 seen families, 0 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | none | trigger | official | teacher | teacher_v2 |
|---|---|---|---|---|---|
| UI Score (all items) | 0.000 | 0.000 | 0.609 | 0.658 | 0.690 |
| UI Score without component fit | 0.000 | 0.000 | 0.619 | 0.669 | 0.695 |
| UI Score, seen families | 0.000 | 0.000 | 0.609 | 0.658 | 0.690 |
| UI Score, reserved families | — | — | — | — | — |
| Mode conformity (protocol) | 1.000 | 0.047 | 0.673 | 0.760 | 0.740 |
| UI items answered with UI | 0.000 | 0.047 | 0.673 | 0.760 | 0.740 |
| Text items answered as text | — | — | — | — | — |
| OpenUI in any answer | 0.000 | 0.047 | 0.673 | 0.760 | 0.740 |
| Answers given with UI (n) | 0 | 7 | 101 | 114 | 111 |
| Given UI: quality | — | 0.000 | 0.904 | 0.865 | 0.932 |
| Given UI: valid | — | 0.000 | 0.980 | 0.939 | 0.982 |
| Given UI: strict_valid | — | 0.000 | 0.802 | 0.763 | 0.946 |
| Given UI: fidelity | — | — | 0.995 | 0.996 | 0.995 |
| Given UI: fidelity_strict | — | — | 0.866 | 0.931 | 0.943 |
| Given UI: coverage | — | 0.793 | 0.768 | 0.781 | 0.841 |
| Given UI: component_fit | — | 0.000 | 0.861 | 0.860 | 0.919 |
| Given UI: url_fidelity | — | — | 0.996 | 0.996 | 0.998 |
| Given UI: quality, seen | — | 0.000 | 0.904 | 0.865 | 0.932 |
| Given UI: quality, reserved | — | — | — | — | — |
| Called a tool instead of answering | 0.267 | 0.220 | 0.133 | 0.173 | 0.180 |
| Hit max_tokens | 0.000 | 0.007 | 0.000 | 0.000 | 0.000 |
| Prompt tokens (median) | 1963.500 | 1984.500 | 18626.500 | 18811.500 | 39143.500 |
| Completion tokens (median) | 300.000 | 313.000 | 1074.000 | 1054.000 | 1118.500 |
| Latency under load, s (median) | 22.200 | 22.380 | 50.225 | 51.105 | 68.295 |
| API errors | 0 | 0 | 0 | 0 | 0 |
