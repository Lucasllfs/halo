# UI eval: base_v2, seed 0

Model `inkling-2-mini` at `http://localhost:8000/v1`; 396 items (300 seen families, 96 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | teacher_v2 |
|---|---|
| UI Score (all items) | 0.904 |
| UI Score without component fit | 0.915 |
| UI Score, seen families | 0.894 |
| UI Score, reserved families | 0.935 |
| Mode conformity (protocol) | 0.942 |
| UI items answered with UI | 0.938 |
| Text items answered as text | 1.000 |
| OpenUI in any answer | 0.881 |
| Answers given with UI (n) | 349 |
| Given UI: quality | 0.957 |
| Given UI: valid | 0.983 |
| Given UI: strict_valid | 0.957 |
| Given UI: fidelity | 0.986 |
| Given UI: fidelity_strict | 0.932 |
| Given UI: coverage | 0.972 |
| Given UI: component_fit | 0.941 |
| Given UI: url_fidelity | 0.975 |
| Given UI: quality, seen | 0.961 |
| Given UI: quality, reserved | 0.945 |
| Called a tool instead of answering | 0.040 |
| Hit max_tokens | 0.000 |
| Prompt tokens (median) | 37621.500 |
| Completion tokens (median) | 871.500 |
| Latency under load, s (median) | 67.725 |
| API errors | 0 |
