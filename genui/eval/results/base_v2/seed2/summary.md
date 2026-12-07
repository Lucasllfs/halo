# UI eval: base_v2, seed 2

Model `inkling-2-mini` at `http://localhost:8000/v1`; 396 items (300 seen families, 96 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | teacher_v2 |
|---|---|
| UI Score (all items) | 0.881 |
| UI Score without component fit | 0.901 |
| UI Score, seen families | 0.877 |
| UI Score, reserved families | 0.896 |
| Mode conformity (protocol) | 0.929 |
| UI items answered with UI | 0.925 |
| Text items answered as text | 1.000 |
| OpenUI in any answer | 0.869 |
| Answers given with UI (n) | 344 |
| Given UI: quality | 0.945 |
| Given UI: valid | 0.983 |
| Given UI: strict_valid | 0.936 |
| Given UI: fidelity | 0.982 |
| Given UI: fidelity_strict | 0.928 |
| Given UI: coverage | 0.968 |
| Given UI: component_fit | 0.913 |
| Given UI: url_fidelity | 1.000 |
| Given UI: quality, seen | 0.952 |
| Given UI: quality, reserved | 0.925 |
| Called a tool instead of answering | 0.056 |
| Hit max_tokens | 0.003 |
| Prompt tokens (median) | 37605.500 |
| Completion tokens (median) | 863.500 |
| Latency under load, s (median) | 59.150 |
| API errors | 0 |
