# UI eval: base_v2, seed 1

Model `inkling-2-mini` at `http://localhost:8000/v1`; 396 items (300 seen families, 96 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | teacher_v2 |
|---|---|
| UI Score (all items) | 0.900 |
| UI Score without component fit | 0.915 |
| UI Score, seen families | 0.897 |
| UI Score, reserved families | 0.910 |
| Mode conformity (protocol) | 0.952 |
| UI items answered with UI | 0.949 |
| Text items answered as text | 1.000 |
| OpenUI in any answer | 0.891 |
| Answers given with UI (n) | 353 |
| Given UI: quality | 0.942 |
| Given UI: valid | 0.975 |
| Given UI: strict_valid | 0.946 |
| Given UI: fidelity | 0.978 |
| Given UI: fidelity_strict | 0.931 |
| Given UI: coverage | 0.968 |
| Given UI: component_fit | 0.919 |
| Given UI: url_fidelity | 1.000 |
| Given UI: quality, seen | 0.950 |
| Given UI: quality, reserved | 0.919 |
| Called a tool instead of answering | 0.033 |
| Hit max_tokens | 0.000 |
| Prompt tokens (median) | 37606.500 |
| Completion tokens (median) | 843.000 |
| Latency under load, s (median) | 57.430 |
| API errors | 0 |
