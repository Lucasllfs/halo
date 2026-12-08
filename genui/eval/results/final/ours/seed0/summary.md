# UI eval: ours, seed 0

Model `inkling-2-mini` at `http://localhost:8000/v1`; 396 items (300 seen families, 96 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | trigger |
|---|---|
| UI Score (all items) | 0.784 |
| UI Score without component fit | 0.807 |
| UI Score, seen families | 0.835 |
| UI Score, reserved families | 0.623 |
| Mode conformity (protocol) | 0.944 |
| UI items answered with UI | 0.941 |
| Text items answered as text | 1.000 |
| OpenUI in any answer | 0.884 |
| Answers given with UI (n) | 350 |
| Given UI: quality | 0.818 |
| Given UI: valid | 0.851 |
| Given UI: strict_valid | 0.823 |
| Given UI: fidelity | 0.990 |
| Given UI: fidelity_strict | 0.935 |
| Given UI: coverage | 0.963 |
| Given UI: component_fit | 0.859 |
| Given UI: url_fidelity | 0.981 |
| Given UI: quality, seen | 0.871 |
| Given UI: quality, reserved | 0.664 |
| Called a tool instead of answering | 0.010 |
| Hit max_tokens | 0.005 |
| Prompt tokens (median) | 462.500 |
| Completion tokens (median) | 869.000 |
| Latency under load, s (median) | 42.740 |
| API errors | 0 |
