# UI eval: ours, seed 1

Model `inkling-2-mini` at `http://localhost:8000/v1`; 396 items (300 seen families, 96 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | trigger |
|---|---|
| UI Score (all items) | 0.734 |
| UI Score without component fit | 0.758 |
| UI Score, seen families | 0.791 |
| UI Score, reserved families | 0.555 |
| Mode conformity (protocol) | 0.939 |
| UI items answered with UI | 0.941 |
| Text items answered as text | 0.917 |
| OpenUI in any answer | 0.889 |
| Answers given with UI (n) | 350 |
| Given UI: quality | 0.767 |
| Given UI: valid | 0.803 |
| Given UI: strict_valid | 0.780 |
| Given UI: fidelity | 0.986 |
| Given UI: fidelity_strict | 0.931 |
| Given UI: coverage | 0.966 |
| Given UI: component_fit | 0.850 |
| Given UI: url_fidelity | 0.959 |
| Given UI: quality, seen | 0.828 |
| Given UI: quality, reserved | 0.592 |
| Called a tool instead of answering | 0.000 |
| Hit max_tokens | 0.000 |
| Prompt tokens (median) | 447.500 |
| Completion tokens (median) | 841.500 |
| Latency under load, s (median) | 35.230 |
| API errors | 0 |
