# UI eval: ours, seed 20261213

Model `inkling-2-mini` at `http://localhost:8000/v1`; 396 items (300 seen families, 96 reserved), generator `eval-items-v3`.
Sampling: temperature 0.8, top_p 0.95, reasoning_effort low, max_tokens 8192.

| Metric | trigger |
|---|---|
| UI Score (all items) | 0.711 |
| UI Score without component fit | 0.733 |
| UI Score, seen families | 0.773 |
| UI Score, reserved families | 0.514 |
| Mode conformity (protocol) | 0.891 |
| UI items answered with UI | 0.890 |
| Text items answered as text | 0.917 |
| OpenUI in any answer | 0.841 |
| Answers given with UI (n) | 331 |
| Given UI: quality | 0.783 |
| Given UI: valid | 0.822 |
| Given UI: strict_valid | 0.807 |
| Given UI: fidelity | 0.986 |
| Given UI: fidelity_strict | 0.919 |
| Given UI: coverage | 0.965 |
| Given UI: component_fit | 0.863 |
| Given UI: url_fidelity | 0.912 |
| Given UI: quality, seen | 0.857 |
| Given UI: quality, reserved | 0.574 |
| Called a tool instead of answering | 0.020 |
| Hit max_tokens | 0.013 |
| Prompt tokens (median) | 369.000 |
| Completion tokens (median) | 876.000 |
| Latency under load, s (median) | 30.685 |
| API errors | 0 |
