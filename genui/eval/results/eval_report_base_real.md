## base_real: UI eval, seeds [0, 1, 2] (mean ± sd across seeds)

| Metric | none | trigger | official | teacher | teacher_v2 |
|---|---|---|---|---|---|
| UI Score (all items) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.607 ± 0.007 | 0.641 ± 0.016 | 0.714 ± 0.021 |
| UI Score without component fit | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.618 ± 0.008 | 0.654 ± 0.014 | 0.717 ± 0.019 |
| UI Score, seen families | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.607 ± 0.007 | 0.641 ± 0.016 | 0.714 ± 0.021 |
| UI Score, reserved families | — | — | — | — | — |
| Mode conformity (protocol) | 1.000 ± 0.000 | 0.038 ± 0.015 | 0.687 ± 0.018 | 0.733 ± 0.024 | 0.769 ± 0.025 |
| UI items answered with UI | 0.000 ± 0.000 | 0.038 ± 0.015 | 0.687 ± 0.018 | 0.733 ± 0.024 | 0.769 ± 0.025 |
| Text items answered as text | — | — | — | — | — |
| OpenUI in any answer | 0.000 ± 0.000 | 0.038 ± 0.015 | 0.687 ± 0.018 | 0.733 ± 0.024 | 0.769 ± 0.025 |
| Given UI: n | 0.000 ± 0.000 | 5.667 ± 2.309 | 103 | 110 | 115 |
| Given UI: quality | — | 0.000 ± 0.000 | 0.884 ± 0.032 | 0.874 ± 0.017 | 0.928 ± 0.004 |
| Given UI: valid | — | 0.000 ± 0.000 | 0.962 ± 0.032 | 0.949 ± 0.020 | 0.980 ± 0.005 |
| Given UI: strict valid | — | 0.000 ± 0.000 | 0.781 ± 0.047 | 0.758 ± 0.030 | 0.942 ± 0.009 |
| Given UI: numeric fidelity | — | — | 0.996 ± 0.002 | 0.998 ± 0.002 | 0.993 ± 0.004 |
| Given UI: numeric fidelity, as-is only | — | — | 0.877 ± 0.016 | 0.942 ± 0.010 | 0.946 ± 0.011 |
| Given UI: fact coverage | — | 0.608 ± 0.243 | 0.767 ± 0.012 | 0.782 ± 0.009 | 0.828 ± 0.012 |
| Given UI: component fit | — | 0.000 ± 0.000 | 0.851 ± 0.009 | 0.845 ± 0.015 | 0.929 ± 0.009 |
| Given UI: URL fidelity | — | — | 0.995 ± 0.001 | 0.996 ± 0.001 | 0.998 ± 0.001 |
| Given UI: quality, seen | — | 0.000 ± 0.000 | 0.884 ± 0.032 | 0.874 ± 0.017 | 0.928 ± 0.004 |
| Given UI: quality, reserved | — | — | — | — | — |
| Called a tool instead of answering | 0.282 ± 0.021 | 0.229 ± 0.034 | 0.127 ± 0.018 | 0.204 ± 0.030 | 0.158 ± 0.028 |
| Hit max_tokens | 0.000 ± 0.000 | 0.002 ± 0.004 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Prompt tokens, median | 1,964 | 1,984 | 18,626 | 18,812 | 39,144 |
| Completion tokens, median | 298 | 312 | 1,073 | 1,048 | 1,126 |
| Latency under load, s, median | 36.168 ± 31.433 | 25.138 ± 11.626 | 56.235 ± 8.512 | 52.510 ± 7.043 | 71.178 ± 4.635 |
| API errors | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

