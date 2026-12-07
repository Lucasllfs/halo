## base: UI eval, seeds [0, 1, 2] (mean ± sd across seeds)

| Metric | none | trigger | official | teacher |
|---|---|---|---|---|
| UI Score (all items) | 0.061 ± 0.000 | 0.060 ± 0.001 | 0.755 ± 0.013 | 0.882 ± 0.016 |
| UI Score without component fit | 0.061 ± 0.000 | 0.060 ± 0.001 | 0.776 ± 0.015 | 0.901 ± 0.015 |
| UI Score, seen families | 0.080 ± 0.000 | 0.079 ± 0.002 | 0.750 ± 0.015 | 0.876 ± 0.010 |
| UI Score, reserved families | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.772 ± 0.008 | 0.901 ± 0.038 |
| Mode conformity (protocol) | 0.999 ± 0.001 | 0.215 ± 0.022 | 0.822 ± 0.015 | 0.941 ± 0.011 |
| UI items answered with UI | 0.001 ± 0.002 | 0.165 ± 0.025 | 0.815 ± 0.013 | 0.938 ± 0.010 |
| Text items answered as text | 1.000 ± 0.000 | 0.986 ± 0.024 | 0.931 ± 0.064 | 0.986 ± 0.024 |
| OpenUI in any answer | 0.001 ± 0.001 | 0.156 ± 0.025 | 0.770 ± 0.010 | 0.882 ± 0.008 |
| Given UI: n | 0.333 ± 0.577 | 61.333 ± 9.292 | 303 | 349 |
| Given UI: quality | 0.000 | 0.000 ± 0.000 | 0.912 ± 0.028 | 0.933 ± 0.008 |
| Given UI: valid | 0.000 | 0.000 ± 0.000 | 0.960 ± 0.023 | 0.971 ± 0.009 |
| Given UI: strict valid | 0.000 | 0.000 ± 0.000 | 0.836 ± 0.008 | 0.907 ± 0.004 |
| Given UI: numeric fidelity | — | — | 0.983 ± 0.003 | 0.981 ± 0.007 |
| Given UI: numeric fidelity, as-is only | — | — | 0.919 ± 0.017 | 0.930 ± 0.013 |
| Given UI: fact coverage | 1.000 | 0.582 ± 0.047 | 0.953 ± 0.010 | 0.959 ± 0.002 |
| Given UI: component fit | 0.000 | 0.000 ± 0.000 | 0.882 ± 0.030 | 0.909 ± 0.009 |
| Given UI: URL fidelity | — | — | 0.991 ± 0.017 | 1.000 ± 0.000 |
| Given UI: quality, seen | — | 0.000 ± 0.000 | 0.921 ± 0.029 | 0.944 ± 0.005 |
| Given UI: quality, reserved | 0.000 | 0.000 ± 0.000 | 0.889 ± 0.025 | 0.904 ± 0.032 |
| Called a tool instead of answering | 0.058 ± 0.010 | 0.054 ± 0.005 | 0.045 ± 0.003 | 0.047 ± 0.004 |
| Hit max_tokens | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Prompt tokens, median | 431 | 452 | 17,094 | 17,279 |
| Completion tokens, median | 332 | 377 | 844 | 826 |
| Latency under load, s, median | 30.305 ± 9.960 | 26.153 ± 3.470 | 64.467 ± 1.086 | 59.787 ± 1.012 |
| API errors | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## base: general suite without trigger, seeds [0, 1, 2]

| Metric | ifeval | mmlu | gsm8k | bfcl |
|---|---|---|---|---|
| score | 0.910 ± 0.008 | 0.827 ± 0.006 | 0.970 ± 0.004 | 0.853 ± 0.009 |
| prompt_strict | 0.910 ± 0.008 | — | — | — |
| prompt_loose | 0.924 ± 0.004 | — | — | — |
| instruction_strict | 0.932 ± 0.004 | — | — | — |
| instruction_loose | 0.942 ± 0.002 | — | — | — |
| finish_length | 0.012 ± 0.003 | 0.021 ± 0.004 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| completion_tokens_mean | 789 | 678 | 292 | 198 |
| api_errors | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## base_v2: UI eval, seeds [0, 1, 2] (mean ± sd across seeds)

| Metric | teacher_v2 |
|---|---|
| UI Score (all items) | 0.895 ± 0.012 |
| UI Score without component fit | 0.910 ± 0.008 |
| UI Score, seen families | 0.889 ± 0.011 |
| UI Score, reserved families | 0.914 ± 0.020 |
| Mode conformity (protocol) | 0.941 ± 0.011 |
| UI items answered with UI | 0.937 ± 0.012 |
| Text items answered as text | 1.000 ± 0.000 |
| OpenUI in any answer | 0.880 ± 0.011 |
| Given UI: n | 349 |
| Given UI: quality | 0.948 ± 0.008 |
| Given UI: valid | 0.980 ± 0.005 |
| Given UI: strict valid | 0.946 ± 0.011 |
| Given UI: numeric fidelity | 0.982 ± 0.004 |
| Given UI: numeric fidelity, as-is only | 0.930 ± 0.002 |
| Given UI: fact coverage | 0.969 ± 0.002 |
| Given UI: component fit | 0.924 ± 0.015 |
| Given UI: URL fidelity | 0.992 ± 0.014 |
| Given UI: quality, seen | 0.955 ± 0.006 |
| Given UI: quality, reserved | 0.930 ± 0.014 |
| Called a tool instead of answering | 0.043 ± 0.012 |
| Hit max_tokens | 0.001 ± 0.001 |
| Prompt tokens, median | 37,611 |
| Completion tokens, median | 859 |
| Latency under load, s, median | 61.435 ± 5.515 |
| API errors | 0.000 ± 0.000 |

