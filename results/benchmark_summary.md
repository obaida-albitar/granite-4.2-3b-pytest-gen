# Benchmark Results — Granite 4.2 3B Pytest Generator

| Model / Run | Syntax Valid | Pass Rate | Line Cov (All) | Branch Cov (All) | Mutation Kill (All) | Avg Latency | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference_gold` | 100.0% | 100.0% | 99.7% | 98.4% | 74.6% | — | — |
| `base_zeroshot` | 76.7% | 16.0% | 16.0% | 15.7% | 11.7% | 17.59s | 802.1 |
| `base_fewshot` | 94.7% | 26.7% | 26.6% | 26.5% | 19.7% | 14.87s | 564.0 |
| `base_thinking` | 62.0% | 21.3% | 21.0% | 20.8% | 11.9% | 36.56s | 1756.7 |
