# Benchmark Results — Granite 4.2 3B Pytest Generator

| Model / Run | Syntax Valid | Pass Rate | Line Cov (All) | Branch Cov (All) | Mutation Kill (All) | Avg Latency | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference_gold` | 100.0% | 99.3% | 99.0% | 97.7% | 87.8% | — | — |
| `base_zeroshot` | 76.7% | 16.0% | 16.0% | 15.7% | 14.4% | 17.59s | 802.1 |
| `base_fewshot` | 94.7% | 26.7% | 26.6% | 26.5% | 23.5% | 14.87s | 564.0 |
| `base_thinking` | 48.7% | 17.3% | 17.0% | 17.0% | 11.9% | 36.56s | 1756.7 |
| `finetuned_lora` | 96.0% | 34.0% | 33.7% | 33.1% | 26.3% | 21.62s | 395.9 |
