# Benchmark Results — Granite 4.2 3B Pytest Generator

| Model / Run | Syntax Valid | Pass Rate | Line Cov (All) | Branch Cov (All) | Mutation Kill (All) | Avg Latency | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reference_gold` | 100.0% | 99.3% | 99.0% | 97.7% | 87.8% | — | — |
| `base_zeroshot` | 76.7% | 16.0% | 16.0% | 15.9% | 14.7% | 17.68s | 794.7 |
| `base_fewshot` | 94.7% | 27.3% | 27.2% | 27.1% | 23.5% | 14.87s | 564.0 |
| `base_thinking` | 48.7% | 17.3% | 17.0% | 17.0% | 11.9% | 36.56s | 1756.7 |
| `finetuned_lora` | 94.7% | 32.7% | 32.4% | 31.9% | 25.6% | 22.21s | 395.8 |
