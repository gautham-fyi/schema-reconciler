# Schema Matching Benchmark · T2Dv2

Run 2026-11-28T20:00:20+00:00 · 217 tables · 1081 columns

## Column mapping

| Method | Accuracy [95% CI] | Wrong field | Repeatable | Median latency | Cost / 1k |
|---|---:|---:|---:|---:|---:|
| Rules baseline | 55.0% [51.8%, 58.2%] | 31.7% | 100.0% | 6.9 ms | $0 |
| JEV 1.13 | 91.6% [89.6%, 93.4%] | 7.8% | 99.5% | 175 ms | $0.027 |
| GPT-5.6 Luna | 90.7% [88.7%, 92.7%] | 7.4% | 96.9% | 1.99 s | $0.101 |
| Gemini 3.8 Flash | 93.1% [91.5%, 94.5%] | 5.1% | 99.0% | 3.50 s | $0.417 |
| Claude Sonnet 5.5 | 92.9% [91.3%, 94.5%] | 5.3% | 98.7% | 2.97 s | $1.804 |
