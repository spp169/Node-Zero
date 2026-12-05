# Historical momentum baselines — December 5, 2026

CPU-only reproduction on the existing V6 price dataset (125 stocks). Validation: 246 signal dates, 2022-01-03 to 2022-12-22. Target: next-day log return.

| Lookback | Mean daily rank IC | Dates | Average eligible stocks |
|---|---:|---:|---:|
| 5 | 0.001319 | 246 | 121.35 |
| 20 | 0.010706 | 246 | 121.22 |
| 60 | 0.013065 | 246 | 120.79 |

Reproduce from repository root:

```bash
python scripts/evaluate_v7_momentum.py --data /path/to/v6_price_only
```

The scores are trailing log price changes, log(close[t]/close[t-lookback]), ranked cross-sectionally against next-day returns. The script averages daily correlations of stable ordinal ranks, matching the rank convention in the graph trainer; tied values are not average-ranked. Dates require at least 20 eligible stocks and nonconstant scores/targets. The dataset reference-close array is populated only for eligible entries, so eligibility is required at both historical endpoints. This additional mask can change the stock subset versus the Transformer, and the source eligibility mask itself depends on future bar availability. The dataset retains its fixed-universe survivorship and data-timing limitations.

The six-seed smaller Transformer results (best over 12 validation epochs) are 0.032859 price only, 0.033098 price/news, and 0.036610 price/news/graph. The last is approximately 2.80 times the observed 60-day momentum IC. These are descriptive comparisons, not a controlled common-mask test, not held-out performance, and not investment returns. No new 2023 evaluation was performed.

Evidence: the original terminal calculation was rerun on December 5 and reproduced all three displayed values. The standalone script preserves that calculation with a configurable data path. CSV values are rounded to the reported precision.
