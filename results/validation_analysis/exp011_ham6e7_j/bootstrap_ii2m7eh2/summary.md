# Experiment 011 validation analysis

All ten checkpoints loaded and reproduced their saved validation
accuracy and loss within the analysis script's tolerances.

Mean accuracy: price-only 55.56%; multimodal 58.10%.
FinBERT improved accuracy in three of five seeds.

| Group | Mean gain (points) | 5-date 95% interval | 10-date 95% interval |
|---|---:|---|---|
| ALL | +2.54 | [-3.17, +8.89] | [-2.54, +8.10] |
| AAPL | +7.30 | [+0.32, +15.56] | [+0.63, +15.56] |
| MSFT | -2.22 | [-11.11, +6.98] | [-9.52, +5.08] |

The observed gain is concentrated in AAPL. The combined and MSFT
intervals include zero. AAPL's intervals are positive, but these
are exploratory validation findings, conditional on selected
checkpoints; they do not account for checkpoint selection or tuning.
They are not independent test evidence or evidence of profitability.

## Methodology audit

- Task: binary next-day close-to-close classification, not open-to-open regression.
- Class 1 is positive return; class 0 includes zero and negative returns.
- Stock IDs: 0=AAPL, 1=MSFT.
- Splits use input-end dates, not target dates.
- Last training input: 2023-06-30; target: 2023-07-03.
- First validation input: 2023-07-03; target: 2023-07-05.
- Last validation input: 2023-09-29; target: 2023-10-02.
- News cutoff is scheduled session close, not close plus 30 minutes.
- News selection uses the latest 16 headlines in seven calendar days.
- Source timestamp reliability and upstream deduplication remain to be audited.
- Reserved test samples were not evaluated.
- Original experiments were not modified.

## Reproduce

With the same predictions.csv, run from the repository root:

```bash
python -m experiments.bootstrap_exp011_validation results/validation_analysis/exp011_ham6e7_j/predictions.csv
```

Bootstrap settings: NumPy default_rng seed 42, 5,000 replicates,
circular blocks of 5 and 10 observed trading dates. All stocks
and seeds for each sampled date are retained together.
