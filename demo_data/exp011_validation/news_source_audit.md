# Experiment 011 news-source audit

## Scope
- Stocks: AAPL and MSFT.
- Sources: selected_headlines.csv and nasdaq_selected_headlines.csv.
- UTC interval: 2022-05-25 inclusive to 2023-09-30 exclusive.
- This audit window is not the model's news-eligibility rule.

## Results
- Eligible source records: 14,491.
- Unique merge keys: 14,491.
- Duplicate keys: 0.
- Conflicting timestamps under the same key: 0.
- Differing normalized headlines under the same key: 0.
- Unparseable AAPL/MSFT timestamps across the source files: 0.

## Interpretation and limitations
No duplicate-key or timestamp-format issues were found within scope.
This does not independently verify publication or availability times,
detect all duplicate stories under different URLs, or rule out revisions
outside the inspected window.

The existing alignment uses scheduled session close, not the proposed
30-minute delay after close. Experiment 011 remains a binary
close-to-close classification experiment.

No reserved test dataset was opened or evaluated during this audit.
No source data or previous experiment was modified.
