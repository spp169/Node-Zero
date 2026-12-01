# Node Zero — Original Feedback and Final Implementation Status

Release audit date: November 30, 2026. This is a research prototype,
not a live investment advisor. See `DEMO_README.md` and
`FINAL_RELEASE_CHECKLIST.md` for reproducible methods and QA.

| Requested feature | Verified implementation | Remaining research work |
|---|---|---|
| **Interesting real stock prediction** | V7 `return_1d` and `return_5d` heads train against future historical returns; six frozen V7 checkpoints generate cross-sectional percentile rankings for 2023. The demo exposes **relative model rankings**, not measured/probabilistic future returns. | Export separate **unscaled raw historical predictions** with correct checkpoint/split timestamps and compare them to actual next-day values. Validate calibration and errors on a genuinely fresh time period before calling numerical results reliable. Never interpret ensemble ranks as return percentages. |
| **Portfolio vs market** | Frozen historical long-only Top-20 backtest; 2023 test result **−17.77%** vs SPY **+25.35%**, with 10 bps one-way costs, next-open execution, and saved equity curve. Hypothetical capital can be scaled in dollars. A different selective 58-day paper ledger ended about **−0.35%**. | Explain why the Top-20 strategy failed to generalize; investigate turnover, changing regimes, eligibility/survivorship bias, corporate actions and realistic costs. Do not retrospectively tune on the frozen 2023 test. Beat-the-market performance is **not** established. |
| **Company semantic dependencies** | V7 contains a graph layer and relation tensor input, but the training relation tensor is currently all zero and the V7 graph is **not** a learned company-dependency model. Financial Intelligence shows a **separate curated relationship hypothesis table** for a handful of stocks. | Build evidence-backed, time-stamped competitor, supplier and customer edges; collect event-based outcomes and test whether they improve out-of-sample forecasts. Good news for Apple does **not** mechanically imply bad news for Microsoft. |
| **Separate learning rates** | `make_optimizer_v7` gives the price branch `3e-4`, news branch `1e-4`, model head `3e-4`, and graph `2e-4`. The Slurm scripts pass the price/news values explicitly. | Optional ablation against shared or alternative learning rates; not required to claim the two rates are implemented. |
| **IPO / Anthropic example** | User-input IPO scenario calculates price-to-sales from supplied revenue and equity valuation; 2026 listing snapshot has sourced dated information. | A newly listed company outside V7's original research universe, without a 120-day historical feature window, **cannot be scored by the frozen V7 pipeline**. A proper IPO model needs filing text, comparable IPO examples, point-in-time offer data, first trading dates, train/validation/test splits, a baseline and evaluation. Do not generate fabricated buy/sell recommendations. |
| **News analysis** | V7 uses precomputed FinBERT news embeddings; another interface uses headline keywords. The Historical AI Assistant retrieves source-reported dated headlines and optionally asks **local Gemma 3 1B** to explain them. | Proper source/publisher timestamp audits, full text with redistribution permission, stronger retrieval, company tagging and evaluation against verified facts; Gemma can still hallucinate. |
| **Distributed experiments** | Six 12-layer models trained on 16 GPUs; completed DDP/NCCL scaling, inference benchmarking and 4-GPU utilization profiling. All eight additional Slurm depth experiments have returned `COMPLETED` and exit `0:0`, including 4 full 16-GPU jobs. | Validate each complete metrics file, publish small tabular summaries and plots, and label 2022 validation separately from frozen 2023 test. Review Shiv's GPU monitoring branch before integrating. |
| **Financial Intelligence ticker coverage** | As of the latest branch, the headline page populates choices from the **actual frozen 2023 ticker universe** plus curated company names, with an optional manual ticker for outside-universe scenarios. | The 14 curated company aliases/relations are not general entity recognition. Manual custom symbols have **no V7 forecast** or verified listing status. Browser-test all cases and prevent stale form results. |

## Required final release gates

1. Perlmutter: load PyTorch, run `python -m compileall -q scripts tests nodezero_v6 nodezero_v7`, then `python -m pytest tests -q`.
2. Streamlit demo environment: `"$HOME/nodezero_ui_env/bin/python" scripts/check_demo.py`.
3. Summarize completed depth experiments:
   `python scripts/summarize_v7_depth_regular4gpu.py` and
   `python scripts/summarize_v7_depth_full16gpu.py`.
4. Validate the small CSVs against the original run metrics, **then**
   explicitly commit only those generated result CSVs; never commit
   raw checkpoints, private news corpora, logs or backup directories.
5. Mac: update branch, test `scripts/Node_Zero.py` and each page in a
   real browser, including unknown ticker, company/headline mismatch,
   zero/blank IPO inputs, 2023 rank and local Gemma.
6. Incorporate Shiv's work through review, rerun checks, obtain team
   approval, then merge PR #3 to `main` and record a final demo.

**Research conclusion:** The distributed learning pipeline works and
scales, but the frozen 2023 investment backtest underperformed.
Being computationally successful does not demonstrate an investment edge.
