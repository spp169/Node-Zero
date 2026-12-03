# Node Zero — 15-slide final presentation speaking notes

## Final verified learning-rate findings — December 1, 2026

**Status:** All 12 of 12 runs passed the complete-epoch log validator and the eight new Slurm jobs finished with exit code `0:0`. The two paired CSVs in `results/v7_scaling/` reproduce the validated terminal output (2022 validation only):

- [Five paired seeds, 30 epochs](results/v7_scaling/final_lr_pairs_30epoch_20261201.csv)
- [Paired seed-42 runs, 90 epochs](results/v7_scaling/final_lr_pairs_90epoch_20261201.csv)

The price branch used learning rate **0.0003** in both variants; the news branch used **0.0003** (equal) or **0.0001** (separate). The V7 Large configuration used 12 Transformer layers, hidden dimension 768, eight heads, 16 GPUs and no training step cap.

| Seed | Equal LR: best validation IC | Separate LR: best validation IC | Separate − equal |
|---:|---:|---:|---:|
| 7 | 0.041998 | 0.038263 | −0.003736 |
| 17 | 0.039131 | 0.034523 | −0.004608 |
| 42 | 0.038569 | 0.043052 | +0.004483 |
| 101 | 0.031770 | 0.037839 | +0.006069 |
| 123 | 0.042773 | 0.034261 | −0.008512 |
| **Mean** | **0.038848** | **0.037588** | **−0.001261** |

**Interpretation:** The separate-learning-rate variant won 2 of the 5 paired seeds. The mean paired IC difference was −0.001261 (separate minus equal). This does **not** support a consistent benefit from reducing the news learning rate. Differences vary across seeds and the study was exploratory; do not claim statistical significance or real-world trading profitability.

**Longer training:** At seed 42, the best IC values after training to 90 epochs were **identical** to the previously measured 30-epoch maxima: 0.038569 (equal LR) and 0.043052 (separate LR). Neither 90-epoch run improved the best achieved validation IC. A 90-epoch run is a separate training run, **not** a continuation of the earlier 30-epoch checkpoint. Further run details (best epoch, throughput, GPU memory, and first-30-vs-after-30) are in the generated `final_lr_all_verified_20261201.csv` on Perlmutter and have **not** yet been published or individually reviewed in this repository.

**The frozen 2023 evaluation is unchanged:** Top-20 −17.77% versus SPY +25.35%. This LR work is strictly a 2022 checkpoint-selected validation study and is not grounds for revisiting model selection on the 2023 held-out set.


> **December 1 status update (from Slurm `sacct -X`):** All eight final jobs `62340567`, `62340568`, `62340569`, `62340570`, `62340571`, `62340573`, `62340574`, and `62340575` are **COMPLETED, ExitCode 0:0**. `squeue -u "$USER"` was empty. Six 30-epoch jobs ran about 13.5 minutes each and two 90-epoch jobs about 40 minutes each. **Model metrics are not yet extracted or validated; conclusions remain pending until the JSONL data are audited.** This status update supersedes earlier notes below describing these jobs as pending.

**Presentation target:** approximately 15 minutes, excluding questions.  
**Deck:** `Node_Zero_Final_Presentation_Draft.pptx` was prepared as a local downloadable draft; the PowerPoint binary has **not** been uploaded to GitHub by this connector. The slides reflect repository-verified results as of December 1. Update Slide 13 only after the additional jobs have completed.

| Slide | Suggested time | Presenter focus |
|---|---:|---|
| 1. Title | 0:20 | Name Node Zero, team and core question |
| 2. Research question | 0:55 | Distinguish signal quality from computing performance |
| 3. Pipeline | 1:05 | Price Transformer, frozen FinBERT embeddings, gated fusion, return/rank losses; graph placeholder |
| 4. Data splits | 1:05 | 125 tickers, date-based training/2022 validation/2023 frozen test, avoid leakage |
| 5. DDP methods | 1:05 | Multi-node A100, shards, NCCL and performance metrics |
| 6. Fixed per-GPU batch | 1:00 | 3.893× throughput speedup, not strict strong scaling |
| 7. Fixed global batch | 1:00 | 2.971× at 16 vs 4 GPUs over three seeds; 74.3% efficiency |
| 8. Inference | 0:55 | Six-checkpoint ensemble throughput and carefully scoped 4-GPU utilization |
| 9. News ablation | 1:00 | IC 0.038352 vs 0.038408; mean +0.000056, 3/6 favorable |
| 10. Model depth | 0:55 | Bigger networks lower throughput and use more GPU memory; keep short/full studies separate |
| 11. Held-out evaluation | 1:25 | 2022 apparent improvement; 2023 −17.77% vs SPY +25.35%; no generalization |
| 12. Website demo | 1:45 | Show historical date slider, scaled capital, GPU results, then optional research panels |
| 13. New LR study | 0:45 | Explain paired experimental design; state pending until metrics are verified |
| 14. Limitations | 1:00 | Survivorship, timestamps, mismatched execution assumptions, no graph learning or live forecast |
| 15. Conclusion | 0:40 | Distributed research infrastructure succeeded; financial performance did not |

**Total:** ~15 minutes  (times are approximate; rehearse and adjust).

## Critical presentation boundaries

- The midterm pilot analyzed AAPL/MSFT and predicted a next-close direction. The final V7 research model is a **different expanded 125-stock return/ranking architecture**. Do not merge pilot and final training/evaluation sample counts.
- 2022 results were used to select checkpoints and explore design. The 2023 held-out results were frozen and must remain unchanged.
- Model rank scores are percentile-rank outputs, **not** calibrated up-move probabilities or percentage-price predictions.
- The portfolio does not actually hold $10,000 unless you are discussing the explicitly hypothetical replay; no real orders are submitted.
- The 58-day selective paper replay is separate from the 245-cycle 2023 Top-20 strategy.
- Current/2026 company news, valuation sensitivity and Gemma explanations are **not** learned forecasts from the 2010–2023 V7 model.
- Do not present generated headlines, filing claims or an IPO/ticker as verified merely because a provider returned them.
- Do not claim the new LR jobs proved a result until all training and Slurm completion checks pass.

## Suggested live demo sequence

1. Launch `python -m streamlit run scripts/Node_Zero.py --server.port 8504` from the authorized Mac checkout.
2. Open **V7 Portfolio Backtest**; select the first and last signal dates. Change hypothetical starting capital from $10k to $20k and show that percentages do not change.
3. Open **Distributed GPU Results**; explain the difference between per-GPU-batch and fixed-global-batch scaling, then show the news ablation and model-depth plots.
4. Open **Historical AI Research Assistant**; select a stock/date within frozen 2023. Distinguish verified model ranking from retrieved headline evidence and optional Gemma prose.
5. Open the optional market/IPO panel **only if data availability and timestamp/source labels check out**. Use a hypothetical issuer and clearly state that the scenario does not predict a real IPO price.

## Questions to anticipate

**Q: Was the model profitable?** No. The primary frozen 2023 Top-20 strategy returned −17.77% versus SPY +25.35%. We report this outcome without retuning on the test period.

**Q: Did adding news help?** It yielded only +0.000056 average checkpoint-selected 2022 validation IC over six seeds, with gains in three of six. We cannot claim a robust news advantage.

**Q: Why is 3.893× not strong scaling?** Because the experiment kept per-GPU batch size fixed. The global workload increased with GPU count. The separate fixed-global-batch study is the more appropriate strong-scaling comparison.

**Q: How is the website generated?** It reads saved historical model outputs and benchmarking files. It is not running a full V7 inference pass on new live financial data, nor trading.

**Q: What does the 90-epoch LR study establish?** It tests validation convergence and learning-rate sensitivity *if complete*. The results are not yet included, so no claim is made.

**Q: What is the project’s contribution despite the trading loss?** It documents an implemented and benchmarked multi-node multimodal DDP system, independent financial testing and identified generalization weaknesses that are useful scientific findings.
