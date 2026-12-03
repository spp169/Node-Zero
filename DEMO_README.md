# Node Zero — Final Demonstration and Research Guide

## Project overview

Node Zero is a distributed deep-learning research system for
historical stock ranking, financial-news representations,
portfolio simulation, and GPU-performance evaluation.

Its primary research question is whether a multimodal Transformer
can learn useful historical stock-ranking signals while scaling
efficiently across multiple GPUs.

The application is a research prototype, not an investment service.

## Dataset

The original processed research universe contains 125 stocks.

| Split | Trading-date examples | Signal-date range |
|---|---:|---|
| Train | 2,868 | 2010-08-05 to 2021-12-23 |
| Validation | 246 | 2022-01-03 to 2022-12-22 |
| Frozen test | 245 | 2023-01-03 to 2023-12-21 |

Each example uses a 120-trading-day history window and
16 market features per stock, plus available precomputed
financial-news embeddings.

Training examples represent dates with multiple stocks, not
2,868 independent individual-stock observations.

## Model architecture

- V7 Large Transformer
- 12 Transformer layers
- Hidden dimension: 768
- Eight attention heads
- FinBERT financial-news representations
- Six separately trained checkpoints
- Ensemble combining daily percentile-rank scores

The six frozen checkpoints and their SHA-256 hashes are recorded in
v7_final_evaluation_freeze.json.

## Distributed training

Training used PyTorch DistributedDataParallel (DDP) and NCCL
on NERSC Perlmutter A100 GPUs.

Each GPU processes different training batches and synchronizes
gradients before optimizer updates.

Experiments covered 4, 8, and 16 GPUs and evaluated
training throughput, inference throughput, memory, and scaling.

## Main measured performance results

- Fixed-per-GPU-batch training, 4 to 16 GPUs:
  3.893x throughput speedup, 97.3% efficiency.
- Initial fixed-global-batch training, 4 to 16 GPUs:
  2.501x speedup, 62.5% efficiency.
- Single-checkpoint replicated inference, 1 to 16 GPUs:
  15.951x throughput speedup.
- Repeated fixed-global-batch training, 4 to 16 GPUs:
  49.99 to 148.53 trading-date examples/second across 3 seeds;
  2.971x speedup and 74.3% efficiency.
- Six-checkpoint ensemble inference, 1/4/8 GPUs:
  6.278 / 18.168 / 30.657 complete ensemble requests/second;
  the 8-GPU result is 4.883x faster than one GPU.
  Checkpoint loading was measured separately.
- Four-GPU nvidia-smi profiling:
  91.77% mean GPU utilization across 1,560 approximately
  one-second samples, including non-training intervals.

See results/v7_scaling/ for experiment-specific methods,
measurements, caveats, and additional completed experiments.

## Model-quality results

2022 validation, six-seed average daily Spearman IC:

- Price only: 0.038352
- Price + news: 0.038408

The mean difference was approximately +0.000056.
Adding news did not produce consistent validation improvements.

Four experiments extended training from 30 to 45 epochs.
None improved its best validation IC beyond the first 30 epochs.

Frozen 2023 historical portfolio results:

- Top20 strategy: -17.77%
- SPY: +25.35%

The strategy underperformed in the held-out evaluation.
Distributed computing success does not establish trading success.

## Run the recorded-demo application

Create an environment and install the demo dependencies:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-demo.txt

Launch:

    streamlit run scripts/Node_Zero.py

Open the local Streamlit URL displayed by the terminal.

Check the main page, the scenario forms, and the new assistant:

    python scripts/check_demo.py

This checks application rendering, the initial-capital control,
the IPO ratio, the news scenario and the historical evidence button.
The app must be installed in the same environment used for the check.

The portable demo uses the saved historical evaluation
files under demo_data/v7_frozen_2023.

GPU training, benchmark reproduction, and checkpoint inference
require additional data, weights, and a compatible GPU environment.

## Application sections

1. Portfolio Simulator: frozen 2023 historical evaluation,
   including an optional hypothetical starting balance, dollar-valued
   account curve, cumulative and per-cycle P/L, a benchmark, selected
   tickers and portfolio-level trading-cycle records.
2. Historical Stock Research: historical stock-ranking outputs.
3. Distributed AI: actual GPU measurements.
4. Project Overview: methods, findings, and limitations.
5. Financial Intelligence: rule-based headline and IPO scenarios.
6. 2026 Market Research: sourced IPO information and a
   dated market-data snapshot.
7. Historical AI Research Assistant: frozen 2023 percentile scores,
   dated headline retrieval, and **optional** on-device Gemma 3 1B
   natural-language interpretation through Ollama. It does not
   forecast live prices or make personalized trading recommendations.

The financial-news and IPO forms are scenario-analysis tools.
They do not perform online RAG or live FinBERT inference.

The 2026 market snapshot is stored, timestamped data.
It is not a streaming market feed.

## Current market and IPO scenario research

The optional **Current Market Research** page fetches on-demand
dated prices, SPY and QQQ benchmarks, and source-linked recent
headlines through Yahoo Finance/yfinance (with Google News RSS
fallback when Yahoo headlines are unavailable). It requires an
internet-connected local Mac and the extra optional dependency:

    python -m pip install -r requirements-research.txt

No remote calls occur until the user clicks Refresh. A timestamp
and the latest available daily bar are displayed. Yahoo data are
not live brokerage quotes and news feeds may fail. Local Gemma
3 1B can synthesize the precise retrieved evidence plus a
separately labeled hypothetical event, if Ollama is running.

**Financial Intelligence** now includes a directly editable
stock ticker (no `Other` selection required), optional local
Gemma interpretation of unverified headline scenarios, and an
editable bull/base/bear IPO valuation sensitivity analysis.

The IPO page also supports user-triggered **recent and historical
issuer headline retrieval**, optional 2010–2023 local source-linked
headline search, and optional observed **post-listing** price
retrieval for companies that have publicly traded shares.
Retrieved headlines and prices, when available, can ground the
optional Gemma IPO explanation. The valuation scenario remains
mathematical sensitivity analysis, **not** a trained future
IPO-return predictor. See
[CURRENT_MARKET_RESEARCH.md](CURRENT_MARKET_RESEARCH.md).

A scientifically controlled 16-GPU price/news learning-rate
ablation was **submitted November 30** as Slurm jobs
`62337305`, `62337307`, `62337308`, and `62337319`.
Initial queue checks showed PENDING, then the two seed-42 jobs
began producing partial epoch logs. These runs **must not be
resubmitted**; their results will only be reported after complete
30-epoch logs pass `scripts/summarize_v7_lr_16gpu.py`.
See [FINAL_GPU_EXPERIMENTS.md](FINAL_GPU_EXPERIMENTS.md).

## Original project feedback and release status

See [PROJECT_FEEDBACK_STATUS.md](PROJECT_FEEDBACK_STATUS.md)
for an item-by-item audit of real stock predictions, 2023
portfolio performance, semantic graph limitations, separate
branch learning rates, IPO research and the new GPU experiments.

The **Financial Intelligence** headline form now offers the stock
symbols actually present in the frozen V7 research CSV,
in addition to hand-curated company descriptions. For newer
tickers or companies outside that research universe, the
user may enter a ticker manually. This is a **scenario**
feature, not a V7 forecast for an untrained company. The form
flags selected-company/headline mismatches and prevents a
previously submitted result from being displayed after inputs
change. The IPO scenario also clears stale calculations.

**Depth experiment results (November 30, 2026):**
All eight additional depth Slurm jobs exited successfully
(COMPLETED, 0:0), and the controlled 4-GPU and full 16-GPU
summarizers were executed against their metrics files.

| Transformer depth | 4-GPU short throughput (seed 42) | 16-GPU full throughput (seed 42 / 123) | 16-GPU best 2022 validation IC (seed 42 / 123) |
|---|---:|---:|---:|
| 6 layers | 74.933 dates/s | 274.518 / 274.382 dates/s | 0.04219 / 0.03082 |
| 12 layers | 38.073 dates/s | Not tested in this full sweep | Not tested |
| 18 layers | 26.252 dates/s | 104.143 / 104.236 dates/s | 0.04688 / 0.03469 |

The 16-GPU full-training summarizer verified **4 of 4**
completed 30-epoch runs. Peak PyTorch allocated memory was
3.793 GiB for 6 layers, 7.217 GiB for 12 layers in the
short 4-GPU study, and 10.645 GiB for 18 layers. All
IC figures are selected on **2022 validation**, not the
frozen 2023 test. The two studies have different workloads
and must not be treated as a matched 4-versus-16 GPU scaling
experiment.

The generated small depth-summary CSV files are currently on
Perlmutter and **must still be committed** for the portable
dashboard to display them. See [FINAL_RELEASE_CHECKLIST.md]
(FINAL_RELEASE_CHECKLIST.md) for the exact release gate.

## Two distinct historical portfolio demonstrations

The primary V7 Top-20 research backtest covers **245 held-out
2023 trading cycles** and returned **−17.77%**, versus SPY
**+25.35%**. A hypothetical $10,000 balance scaled from
the frozen equity curve ends at approximately $8,223.38.
No actual money was traded or lost.

A separate selective 58-day historical paper-ledger replay
(`scripts/market_replay.py`, dependent on
`runs/paper_selective`) ended on September 25, 2023
with a **−0.35%** portfolio result and includes cash,
simulated shares, and executed virtual transactions.
The two simulations have **different strategies, date
ranges, and accounting assumptions** and must not be
presented as one cumulative return.

## Release checks

The two Python environments have different dependencies:

**Perlmutter PyTorch module (numerical tests):**

    module load pytorch
    python -m pytest tests -q

**Separate demo environment (Streamlit smoke test):**

    "$HOME/nodezero_ui_env/bin/python" scripts/check_demo.py

**Local Mac browser (same code, optional Ollama model):**

    source .venv/bin/activate
    python scripts/check_demo.py
    python -m streamlit run scripts/Node_Zero.py --server.port 8504

Use the actual browser to verify text contrast, navigation,
date sliders, 2023 backtest amounts, IPO calculation, news
cutoff rejection, and the local Gemma output. An automated
prompt test does **not** prove model-generated claims are true.

## Optional historical headline retrieval

The portable Historical AI Assistant always shows frozen 2023 V7
stock-ranking results. Headlines are **not** embedded in GitHub
by default, because the original dataset may have redistribution
restrictions and its publisher timestamps have not been audited.

On Perlmutter, export a local, headline-only research file:

    module load pytorch
    python scripts/export_historical_headlines.py

The exporter reads the local
`data/processed/v6_multimodal/merged_news_125stocks.csv`
and writes `demo_data/research_documents.jsonl`. The output
contains title, ticker, source URL and source-reported date; it
does not contain full article bodies. For conservative time
eligibility, each headline is considered available only after
the end of its source-reported day (America/New_York). The
assistant restricts retrieval to the preceding ten days, not
the historical signal day. This is a provisional time-safety
assumption, not independent publication-time verification.

To use that data in a private local Mac demo, transfer the file
with an authorized private copy mechanism such as `scp` after
checking the dataset's redistribution terms. Do not publish
or redistribute the headline dataset without permission.

**The assistant works without a language model by default.**
When a local Ollama instance and Gemma 3 1B are available, users
can choose generated explanations of the supplied historical evidence.
Gemma has been demonstrated on the Mac but is not a hosted service.

## Optional live local Gemma explanations (Mac)

The Historical AI Assistant runs without an LLM by default.
For a **real generative reply** to the entered question, it can
call Ollama on `127.0.0.1:11434` only. The model never receives
an external API request from Node Zero.

1. Confirm your Mac runs macOS 14 or newer:

       sw_vers -productVersion

2. If compatible, install Ollama from
   https://ollama.com/download/mac (no Homebrew required).
   On Intel Macs, generation may be CPU-only and slow.
3. Start Ollama, then in a Mac terminal:

       ollama pull gemma3:1b
       ollama list

4. Ensure `demo_data/research_documents.jsonl` is privately copied
   from Perlmutter into the same relative directory in the Mac
   checkout if you want source-linked headlines. Keep the file
   outside Git: `.gitignore` excludes it.
5. In the Historical AI Assistant select a historical date and
   ticker, enter a question, check **Also generate an explanation
   using Gemma on this computer**, then click
   **Analyze historical evidence**.

Ollama is optional. If it is unavailable, the page shows the
frozen V7 rank and a clear error instead of pretending a language
model ran. The local Gemma text is not a validated financial
forecast, and factual assertions must be checked against
displayed source links. If macOS 14+ or sufficient memory
is unavailable, record a model-generated explanation from
an actual Perlmutter GPU run instead of claiming live inference.

## Important limitations

- The historical stock universe has survivorship bias.
- Historical news timestamps have availability limitations.
- The learned relationship graph is not populated in V7.
- The 2023 held-out strategy underperformed.
- Ensemble percentile ranks are not dollar-price targets.
- Simulated dollar balances scale a recorded backtest; no live
  brokerage account, share quantities, exact per-stock P/L,
  or user cash ledger is available.
- The historical news index consists of embeddings and metadata.
  The separate merged news file contains headlines, but no
  independently verified full article texts. Optional Gemma
  generation is headline-grounded, not production full-text RAG.
  Language-model explanations can hallucinate or misread headlines.
- V7 has not been validated for live 2026 stock predictions.
- Recently listed companies are covered by a separate
  research workflow, not the historical V7 forecasting pipeline.

## Reproduction and source files

- scripts/: application, experiments and benchmark scripts
- slurm/: Perlmutter batch-job launchers
- nodezero_v7/: model implementation
- nodezero_v6/: dataset and preprocessing components
- results/v7_scaling/: measured experiment reports
- demo_data/: portable, historical demo outputs
- tests/: software tests
- v7_final_evaluation_freeze.json: frozen evaluation manifest

The full training datasets and six model checkpoints are
stored separately on Perlmutter and are not part of the
small GitHub demonstration bundle.

## Presentation

The 15-minute presentation covers the project goal,
implementation progress, GPU-hour consumption, observed GPU
utilization, distributed performance, financial evaluation,
limitations, and lessons learned.

The website demonstration is recorded so that it does not
depend on an active Perlmutter allocation during the talk.
