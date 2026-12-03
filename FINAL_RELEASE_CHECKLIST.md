# Node Zero — Final Release and Presentation Checklist

Updated November 30, 2026. Use `DEMO_README.md` for technical details.

## 1. Purpose and boundaries

**Node Zero** is an offline-capable historical financial research prototype
and distributed deep-learning case study. It has no brokerage connection,
automatic trading, validated live-return predictor, or streaming market feed.

- The **V7 Top-20 backtest** spans 245 frozen 2023 trading cycles:
  −17.77% versus SPY +25.35%. The account balance is illustrative,
  scaled from the actual frozen backtest equity curve.
- The **selective historical paper replay** is a different 58-day
  strategy (ending 2023-09-25), with a −0.35% outcome and recorded
  virtual trades/cash. Do not mix these returns.
- **Historical Stock Rankings:** Six-checkpoint V7 percentile ranks,
  *not* calibrated probabilities, market risk measures, or price targets.
- **Headline Scenarios:** Rule-based wording and hypothetical
  industry relationships, not FinBERT sentiment inference.
- **IPO Valuation Scenarios:** Financial arithmetic on entered
  assumptions, not automated IPO filing verification or fair value.
- **2026 Market Snapshot & IPO Research:** Historical saved data
  with retrieved timestamps, not live feeds and not V7 predictions.
- **Historical AI Research Assistant:** Actual V7 ranking, up to
  three earlier source-reported headlines, and **optional local Gemma**
  generation through Ollama. Only headline text is retrieved; the
  original article bodies and publication timestamps are not audited.
  The model's prose may still hallucinate. No trading instructions.

## 2. Release gate: Perlmutter code and numerical tests

Run from the feature branch in a **Perlmutter login session**:

```bash
cd "$SCRATCH/Node-Zero"
module load pytorch
git fetch origin
git branch --show-current
git status --short
git pull --ff-only origin ved/price-rag-16gpu

python -m compileall -q scripts tests nodezero_v6 nodezero_v7
python -m pytest tests -q

"$HOME/nodezero_ui_env/bin/python" scripts/check_demo.py
```

**Do not merge if a test fails.** Streamlit's benign
`missing ScriptRunContext` bare-mode warning is not a test failure.
The numerical test suite and the Streamlit environment are separate
and should be run with their respective interpreters.

## 3. Release gate: local Mac demo and visual QA

In a **Mac terminal**, not in the Perlmutter SSH shell:

```bash
cd ~/Projects/Node-Zero/nodezero-demo
git pull --ff-only origin ved/price-rag-16gpu
source .venv/bin/activate
python scripts/check_demo.py
python -m streamlit run scripts/Node_Zero.py --server.port 8504
```

If port 8504 is occupied, **refresh the existing instance** rather
than launching a duplicate. Inspect `lsof -nP -iTCP:8504 -sTCP:LISTEN`
if the browser won't load. The sidebar home item should read
**Node Zero**, not **nodezero app**.

Inspect the site at desktop and laptop widths, in the selected
light/dark appearance. Every metric label and value must be readable.

- Move the 2023 backtest signal-date slider. Check dollar balances,
  cumulative and cycle P/L, benchmark, and selected stock ranks.
- Change hypothetical starting capital from $10k to $20k; dollar
  values scale accordingly but historical percentage returns do not.
- Confirm the 2022 news-ablation bars appear **side by side**,
  not stacked, and inference bars start from zero.
- In Headline Scenarios, confirm the ticker selector includes the
  frozen V7 stock universe rather than only the 14 hand-curated
  names; test `Other ticker (manual entry)` for a company not in the
  historical universe. Submit a *hypothetical* NVIDIA headline and
  confirm **ABSTAIN** without a verified return signal. Select
  Microsoft for an Apple headline and confirm a company mismatch
  warning; no automatic negative competitor price effect is proven.
  Future headline dates relative to cutoff must be rejected.
  Changing an input or submitting an invalid value must not display
  the previously submitted result.
- In IPO Valuation Scenarios, enter a hypothetical $1B valuation
  and $100M annual revenue; expect a 10.00x price-to-sales multiple.
  Revenue 0 must be rejected, and old valid results must disappear
  after entering new or invalid inputs. IPO input values are not
  trained V7 predictions.
- In Historical AI Research Assistant, choose a 2023 stock/date,
  inspect the actual rank and cited past headlines, enable
  local Gemma 3 1B, and generate a response. Reject any output
  that invents return probabilities, investment stability, or
  causal relationships not in the cited headline text.
- Confirm the as-of date and saved market retrieval time are visible
  on the 2026 research page; do not present it as real-time.
- Check the separate 58-day paper-replay page only if its original
  `runs/paper_selective/` results are installed. It is not part
  of the portable V7 test bundle.

The optionally transferred `demo_data/research_documents.jsonl`
file must remain outside Git. It is excluded in `.gitignore`.
The original source's redistribution rights must be respected.

## 4. GPU runs and measured evidence

From Perlmutter:

```bash
sacct -j 62324481,62324685,62324686,62325103,62316421,62316441,62316442,62316443 \
  --format=JobID,JobName%36,State,Elapsed,ExitCode -X
squeue -u "$USER"
iris
python scripts/summarize_v7_depth_regular4gpu.py
```

User's November 30 Slurm `sacct` output confirmed **all eight depth jobs
COMPLETED with exit 0:0**, including the short 18-layer 4-GPU pilot
(jid 62324481), three 4-GPU matched-depth experiments (62324685,
62324686, 62325103) and four full 16-GPU experiments (62316421,
62316441, 62316442, 62316443). Job success alone does not validate
metric values. The pilot completed 3 epochs with 10.64 GiB peak
PyTorch memory and best observed 2022 validation IC of 0.03102.

**Depth summaries now validated on Perlmutter (November 30):** The
four-GPU controlled 12-epoch summary wrote
`results/v7_scaling/regular4gpu_depth_summary.csv`; six/twelve/eighteen
layers achieved 74.933/38.073/26.252 trading-date examples/s
after warmup, with peak allocated memory 3.793/7.217/10.645 GiB.

The full sixteen-GPU 30-epoch summary confirmed **4 of 4 complete
runs**, writing `results/v7_scaling/full16gpu_depth_summary.csv`
and an epoch-level CSV. The two 6-layer runs (seeds 42/123) achieved
274.518/274.382 dates/s, with best 2022 validation IC
0.04219/0.03082. The two 18-layer runs achieved
104.143/104.236 dates/s, with best IC 0.04688/0.03469.
Peak PyTorch allocated memory was 3.793 versus 10.645 GiB.
These are **validation-selected** metrics; they do not show 2023
test profitability. Present the short and full training studies
separately.

**Still required:** review the generated small CSVs, then commit and
push the three specific files. The portable Streamlit dashboard only
displays them after they are on GitHub.

Reported, completed experiments include:

- Per-GPU batch throughput 4→16 GPUs: 3.893x speedup
  (not fixed global batch).
- Repeated fixed-global-batch throughput (3 seeds): 4/8/16
  GPUs = 49.99/92.84/148.53 dates per second;
  2.971x from four to sixteen GPUs.
- Six-checkpoint ensemble inference: 1/4/8 GPUs =
  6.278/18.168/30.657 requests per second.
- Four-GPU sampled utilization: 91.77% across 1,560 samples;
  **not** a measured 16-GPU all-rank utilization figure.
- The 2023 held-out Top-20 strategy did not beat SPY;
  computational scaling does not imply financial profitability.

When depth jobs complete, collect their actual metrics and
update the benchmark CSV/website only after verifying completion.
Do not tune frozen 2023 test checkpoints using those results.

## 4A. New current-market, IPO and LR research gates

- [ ] Install optional `requirements-research.txt` on Mac and
  inspect Current Market Research with ticker NVDA, AAPL and ANT.
  Verify source links, retrieval UTC, last observed bar, 5/20
  session changes and SPY/QQQ comparisons; no network is called
  on initial page load.
- [ ] If the Yahoo headline endpoint fails, test the Google News
  RSS fallback. An empty provider result must be labeled honestly.
- [ ] Paste an unverified Google TPU/NVIDIA switching event into
  the Headline Scenario analyzer and click optional Gemma
  interpretation. Confirm it is called an **unverified scenario**,
  not a documented shift or learned competitor-price effect.
- [ ] In Headline Scenarios, type a stock symbol directly into
  `Enter stock ticker` **without** selecting `Other`. Confirm
  it overrides the dropdown selection and displays the correct
  symbol and coverage limitations.
- [ ] In IPO Valuation Scenarios, enter a real issuer name, click
  `Fetch recent and historical issuer headlines`, verify both
  the last 30 days and a selected earlier date range have dated
  links or an explicit empty-provider notice. Confirm that the
  local headline-only archive only contributes within its actual
  installed time window and never invents article bodies.
- [ ] For an already-listed issuer, enter its actual public symbol
  and test `Fetch observed post-listing stock data`. Do not
  mistake post-listing price observations for pre-IPO evidence.
- [ ] Test user-defined Bear/Base/Bull assumptions with $1B starting
  equity valuation and $100M starting annual revenue. Inspect
  the zero-based chart, dollar-million labels and 10× starting
  valuation/revenue ratio. Repeat with an extremely high initial
  multiple and confirm the app warns about possible unit mistakes.
  Verify Gemma receives fetched headlines only after the user
  explicitly loads them; if no sources are available it must
  not fabricate IPO news or a personal buy/sell recommendation.
- [ ] No automated SEC registration-statement extraction has been
  implemented: verify user-facing SEC EDGAR link and disclosure.
- [ ] Run all new network-free unit tests and complete Streamlit
  AppTest. Read `CURRENT_MARKET_RESEARCH.md`.
- [ ] Four 16-GPU price/news learning-rate runs were **submitted**
  November 30: separate seed42 `62337305`, equal seed42
  `62337307`, separate seed123 `62337308` and equal seed123
  `62337319`. They were pending at initial queue checks;
  later partial epoch logs appeared for seed42 runs.
  Do **not** resubmit these jobs. Check `sacct` for actual
  completion, then run `python scripts/summarize_v7_lr_16gpu.py`.
  Publish paired IC only when all four complete and validate.
  Do not consume compute merely to raise project-hour totals.

## 5. Team integration and merge

1. Keep `ved/price-rag-16gpu` as the tested feature branch.
2. Have Shiv request a PR containing his unique GPU monitoring
   contribution (currently in `shiv/final-development`) targeting
   your current branch. Review paths, QOS, GPU bindings,
   any monitoring overhead, and verified run logs.
3. Run all Perlmutter tests and Mac smoke/browser checks
   after incorporating his changes.
4. Open or update a PR from `ved/price-rag-16gpu` to `main`;
   reviewers should verify claims and demo behavior.
5. Merge only with the team's approval and passing release
   checks. Then `git pull --ff-only origin main` on other
   collaborators' checkouts.

Do not run `git add .`, force-push, or commit private news
datasets, GPU checkpoints, credentials, or personal backups.

## 6. Suggested 15-minute presentation outline

- **1:30** — research question, datasets, motivation and scope.
- **2:30** — V7 Transformer, FinBERT embeddings,
  six-checkpoint ensemble, data splits and timestamp cutoffs.
- **3:30** — distributed DDP/NCCL, 4/8/16-GPU benchmarks,
  inference scaling, measured utilization and any new
  *completed* depth experiment.
- **2:00** — 2022 validation and frozen 2023 underperformance,
  clear distinction from the 58-day selective paper replay.
- **3:00** — recorded Streamlit demonstration: historical
  account replay, financial scenario tools, dated headline
  evidence and one local Gemma explanation.
- **2:30** — limitations, what did not work, reproducibility,
  cost accounting, and next research directions.

**Final message:** distributed execution succeeded,
the news ablation showed negligible average validation IC gains,
and the V7 historical Top-20 strategy did not generalize to 2023.
These are defensible research findings, not investment advice.
