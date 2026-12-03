# Node Zero — Real-data programming milestone (V3.1)

This add-on is designed to be **copied into the existing `ved/price-rag-16gpu` branch**.
It does not replace the team's verified `Experiment 011` code, original models,
or historical datasets. It **does not place real stock orders**.

## What actually works now

- Input schema inspection for the old lowercase `node-zero` Experiment 011 datasets.
- Numerical 1-day and 5-day log-return targets, built from historical stock closes.
- Date grouping across AAPL/MSFT, validation of shape and split integrity.
- Conservative **zero** company-edge relation features until verified relation data are added.
- Training through existing `scripts.train_ddp` and output of actual versus predicted close prices.
- Research-only next-open portfolio simulation with explicit SPY benchmark and trading costs.
- Local Streamlit historical-equity/forecast dashboard, optional quote snapshots.
- IPO comparables screen with mandatory minimum sample size.

## Crucial limitations

1. We have **not** accessed your actual Perlmutter data in this environment. Conversion
   is tested on synthetic fixtures. Inspect CSV headers and run validation on cluster.
2. Forecasts are numerical **raw-close** forecasts, not live predictions. If source
   data are split-adjusted or dividend-adjusted, choose a consistent price basis;
   corporate actions can invalidate naive price comparisons.
3. The existing 2022–2023 Experiment 011 splits are small and were designed for
   direction labels; this initial numerical experiment is exploratory.
4. End-of-day predictions are evaluated on next open-to-open returns for the portfolio
   simulator. The model's close-to-close label is NOT the executable strategy return.
5. This converter keeps each split's five-session target **within that split** and
   drops five trailing dates per split. Longer-term sample overlap/leakage and point-in-time
   text evidence require further audits.
6. News is existing cached FinBERT embeddings. A complete **live news → point-in-time
   retrieval → current feature vector → model inference** integration is NOT implemented.
7. Dashboard quote snapshots may be delayed; they are shown separately from old forecasts.
8. IPO sample data are **not supplied**. Without sufficient actual comparable data, the
   screen returns `INSUFFICIENT_EVIDENCE`; no invented buy label.
9. The model does not yet have a trained uncertainty-calibration procedure. Do not
   interpret its raw variance output as a calibrated confidence interval.
10. 16 GPUs are not optimal simply by allocating them; verify strong scaling on
    a larger dataset/model. The tiny Experiment 011 dataset may scale poorly.

## Step-by-step: Mac development & GitHub

```bash
cd ~/Projects/Node-Zero
git switch ved/price-rag-16gpu
git status --short
# Extract nodezero_real_mvp.zip in ~/Downloads, then:
cp ~/Downloads/nodezero_real_mvp/scripts/*.py scripts/
cp ~/Downloads/nodezero_real_mvp/tests/test_real_mvp.py tests/
cp ~/Downloads/nodezero_real_mvp/NODEZERO_REAL_WORKFLOW.md .
cp ~/Downloads/nodezero_real_mvp/requirements-local.txt .
python -m pytest -q tests/test_real_mvp.py tests/test_v3.py
# Stage only new files:
git add scripts/inspect_exp011.py scripts/prepare_exp011_prices.py \
  scripts/evaluate_price_forecasts.py scripts/paper_portfolio.py \
  scripts/quote_snapshot.py scripts/dashboard.py scripts/ipo_scenario.py scripts/paper_decisions.py \
  tests/test_real_mvp.py NODEZERO_REAL_WORKFLOW.md requirements-local.txt
git diff --cached --stat
git commit -m "Add real-data price forecasting, paper portfolio, and research dashboard"
git push origin ved/price-rag-16gpu
```

## On Perlmutter (login node: data inspection/preparation only)

```bash
ssh vkp42@perlmutter.nersc.gov
cd "$SCRATCH/Node-Zero"
git switch ved/price-rag-16gpu
git pull --ff-only
module load pytorch
python -m pytest -q tests/test_real_mvp.py tests/test_v3.py
python -m scripts.inspect_exp011 --root "$SCRATCH/node-zero"
python -m scripts.prepare_exp011_prices \
  --old-base "$SCRATCH/node-zero/data/processed/multimodal/exp011" \
  --history "$SCRATCH/node-zero/data/raw/full_history" \
  --out data/processed/v3_real
```

The final command writes `train.npz`, `val.npz`, `test.npz`. No data are
copied into GitHub. If CSV headers differ, inspect them with:
`head -n 3 "$SCRATCH/node-zero/data/raw/full_history/AAPL.csv"`

**Do not train if preparation fails**; inspect the mismatch. The converter uses
AAPL and MSFT and requires dates for both on all modeling dates.

## Train one GPU — Slurm, not the login node

On the login node:

```bash
salloc -A m4431_g -C gpu -q interactive -N 1 --gpus=1 -t 01:00:00
# When granted, salloc may already be on a compute node.
# If not, start your allocation's compute shell using srun.
module load pytorch
cd "$SCRATCH/Node-Zero"
python -m scripts.train_ddp \
 --train data/processed/v3_real/train.npz \
 --val data/processed/v3_real/val.npz \
 --out runs/v3_real_1gpu --epochs 10 --batch-size 16 \
 --hidden 128 --layers 2 --heads 4 \
 --price-lr 0.0003 --news-lr 0.0001
python -m scripts.evaluate_price_forecasts \
 --checkpoint runs/v3_real_1gpu/best.pt \
 --data data/processed/v3_real/val.npz \
 --out runs/real_forecasts/val_predictions.csv
exit
```

The CSV will contain actual/reference/predicted stock prices, plus a naive
unchanged-price baseline. This is *validation*, not untouched final testing.

## Portfolio vs SPY

The simulator requires `Date`, `Open` price columns in every stock CSV and in
SPY.csv. The original Perlmutter data shown so far includes AAPL/MSFT/AMZN/GOOGL
but **not SPY**. To fetch historical SPY **on your Mac** (with Python `yfinance`):

```bash
cd ~/Projects/Node-Zero
source .venv/bin/activate
python -m pip install yfinance pandas streamlit
mkdir -p runs/market_data
python - <<'PY'
import yfinance as yf
x = yf.Ticker('SPY').history(start='2022-01-01',end='2024-02-01',auto_adjust=False)
if x.empty: raise RuntimeError('No SPY data')
x.reset_index().to_csv('runs/market_data/SPY.csv', index=False)
PY
scp runs/market_data/SPY.csv vkp42@perlmutter.nersc.gov:/pscratch/sd/v/vkp42/Node-Zero/runs/SPY.csv
```

Then, **inside an allocated GPU compute shell or a permitted short CPU job**:

```bash
python -m scripts.paper_portfolio \
 --predictions runs/real_forecasts/val_predictions.csv \
 --history "$SCRATCH/node-zero/data/raw/full_history" \
 --spy runs/SPY.csv \
 --out runs/real_forecasts/val_equity.csv --cost-bps 10 --top-k 1
```

Since only two AAPL/MSFT stocks are in Experiment 011, this is not yet a
credible diversified portfolio. Expand the historical universe before claims.

## Local dashboard (Mac, not Perlmutter)

Copy outputs back from Perlmutter after the training:

```bash
cd ~/Projects/Node-Zero
mkdir -p runs/real_forecasts
scp vkp42@perlmutter.nersc.gov:/pscratch/sd/v/vkp42/Node-Zero/runs/real_forecasts/val_predictions.csv runs/real_forecasts/
scp vkp42@perlmutter.nersc.gov:/pscratch/sd/v/vkp42/Node-Zero/runs/real_forecasts/val_equity.csv runs/real_forecasts/  # if available
python -m scripts.quote_snapshot --tickers AAPL MSFT --out runs/live/quote_snapshot.csv
streamlit run scripts/dashboard.py
```

The dashboard shows historical predicted-vs-actual prices, simulated portfolio
value and dated quote snapshots. The quote feed is NOT an authenticated real-time
exchange feed, and the dashboard does NOT place or automate trades.

## Extending to the true final project

- A point-in-time market data provider with authenticated quotes, market calendars,
  adjustments, delisting/survivorship treatment, and historical per-asset sessions.
- Timestamped and source-cited news/SEC filings, RAG corpus with document **available_at**,
  entity/event extraction, and audit of what a forecast could have known.
- Evidence-grounded relationship graph with historical corporate relationships and
  ablations: no graph vs sector vs competition/supply-chain.
- Daily after-close scheduled inference using updated market/news features, retraining
  cadence, drift detection, and bounded paper order intents.
- Portfolio state engine with cash, shares, fills, position limits, no short selling,
  slippage, risk checks and persistent journal, before optional real brokerage integration.
- Historical IPO dataset and scenario-calibration study; do not claim any hypothetical
  company is a buy without actual IPO terms and tested comparables.
- Multi-seed baselines, embargoed walk-forward out-of-sample tests, transaction costs,
  SPY buy-and-hold, uncertainty/calibration, and timestamp leakage unit tests.
- Profiling and scaling on 1/4/8/16 GPUs with fixed global batch; adjust per-GPU batch
  and gradient accumulation, instrument startup, I/O, forward, backward, NCCL and memory.

## Proposed daily paper decisions (strictly unexecuted)

`scripts.paper_decisions` reads a **newly produced as-of-date numerical model forecast**
and a same-day timestamped quote snapshot. It rejects old validation forecasts
as live signals, applies position limits, and writes a JSON file of UNEXECUTED
paper order intents. It does not trade, fill, or connect to a broker.

```bash
python -m scripts.paper_decisions \
 --forecasts runs/live/current_model_forecasts.csv \
 --quotes runs/live/quote_snapshot.csv \
 --out runs/live/paper_proposals.json
```

The required `current_model_forecasts.csv` cannot be generated until the live
market/news preprocessing and trained checkpoint inference are integrated. Do
not rename old historical validation predictions to make this command pass.
