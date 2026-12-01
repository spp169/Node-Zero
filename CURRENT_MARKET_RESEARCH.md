# Current Market & IPO Research — Operational Guide

Updated November 30, 2026. The historical V7 model is **frozen at 2023**;
the 2026 research features do NOT turn it into a 2026 trading predictor.

## Current Market Research (new sidebar page)

The optional page `scripts/pages/5_Current_Market_Research.py` makes on-demand
internet requests only when the user clicks **Refresh market evidence**.

On a Mac with internet access and a Python environment:

```bash
cd ~/Projects/Node-Zero/nodezero-demo
git pull --ff-only origin ved/price-rag-16gpu
source .venv/bin/activate
python -m pip install -r requirements-demo.txt -r requirements-research.txt
python scripts/check_demo.py
python -m streamlit run scripts/Node_Zero.py --server.port 8505
```

Data retrieval: `yfinance.Ticker(symbol).history(period="3mo",
auto_adjust=True)` fetches observed adjusted daily closes.
SPY and QQQ are separate *market proxies*; these are NOT live
broker-executable quotes. The page computes observed 5- and
20-session percentage changes, trailing annualized volatility and
a 100-indexed comparison of overlapping dates. It stamps the
**UTC retrieval time** and the **latest price-bar date**.

Recent headlines come from `Ticker.get_news(count=20)`; if Yahoo
does not return usable dated linked headlines, the application
attempts Google News RSS for the selected symbol. Provider and
source-reported publication date are shown beside every link.
A news-feed failure is clearly displayed, never filled with
an invented headline. Only headline text and source URLs are used,
and original article bodies are not verified.

Gemma 3 1B, via Ollama on **localhost** (if installed), can synthesize
the exact observed metrics and the dated headline titles. The
optional hypothetical business event is labeled unverified. The
LLM should explain *possible* bullish and bearish mechanisms,
differentiate news assertions from established facts, and explain
missing evidence. It is not a quantified prediction or trading
recommendation. Users should check citations manually.

The page works offline **until** users click Refresh; in an
offline/blocked-network environment it displays a clear
fetch error and does not substitute fake current prices.
Financial-provider rate limits and data licensing apply.
Do not run internet downloads or host public web services
on Perlmutter compute nodes.

## Financial Intelligence (existing sidebar page)

**Headline Scenarios:** All 2023 V7 stock symbols are selectable,
along with a custom manually entered symbol. The deterministic
keyword/relationship map is *not* a trained company impact model.
To reason qualitatively about an unusual hypothetical event
(e.g., a shift from NVIDIA to Google TPU equipment), click
**Explain hypothetical headline with local Gemma** after submitting
the scenario. That explanation remains unverified; for *current*
sourced news and quotes use the dedicated Current Market Research
page.

**IPO Valuation Scenarios:** Enter a company name, price, annual
revenue, equity valuation and growth information if actually known.

**New issuer-evidence workflow (December 1):** Under the IPO tab,
`Fetch recent and historical issuer headlines` makes two explicit
Google News RSS searches: the most recent 30 days and an editable
older date range. These searches use the **company's name**, not its
stock symbol, and show publisher-reported publication dates and
links. When a local `demo_data/research_documents.jsonl` export is
installed, the app also searches matching issuer names in its
2010–2023 headline-only archive within the selected range. That
archive is limited to the original 125-stock corpus and does not
guarantee coverage for new IPO issuers. Google News RSS is not a
comprehensive historical source and may return no older records.
No article body is retrieved or independently verified.

For a **listed** issuer, enter its actual public symbol in
`Public stock ticker, only if already listed` and use
`Fetch observed post-listing stock data`. The application shows
observed adjusted closes, short returns and the latest trading
date; those data were not available to hypothetical pre-IPO
investors. For an **unlisted future IPO**, leave the ticker blank.
The IPO form also links to the SEC EDGAR search so users can
independently check registration statements and share counts.

When you press `Explain IPO scenarios using local Gemma`, the
application supplies the existing valuation assumptions, fetched
issuer headlines, and (if requested) post-listing market data.
If you have not fetched news, the model receives no news evidence.
Gemma's text remains an **unverified synthesis**, not an audited
filing interpretation, future-return distribution, or a buy/sell
recommendation. The displayed mathematical scenario table is
authoritative over any figures the language model misstates.

**Usability corrections:** The Headline Scenario `Enter stock ticker`
field is now always editable and overrides the dropdown when it
contains text. The IPO chart uses a real zero baseline, formats
equity valuations in $ millions, and warns when an enormous
starting price-to-sales multiple (e.g., from confusing millions
with billions) mechanically makes all three outcomes negative.

The module computes P/S and offers adjustable **Bear, Base, Bull**
future assumptions. These are user-controlled sensitivities using:

    Future scenario revenue = Initial annual revenue × (1 + growth)^years
    Future scenario valuation = Future scenario revenue × assumed P/S
    Scenario change = Future scenario valuation / initial valuation − 1

The default growth/multiple assumptions are hypothetical examples,
not market estimates. Real IPO outcomes also depend on timing,
shares outstanding, dilution, debt, profit, liquidity and demand.
Local Gemma can explain the three **assumed** outcomes, but
cannot generate reliable IPO up/down probabilities from the frozen V7.

**Anthropic example:** Official issuer and SEC records show
Anthropic (ANT) began Nasdaq trading November 19, 2026, after an
$83 offer. It is now a newly listed stock rather than an
unlisted future IPO. Use ANT in Current Market Research for
recent observations; do NOT claim the 2023 V7 model covers ANT.
Source: https://www.anthropic.com/news/anthropic-prices-initial-public-offering
and https://www.sec.gov/Archives/edgar/data/2130357/000162828026075973/ant-20261119.htm.

**Google TPUs versus NVIDIA:** Anthropic's official announcements
describe a *multi-hardware* strategy (Google TPUs, AWS Trainium
and NVIDIA GPUs), not a confirmed full replacement of NVIDIA.
Source: https://www.anthropic.com/news/google-broadcom-partnership-compute.
Treat one-sided claims about a supplier being replaced as unverified
until checked against original documents.

## Scientific claims and limitations

- No source verifies every present-day event; news feeds can omit
  articles. "No headlines found" does not mean "nothing happened."
- Price rises, bearish analyst opinions and positive wording
  do not establish causation or profitable next-day returns.
- A comparative rank, sentiment label or scenario multiple
  is **not** an investment probability or personal trade signal.
- A credible IPO buy/sell predictor would require a new
  point-in-time IPO dataset, multiple historical vintages,
  out-of-sample backtesting and proper uncertainty calibration.
- For release QA, run `python -m pytest tests -q` and
  `python scripts/check_demo.py`; then manually check the
  current-market page's real external fetch on the Mac.
