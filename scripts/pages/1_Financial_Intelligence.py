"""Node Zero financial scenario analysis: clearly separated from V7 inference."""
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st

SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from intelligence_engine import COMPANIES, analyze_news, analyze_ipo, project_ipo_scenarios
from local_gemma import ask_local_market_research
from current_market_data import fetch_market_research, validate_ticker
from ipo_news_research import fetch_issuer_news, load_local_ipo_headlines, validate_window
from ui_style import apply_theme


@st.cache_data(show_spinner=False)
def historical_tickers() -> tuple[str, ...]:
    """Ticker universe genuinely observed in the frozen V7 2023 CSV."""
    path = ROOT / "demo_data/v7_frozen_2023/ensemble_rank.csv"
    if not path.exists():
        return ()
    df = pd.read_csv(path, usecols=["ticker"], dtype={"ticker": str})
    return tuple(sorted(df["ticker"].dropna().str.upper().unique()))


def optional_amount(value: str):
    """Parse standard thousands separators without inventing defaults."""
    clean = value.strip().replace(",", "")
    if not clean:
        return None
    return float(clean)


st.set_page_config(
    page_title="Node Zero | Financial Intelligence",
    page_icon="📰",
    layout="wide",
)
apply_theme()
st.title("Financial Intelligence")
st.caption(
    "Transparent headline and IPO scenarios · Inputs are user supplied · "
    "No verified current price forecasts"
)

news, ipo = st.tabs(["Headline Scenarios", "IPO Valuation Scenarios"])

with news:
    st.subheader("Headline Scenario Analysis")
    st.write(
        "Explore the wording of a supplied financial headline and possible "
        "economic relationships. This is **not** a news-verification tool, "
        "FinBERT inference, a validated cross-company impact model, or a "
        "buy/sell predictor."
    )

    headline = st.text_area(
        "News text",
        placeholder="Example: NVIDIA raises guidance following strong AI accelerator demand",
        height=110,
    )
    universe = historical_tickers()
    symbols = sorted(set(COMPANIES) | set(universe))
    other = "Other ticker (manual entry)"
    choices = symbols + [other]

    left, middle, right = st.columns(3)
    selected = left.selectbox(
        "Primary affected company",
        choices,
        index=choices.index("NVDA") if "NVDA" in choices else 0,
        format_func=lambda value: (
            f"{value} — {COMPANIES[value][0]}" if value in COMPANIES else value
        ),
        key="nz_headline_primary_ticker",
    )
    custom = st.text_input(
        "Enter stock ticker",
        placeholder="Type any ticker (e.g. ANT), or leave blank to use the dropdown",
        help="Always editable. A typed ticker overrides the dropdown selection. "
             "No need to select Other first. This does not create a V7 model forecast.",
        key="nz_headline_manual_ticker",
    )
    ticker = custom.strip().upper() if custom.strip() else (
        "" if selected == other else selected
    )
    if custom.strip():
        st.caption(
            f"Using manually entered ticker **{ticker}**, regardless of "
            "the dropdown selection above."
        )
    elif selected == other:
        st.info("Enter a ticker in the text field to analyze this scenario.")

    published = middle.date_input("News publication date", value=date.today())
    cutoff = right.date_input("Analysis cutoff (no future news)", value=date.today())

    if ticker in universe:
        st.caption(
            f"{ticker} appears in the frozen 2023 V7 research universe. "
            "For its actual historical ensemble ranking, open "
            "**Historical AI Research Assistant** in the sidebar."
        )
    else:
        st.caption(
            f"No frozen V7 test-universe coverage has been established for "
            f"{ticker or 'the selected ticker'}. Scenario interpretation "
            "does not create a trained forecast for it."
        )
    st.caption(
        f"Searchable ticker list: {len(universe)} stocks observed in the "
        "2023 model dataset, plus curated company examples. "
        "Use the manual entry for other tickers. "
        "Related-company effects are hypotheses, never signed price predictions."
    )

    st.caption(
        "Optional numerical input is a user-entered scenario assumption, "
        "**not** an actual model forecast. Leave blank for wording analysis."
    )
    forecast_str = st.text_input(
        "Hypothetical 1-day return assumption (decimal, optional)",
        placeholder="Example: 0.012 for an assumed +1.2% (not a measured forecast)",
    )
    inputs = (headline.strip(), ticker, published.isoformat(),
              cutoff.isoformat(), forecast_str.strip())
    if st.button("Analyze news", type="primary"):
        # Clear old outcomes even if the latest submission is invalid.
        st.session_state.pop("nz_news_result", None)
        st.session_state.pop("nz_news_inputs", None)
        try:
            forecast = optional_amount(forecast_str)
            result = analyze_news(
                headline, ticker, published.isoformat(),
                forecast, cutoff.isoformat(),
            )
            st.session_state["nz_news_result"] = result
            st.session_state["nz_news_inputs"] = inputs
        except (ValueError, TypeError) as exc:
            st.error(str(exc))

    result = (
        st.session_state.get("nz_news_result")
        if st.session_state.get("nz_news_inputs") == inputs else None
    )
    if result:
        st.markdown("### Headline Scenario Results")
        st.info(result["paper_signal"])
        if (
            result["recognized_companies_in_headline"]
            and not result["selected_ticker_named_in_headline"]
        ):
            st.warning(
                "The selected ticker is not among the companies directly "
                "recognized in this headline. Recognized: "
                + ", ".join(result["recognized_companies_in_headline"])
                + ". No direct impact on the selected ticker is established."
            )

        a, b, c = st.columns(3)
        a.metric("Selected company", result["company"])
        with b:
            st.markdown("**Industry classification**")
            st.write(result["industry"])
        with c:
            st.markdown("**Headline wording assessment**")
            st.write(result["text_sentiment"])
        st.write(
            "**Detected wording:**",
            ", ".join(
                result["matched_positive_terms"] +
                result["matched_negative_terms"]
            ) or "No predefined polarity terms recognized",
        )
        st.write("**Possible relationships (not measured impact):**")
        st.dataframe(pd.DataFrame(result["affected"]), hide_index=True, width="stretch")
        st.write("**Interpretation limits:**", result["reason"])
        st.write("**Source status:**", result["evidence"])
        st.caption(
            f"User-reported publication date: {result['published_at']} · "
            f"Analysis cutoff: {result['cutoff']}"
        )
        st.download_button(
            "Export headline scenario as JSON",
            data=json.dumps(result, indent=2),
            file_name="nodezero_headline_scenario.json",
            mime="application/json",
        )
        st.markdown("#### Optional Gemma business-impact interpretation")
        st.caption(
            "Use this for deeper semantic reasoning about a manually entered "
            "headline (e.g. switching from NVIDIA GPUs to Google TPUs). "
            "The headline is still unverified; no current market news "
            "or price quotes are automatically included on this page."
        )
        if st.button("Explain hypothetical headline with local Gemma"):
            evidence = {
                "ticker": result["selected_ticker"],
                "data_source": "User-entered, unverified scenario text",
                "user_hypothetical_headline": result["headline"],
                "retrieved_at_utc": result["cutoff"],
                "news": [],
                "v7_prediction_available": False,
                "is_live_tick_feed": False,
            }
            try:
                with st.spinner("Gemma is identifying hypothetical business channels..."):
                    reply = ask_local_market_research(
                        "Discuss potential direct and indirect competitive, "
                        "customer, supplier, and broader AI-infrastructure "
                        "business implications. Explain what market evidence "
                        "is missing. Do not make a buy/sell instruction.",
                        evidence,
                    )
                st.markdown("##### Experimental Gemma scenario interpretation")
                st.write(reply)
                st.caption(
                    "This is a qualitative scenario from a locally run LLM, "
                    "not a fact-checked event or price-impact forecast. "
                    "See Current Market Research for dated external evidence."
                )
            except RuntimeError as exc:
                st.error(str(exc))


with ipo:
    st.subheader("IPO Valuation Scenario")
    st.write(
        "Enter hypothetical or independently documented offering figures. "
        "This calculator identifies valuation multiples and data gaps; "
        "it does not retrieve IPO filings or predict an IPO's return."
    )
    company = st.text_input("IPO company", placeholder="Company name from a filing")
    industry = st.selectbox(
        "Industry",
        ["AI / software", "Semiconductors", "Consumer", "Healthcare",
         "Financial services", "Other"],
    )
    price_str = st.text_input("Offer price per share ($), optional")
    revenue_str = st.text_input("Annual revenue ($), optional")
    val_str = st.text_input("Implied equity valuation ($), optional")
    growth_str = st.text_input("Revenue growth (%), optional")
    st.caption(
        "For a real issuer, confirm the registration statement, share count "
        "and financial figures in original SEC filings; the scenario inputs "
        "here are not automatically extracted or verified."
    )
    st.link_button(
        "Search official SEC EDGAR filings",
        "https://www.sec.gov/edgar/search/",
    )
    st.warning(
        "Headline search is unverified third-party evidence. Search providers "
        "can return misleading, unrelated, duplicate or incorrectly dated "
        "results. A headline mentioning an IPO, ticker or offer price "
        "does NOT establish that an offering occurred. Verify an issuer's "
        "listing and reported terms against original SEC filings and "
        "exchange records before presenting them as facts."
    )
    st.markdown("#### Company history and recently published news")
    st.caption(
        "Search source-linked headlines about the named issuer, including "
        "a historical date range and the latest 30 days. This can work "
        "before an IPO, when no listed-stock ticker exists. Source-reported "
        "dates are not independently audited and search results are not a "
        "complete news archive."
    )
    old_a, old_b = st.columns(2)
    historic_start = old_a.date_input(
        "Older-news start",
        value=date.today() - timedelta(days=365),
        key="nz_ipo_old_start",
    )
    historic_end = old_b.date_input(
        "Older-news end",
        value=date.today() - timedelta(days=31),
        key="nz_ipo_old_end",
    )
    news_key = (company.strip().casefold(),
                historic_start.isoformat(), historic_end.isoformat())
    if st.button("Fetch recent and historical issuer headlines"):
        st.session_state.pop("nz_ipo_news", None)
        try:
            if not company.strip():
                raise ValueError("Enter the issuer's name before fetching news.")
            validate_window(historic_start, historic_end)
            now = datetime.now(timezone.utc)
            recent_start = (now - timedelta(days=30)).date()
            recent = []
            older = []
            local = []
            errors = []
            try:
                recent = fetch_issuer_news(
                    company.strip(), recent_start, now.date(),
                    retrieved_at=now,
                )["headlines"]
            except RuntimeError as exc:
                errors.append("Recent news: " + str(exc))
            try:
                older = fetch_issuer_news(
                    company.strip(), historic_start, historic_end,
                    retrieved_at=now,
                )["headlines"]
            except RuntimeError as exc:
                errors.append("Older news: " + str(exc))
            try:
                local = load_local_ipo_headlines(
                    ROOT / "demo_data/research_documents.jsonl",
                    company.strip(), historic_start, historic_end,
                )
            except (OSError, ValueError) as exc:
                errors.append("Optional local archive: " + str(exc))
            st.session_state["nz_ipo_news"] = {
                "key": news_key,
                "retrieved_at_utc": now.isoformat(),
                "recent": recent,
                "older": older,
                "local_archive": local,
                "errors": errors,
            }
        except ValueError as exc:
            st.error(str(exc))

    ipo_news = st.session_state.get("nz_ipo_news")
    if ipo_news and ipo_news["key"] != news_key:
        ipo_news = None
    if ipo_news:
        st.caption("Retrieved at UTC: " + ipo_news["retrieved_at_utc"])
        for error in ipo_news["errors"]:
            st.warning(error)
        for label, items in [
            ("Recent issuer headlines (last 30 days)", ipo_news["recent"]),
            ("Older headlines (selected date range)", ipo_news["older"]),
            ("Optional local historical archive (2010–2023)", ipo_news["local_archive"]),
        ]:
            st.markdown(f"**{label}** · {len(items)} found")
            for item in items:
                with st.expander(item["title"]):
                    st.caption(
                        f"Source: {item['publisher']} · "
                        f"Reported date / availability: "
                        f"{item.get('source_reported_day') or item['published_at_utc']}"
                    )
                    st.link_button("Open news source or aggregator", item["url"])
        if not any(ipo_news[key] for key in ("recent", "older", "local_archive")):
            st.info(
                "No dated, linked issuer headlines were returned. "
                "The aggregator may have incomplete historical coverage; "
                "this is not proof that no such reporting exists."
            )

    st.markdown("#### Post-listing observations (optional)")
    public_ticker = st.text_input(
        "Public stock ticker, only if already listed (optional)",
        placeholder="e.g. ANT — leave blank for a future or unlisted IPO",
        key="nz_ipo_public_symbol",
    ).strip().upper()
    if st.button("Fetch observed post-listing stock data"):
        st.session_state.pop("nz_ipo_market", None)
        try:
            valid_symbol = validate_ticker(public_ticker)
            with st.spinner("Retrieving dated price observations and source headlines..."):
                fetched_market = fetch_market_research(valid_symbol)
            st.session_state["nz_ipo_market"] = fetched_market
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
    ipo_market = st.session_state.get("nz_ipo_market")
    if ipo_market and ipo_market.get("ticker") != public_ticker:
        ipo_market = None
    if ipo_market:
        observed = ipo_market["stock"]
        st.caption(
            f"Latest observed adjusted-close bar: {observed['bar_date']} · "
            f"Retrieved UTC: {ipo_market['retrieved_at_utc']}. "
            "These data reflect AFTER listing, not pre-IPO information."
        )
        q1, q2, q3 = st.columns(3)
        q1.metric("Observed adjusted share close", f"${observed['last_adjusted_close']:,.2f}")
        move = observed.get("observed_5_session_change_pct")
        q2.metric("Observed 5-session movement", f"{move:+.2f}%" if move is not None else "N/A")
        q3.metric("Available trading sessions", observed["n_sessions"])
        st.caption(
            "See Current Market Research for a detailed stock/SPY/QQQ "
            "comparison and additional source-linked headlines."
        )

    ipo_inputs = (company.strip(), industry, price_str.strip(),
                  revenue_str.strip(), val_str.strip(), growth_str.strip())

    if st.button("Analyze IPO scenario", type="primary"):
        st.session_state.pop("nz_ipo_result", None)
        st.session_state.pop("nz_ipo_inputs", None)
        try:
            result = analyze_ipo(
                company, industry,
                optional_amount(price_str),
                optional_amount(revenue_str),
                optional_amount(val_str),
                optional_amount(growth_str),
            )
            st.session_state["nz_ipo_result"] = result
            st.session_state["nz_ipo_inputs"] = ipo_inputs
        except (ValueError, TypeError) as exc:
            st.error(str(exc))

    result = (
        st.session_state.get("nz_ipo_result")
        if st.session_state.get("nz_ipo_inputs") == ipo_inputs else None
    )
    if result:
        st.markdown("### IPO Scenario Results")
        st.info(result["assessment"])
        if result["price_to_sales"] is not None:
            st.metric(
                "Implied price-to-sales multiple",
                f"{result['price_to_sales']:.2f}×",
            )
        if result["information_gaps"]:
            st.write("**Missing information:**", "; ".join(result["information_gaps"]))
        st.write("**Interpretation limits:**", result["reason"])
        st.write("**Source status:**", result["evidence"])
        st.download_button(
            "Export IPO scenario as JSON",
            data=json.dumps(result, indent=2),
            file_name="nodezero_ipo_scenario.json",
            mime="application/json",
        )
        st.divider()
        st.markdown("#### Future IPO upside/downside · Hypothetical scenarios")
        st.caption(
            "Enter your own growth and valuation assumptions below. "
            "The calculations do NOT predict the probability of a bull "
            "or bear outcome, verify an IPO prospectus, model dilution, "
            "or provide a personal buy/sell recommendation."
        )
        values = result["user_inputs"]
        rev = values["revenue"]
        equity = values["valuation"]
        if rev is None or equity is None:
            st.info(
                "Provide positive annual revenue and an implied equity "
                "valuation above to calculate future IPO scenarios."
            )
        else:
            initial_ps = equity / rev
            st.metric("Your implied starting valuation / revenue", f"{initial_ps:,.2f}×")
            if initial_ps >= 100:
                st.warning(
                    f"The entered initial valuation implies {initial_ps:,.1f}× "
                    "annual revenue. That is far above the 4×–12× default "
                    "future scenario multiples; this alone can cause nearly "
                    "every scenario to show a large decline. Check whether "
                    "you entered dollars, millions or billions correctly."
                )
            if values["offer_price"] is not None and values["offer_price"] > 10000:
                st.warning(
                    "Your offer price per individual share appears unusually "
                    "large. Verify that you did not enter the total offering "
                    "value where a per-share price was requested."
                )
            st.caption(
                "The future growth rates and P/S multiples below are examples "
                "you can change. They are NOT sourced analyst forecasts. "
                "Changes compare with the initial valuation entered above."
            )
            horizon = st.selectbox("Projection horizon (years)", [1, 2, 3], index=0)
            assumptions = {}
            col_bear, col_base, col_bull = st.columns(3)
            for name, col, initial_growth, initial_ps in [
                ("Bear", col_bear, -10.0, 4.0),
                ("Base", col_base, 20.0, 8.0),
                ("Bull", col_bull, 50.0, 12.0),
            ]:
                with col:
                    st.markdown(f"**{name} scenario**")
                    growth = st.number_input(
                        f"{name} annual revenue growth (%)",
                        min_value=-99.0, max_value=1000.0,
                        value=initial_growth, step=5.0,
                    )
                    ps = st.number_input(
                        f"{name} future price-to-sales (×)",
                        min_value=0.1, max_value=1000.0,
                        value=initial_ps, step=1.0,
                    )
                    assumptions[name] = {"growth": growth, "ps": ps}
            try:
                scenarios = project_ipo_scenarios(
                    annual_revenue=rev,
                    initial_equity_valuation=equity,
                    revenue_growth_pct={
                        name: assumptions[name]["growth"] for name in assumptions
                    },
                    future_price_to_sales={
                        name: assumptions[name]["ps"] for name in assumptions
                    },
                    years=horizon,
                    offer_price=values["offer_price"],
                )
                view = pd.DataFrame(scenarios)
                chart = (
                    alt.Chart(view)
                    .mark_bar(size=65)
                    .encode(
                        x=alt.X("scenario:N", sort=["Bear", "Base", "Bull"], title="Assumption case"),
                        y=alt.Y(
                            "scenario_change_vs_offer_valuation_pct:Q",
                            title="Valuation change relative to initial assumptions (%)",
                            scale=alt.Scale(zero=True),
                        ),
                        tooltip=[
                            alt.Tooltip("scenario:N", title="Scenario"),
                            alt.Tooltip(
                                "scenario_change_vs_offer_valuation_pct:Q",
                                title="Implied change (%)", format=".2f",
                            ),
                        ],
                    )
                    .properties(height=290)
                )
                st.altair_chart(chart, use_container_width=True)
                readable = pd.DataFrame({
                    "Scenario": [row["scenario"] for row in scenarios],
                    "Assumed annual revenue growth": [
                        f"{row['assumed_annual_revenue_growth_pct']:+.0f}%"
                        for row in scenarios
                    ],
                    "Assumed future P/S": [
                        f"{row['assumed_future_price_to_sales']:,.1f}×"
                        for row in scenarios
                    ],
                    "Future revenue (scenario)": [
                        f"${row['scenario_revenue_usd'] / 1e6:,.1f}M"
                        for row in scenarios
                    ],
                    "Future equity value (scenario)": [
                        f"${row['scenario_equity_value_usd'] / 1e6:,.1f}M"
                        for row in scenarios
                    ],
                    "Change vs starting valuation": [
                        f"{row['scenario_change_vs_offer_valuation_pct']:+.2f}%"
                        for row in scenarios
                    ],
                })
                st.dataframe(readable, hide_index=True, width="stretch")
                st.caption(
                    "Valuation changes use user-entered revenue, starting "
                    "equity valuation and assumed future P/S multiples. "
                    "The scenarios do not model dilution, debt or IPO day "
                    "trading dynamics."
                )
                st.warning(
                    "A bull case is not evidence to buy, and a bear case "
                    "is not evidence to sell. The result is entirely "
                    "determined by the assumptions above. Real-world "
                    "returns may differ due to dilution, debt, market "
                    "pricing, listing restrictions and other factors."
                )
                if st.button("Explain IPO scenarios using local Gemma"):
                    ipo_recent_and_old = []
                    if ipo_news:
                        # Reserve places for BOTH new and older evidence:
                        # otherwise eight fresh headlines would crowd out
                        # all historical IPO context in the Gemma prompt.
                        ipo_recent_and_old = (
                            ipo_news["recent"][:3]
                            + ipo_news["older"][:3]
                            + ipo_news["local_archive"][:2]
                            + ipo_news["recent"][3:]
                            + ipo_news["older"][3:]
                            + ipo_news["local_archive"][2:]
                        )
                    if ipo_market:
                        ipo_recent_and_old = (
                            ipo_market.get("news", [])[:2]
                            + ipo_recent_and_old
                        )
                    # Keep citation order consistent with the user's evidence list.
                    deduped = []
                    seen_urls = set()
                    for headline_item in ipo_recent_and_old:
                        source_url = headline_item.get("url", "")
                        if source_url and source_url not in seen_urls:
                            seen_urls.add(source_url)
                            deduped.append(headline_item)
                    evidence = {
                        "ticker": public_ticker or company.strip(),
                        "data_source": (
                            "User-provided IPO valuation assumptions; "
                            "optional source-reported issuer headlines "
                            "and post-listing market data"
                        ),
                        "retrieved_at_utc": (
                            ipo_news.get("retrieved_at_utc") if ipo_news
                            else (ipo_market.get("retrieved_at_utc") if ipo_market else "")
                        ),
                        "ipo_assumptions": {
                            "company": company.strip(),
                            "industry": industry,
                            "annual_revenue_usd": rev,
                            "initial_equity_valuation_usd": equity,
                            "offer_price_per_share_usd": values["offer_price"],
                            "initial_price_to_sales": initial_ps,
                            "horizon_years": horizon,
                            "data_quality": "All valuation inputs supplied by user",
                        },
                        "ipo_scenarios": scenarios,
                        "news": deduped[:8],
                        "stock": ipo_market["stock"] if ipo_market else None,
                        "spy": ipo_market.get("spy") if ipo_market else None,
                        "qqq": ipo_market.get("qqq") if ipo_market else None,
                        "v7_prediction_available": False,
                        "is_live_tick_feed": False,
                    }
                    try:
                        with st.spinner("Gemma is explaining assumptions and risks..."):
                            reply = ask_local_market_research(
                                "Explain the bear/base/bull IPO sensitivity "
                                "using the exact supplied financial units and "
                                "sources. Compare any dated pre-listing and "
                                "recent headlines without treating them as "
                                "independently verified. Distinguish an "
                                "already-listed company from an unlisted "
                                "future issuer. Identify what information "
                                "is missing for a credible investment decision; "
                                "do not predict buy/sell decisions.",
                                evidence,
                            )
                        st.markdown("##### Experimental Gemma IPO explanation")
                        st.write(reply)
                        st.caption(
                            "Gemma may misinterpret monetary units or cite "
                            "headlines incorrectly. Use the scenario table "
                            "above as the arithmetic source of truth; "
                            "open news links to check their claims."
                        )
                    except RuntimeError as exc:
                        st.error(str(exc))
            except ValueError as exc:
                st.error(str(exc))

