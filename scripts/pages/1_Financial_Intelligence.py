"""Node Zero financial scenario analysis: clearly separated from V7 inference."""
from datetime import date
import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from intelligence_engine import COMPANIES, analyze_news, analyze_ipo, project_ipo_scenarios
from local_gemma import ask_local_market_research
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
            st.caption(
                "The following starting numbers are **illustrative scenario "
                "assumptions**, not measured company forecasts. Edit them "
                "for an actual sensitivity analysis."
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
                st.bar_chart(
                    view.set_index("scenario")[
                        ["scenario_change_vs_offer_valuation_pct"]
                    ]
                )
                st.dataframe(
                    view[[
                        "scenario",
                        "assumed_annual_revenue_growth_pct",
                        "assumed_future_price_to_sales",
                        "scenario_equity_value_usd",
                        "scenario_change_vs_offer_valuation_pct",
                    ]].round(2),
                    hide_index=True, width="stretch",
                )
                st.warning(
                    "A bull case is not evidence to buy, and a bear case "
                    "is not evidence to sell. The result is entirely "
                    "determined by the assumptions above. Real-world "
                    "returns may differ due to dilution, debt, market "
                    "pricing, listing restrictions and other factors."
                )
                if st.button("Explain IPO scenarios using local Gemma"):
                    evidence = {
                        "ticker": company.strip(),
                        "data_source": "User-provided IPO scenario assumptions",
                        "ipo_assumptions": {
                            "company": company.strip(),
                            "industry": industry,
                            "revenue_usd": rev,
                            "initial_equity_valuation_usd": equity,
                            "offer_price_usd": values["offer_price"],
                            "horizon_years": horizon,
                        },
                        "ipo_scenarios": scenarios,
                        "news": [],
                        "v7_prediction_available": False,
                        "is_live_tick_feed": False,
                    }
                    try:
                        with st.spinner("Gemma is explaining assumptions and risks..."):
                            reply = ask_local_market_research(
                                "What upside, downside and uncertainties do "
                                "these purely user-defined IPO valuation "
                                "scenarios illustrate? Do not predict a "
                                "buy/sell decision.",
                                evidence,
                            )
                        st.markdown("##### Experimental Gemma IPO explanation")
                        st.write(reply)
                    except RuntimeError as exc:
                        st.error(str(exc))
            except ValueError as exc:
                st.error(str(exc))

