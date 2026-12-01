"""Transparent, deterministic scenario research for a PAPER trading demo.

Not a trained market-impact predictor; no external news feeds or broker calls.
All industry and relationship claims are hypotheses for review, not learned edges.
"""
from __future__ import annotations
from datetime import date
from typing import Optional
import math
import re

COMPANIES = {
    "NVDA": ("NVIDIA", "Semiconductors / AI infrastructure"),
    "AMD": ("AMD", "Semiconductors / AI infrastructure"),
    "INTC": ("Intel", "Semiconductors / AI infrastructure"),
    "MSFT": ("Microsoft", "Cloud / enterprise software"),
    "GOOGL": ("Alphabet", "Cloud / advertising"),
    "AMZN": ("Amazon", "Cloud / retail"),
    "AAPL": ("Apple", "Consumer technology"),
    "TSLA": ("Tesla", "Automotive / energy"),
    "WMT": ("Walmart", "Retail"),
    "COST": ("Costco", "Retail"),
    "JPM": ("JPMorgan", "Financial services"),
    "BAC": ("Bank of America", "Financial services"),
    "XOM": ("ExxonMobil", "Energy"),
    "CVX": ("Chevron", "Energy"),
}
# Interpret these as *possible channels*, not proven or static causal relations.
RELATIONS = {
    "NVDA": {"AMD": "competing chip supplier", "INTC": "competing chip supplier", "MSFT": "potential AI infrastructure customer", "AMZN": "potential AI infrastructure customer", "GOOGL": "potential AI infrastructure customer"},
    "AMD": {"NVDA": "competing chip supplier", "INTC": "competing chip supplier", "MSFT": "potential AI infrastructure customer"},
    "MSFT": {"GOOGL": "cloud/AI competitor", "AMZN": "cloud competitor", "NVDA": "possible chip supplier", "AAPL": "possible device/software ecosystem competitor"},
    "GOOGL": {"MSFT": "cloud/AI competitor", "AMZN": "cloud competitor"},
    "AAPL": {"GOOGL": "consumer platform competitor", "MSFT": "possible device/software ecosystem competitor"},
    "TSLA": {},
    "XOM": {"CVX": "energy-sector peer"},
    "CVX": {"XOM": "energy-sector peer"},
}
POSITIVE = ("beat", "beats", "record profit", "growth", "strong demand", "upgrade", "wins contract", "partnership", "approval", "raises guidance", "higher revenue", "breakthrough", "launches")
NEGATIVE = ("miss", "misses", "lawsuit", "recall", "downgrade", "cuts guidance", "decline", "weak demand", "layoffs", "investigation", "loss", "ban", "shortage")


# These aliases are used ONLY to flag mismatched headline selections;
# company identification is not an entity-recognition model.
ALIASES = {
    "NVDA": ("nvidia", "nvda"),
    "AAPL": ("apple", "aapl"),
    "MSFT": ("microsoft", "msft"),
    "AMD": ("amd", "advanced micro devices"),
    "INTC": ("intel", "intc"),
    "GOOGL": ("alphabet", "google", "googl"),
    "AMZN": ("amazon", "amzn"),
    "TSLA": ("tesla", "tsla"),
    "WMT": ("walmart", "wmt"),
    "COST": ("costco", "cost"),
    "JPM": ("jpmorgan", "jp morgan", "jpm"),
    "BAC": ("bank of america", "bac"),
    "XOM": ("exxonmobil", "exxon", "xom"),
    "CVX": ("chevron", "cvx"),
}


def identify_named_companies(headline: str) -> list[str]:
    """Detect a small, transparent dictionary of explicit company names."""
    found = set()
    for ticker, aliases in ALIASES.items():
        for name in aliases:
            if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", headline, re.I):
                found.add(ticker)
                break
    return sorted(found)


def analyze_news(headline: str, primary_ticker: str, published_at: str, forecast_return: Optional[float] = None, cutoff: Optional[str] = None) -> dict:
    headline = headline.strip()
    primary_ticker = primary_ticker.upper().strip()
    if len(headline) < 12:
        raise ValueError("Provide a substantive headline, not just a ticker.")
    if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,9}", primary_ticker):
        raise ValueError("Enter a valid stock ticker (1–10 characters).")
    published = date.fromisoformat(published_at)
    asof = date.fromisoformat(cutoff) if cutoff else date.today()
    if published > asof:
        raise ValueError("News date is later than the analysis cutoff: future-information leakage.")
    text = headline.lower()
    positive = [x for x in POSITIVE if x in text]
    negative = [x for x in NEGATIVE if x in text]
    if positive and not negative:
        sentiment = "Positive wording detected"
        polarity = 1
    elif negative and not positive:
        sentiment = "Negative wording detected"
        polarity = -1
    else:
        sentiment = "Mixed/unknown wording"
        polarity = 0
    # User-entered numbers are never a validated model forecast.
    # Date checks prevent a historical scenario from sounding like a
    # current signal, even if the user provides a numerical assumption.
    signal = "ABSTAIN — NO VALIDATED FORECAST"
    if forecast_return is not None:
        if not math.isfinite(forecast_return):
            raise ValueError("Return assumption must be finite.")
        if asof != published or asof != date.today():
            signal = "HISTORICAL SCENARIO ONLY — NOT A CURRENT TRADE SIGNAL"
        elif forecast_return > 0.01:
            signal = "HYPOTHETICAL POSITIVE-RETURN ASSUMPTION — NOT A MODEL SIGNAL"
        elif forecast_return < -0.01:
            signal = "HYPOTHETICAL NEGATIVE-RETURN ASSUMPTION — NOT A MODEL SIGNAL"
        else:
            signal = "HYPOTHETICAL NEAR-ZERO-RETURN ASSUMPTION — NOT A MODEL SIGNAL"
    company, industry = COMPANIES.get(
        primary_ticker, (primary_ticker, "Unclassified / manually entered ticker")
    )
    named_companies = identify_named_companies(headline)
    is_named = primary_ticker in named_companies
    affected = [{
        "ticker": primary_ticker,
        "company": company,
        "industry": industry,
        "channel": "Named in headline" if is_named else "User-selected ticker; direct connection not confirmed",
        "possible_effect": (
            "Possible positive context, not a price prediction"
            if polarity > 0 and is_named else
            "Possible negative context, not a price prediction"
            if polarity < 0 and is_named else
            "Uncertain / no verified impact"
        ),
    }]
    for ticker, relation in RELATIONS.get(primary_ticker, {}).items():
        affected.append({"ticker": ticker, "company": COMPANIES[ticker][0],
                         "industry": COMPANIES[ticker][1], "channel": relation,
                         "possible_effect": "Mixed/uncertain — competing and industry-wide effects may offset"})
    return {"headline": headline, "published_at": published_at, "cutoff": str(asof),
            "selected_ticker": primary_ticker,
            "recognized_companies_in_headline": named_companies,
            "selected_ticker_named_in_headline": is_named,
            "company": company, "industry": industry,
            "text_sentiment": sentiment, "matched_positive_terms": positive,
            "matched_negative_terms": negative, "affected": affected, "paper_signal": signal,
            "reason": ("This is a keyword and hand-curated relationship *scenario*, not measured return impact. "
                       "A company relationship suggests an exposure channel, not a signed stock-price effect. "
                       "The optional return assumption is provided by the user; Node Zero does not verify it, "
                       "and no buy/sell signal is inferred from these inputs."),
            "evidence": "User-supplied headline and date only; no source has been independently verified."}


def analyze_ipo(company: str, industry: str, offer_price: Optional[float], annual_revenue: Optional[float], valuation: Optional[float], growth_pct: Optional[float]) -> dict:
    company = company.strip()
    if not company:
        raise ValueError("Company name is required.")
    inputs = {}
    for label, val in (("offer_price", offer_price), ("revenue", annual_revenue), ("valuation", valuation), ("revenue_growth_pct", growth_pct)):
        if val is not None and not math.isfinite(val):
            raise ValueError(f"{label} must be finite")
        inputs[label] = val
    for label in ("offer_price", "revenue", "valuation"):
        if inputs[label] is not None and inputs[label] <= 0:
            raise ValueError(f"{label} must be positive")
    ratio = valuation / annual_revenue if valuation is not None and annual_revenue is not None else None
    issues = []
    if valuation is None: issues.append("Missing implied equity valuation")
    if annual_revenue is None: issues.append("Missing revenue and valuation multiple")
    if offer_price is None: issues.append("Missing proposed offering price")
    if growth_pct is None: issues.append("Missing historical revenue growth")
    return {"company": company, "industry": industry, "price_to_sales": ratio,
            "information_gaps": issues, "assessment": "WATCH / RESEARCH — NO AUTOMATIC IPO BUY/SELL",
            "reason": "Pricing, valuation, financial statements, dilution, profitability, lockups, market conditions and historical comparable IPO outcomes must be checked. A private issuer has no ordinary historical public-stock sequence.",
            "evidence": "Only manually provided inputs; no prospectus or real-time listing data verified.",
            "user_inputs": inputs}


def project_ipo_scenarios(
    annual_revenue: float,
    initial_equity_valuation: float,
    revenue_growth_pct: dict[str, float],
    future_price_to_sales: dict[str, float],
    years: int = 1,
    offer_price: Optional[float] = None,
) -> list[dict]:
    """Illustrative bull/base/bear arithmetic, NOT future-return predictions.

    The user provides all rates and multiples. Revenue multiples are
    applied to forecast *scenario* revenue, and dilution/debt changes
    are deliberately unmodeled. Not valid for a model buy/sell signal.
    """
    if (not math.isfinite(annual_revenue) or annual_revenue <= 0 or
            not math.isfinite(initial_equity_valuation) or
            initial_equity_valuation <= 0):
        raise ValueError("Enter positive finite revenue and initial equity valuation.")
    if isinstance(years, bool) or not isinstance(years, int) or not 1 <= years <= 5:
        raise ValueError("Scenario horizon must be between 1 and 5 years.")
    if offer_price is not None and (
        not math.isfinite(offer_price) or offer_price <= 0
    ):
        raise ValueError("Offer price must be positive if supplied.")

    expected = {"Bear", "Base", "Bull"}
    if set(revenue_growth_pct) != expected or set(future_price_to_sales) != expected:
        raise ValueError("Supply Bear, Base and Bull assumptions.")
    results = []
    for name in ("Bear", "Base", "Bull"):
        growth = float(revenue_growth_pct[name])
        multiple = float(future_price_to_sales[name])
        if not math.isfinite(growth) or growth <= -100 or growth > 1000:
            raise ValueError(f"{name} annual revenue-growth assumption is invalid.")
        if not math.isfinite(multiple) or multiple <= 0 or multiple > 1000:
            raise ValueError(f"{name} future price-to-sales assumption is invalid.")
        future_revenue = annual_revenue * (1 + growth / 100.0) ** years
        assumed_future_equity_value = future_revenue * multiple
        scenario_return_pct = (
            (assumed_future_equity_value / initial_equity_valuation) - 1
        ) * 100.0
        results.append({
            "scenario": name,
            "horizon_years": years,
            "assumed_annual_revenue_growth_pct": growth,
            "assumed_future_price_to_sales": multiple,
            "scenario_revenue_usd": future_revenue,
            "scenario_equity_value_usd": assumed_future_equity_value,
            "scenario_change_vs_offer_valuation_pct": scenario_return_pct,
            "implied_price_usd_if_no_dilution": (
                offer_price * (1 + scenario_return_pct / 100)
                if offer_price is not None else None
            ),
            "measured_prediction": False,
        })
    return results
