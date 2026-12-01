"""Ensure local Gemma uses only referenced current market evidence."""
import json

from scripts import local_gemma


def test_market_prompt_separates_observed_evidence_and_hypotheses():
    evidence = {
        "ticker": "NVDA",
        "retrieved_at_utc": "2026-11-30T21:00:00+00:00",
        "data_source": "Yahoo Finance via yfinance",
        "stock": {
            "last_adjusted_close": 150.0,
            "observed_20_session_change_pct": -2.5,
            "chart": [{"date": "2026-11-30", "adjusted_close": 150.0}],
        },
        "spy": {"observed_20_session_change_pct": 1.0},
        "news": [
            {"title": "Example headline",
             "published_at_utc": "2026-11-30T15:00:00+00:00",
             "publisher": "Sample",
             "url": "https://example.org/news"}
        ],
        "user_hypothetical_headline": "An AI company shifts TPU demand",
        "v7_prediction_available": False,
    }
    messages = local_gemma.build_market_research_messages(
        "What bullish and bearish channels could explain this?", evidence
    )
    prompt = messages[1]["content"]
    assert '"citation": "[N1]"' in prompt
    assert '"observed_20_session_change_pct": -2.5' in prompt
    assert '"user_hypothetical_headline"' in prompt
    assert '"chart":' not in prompt
    assert "not model predictions" in messages[0]["content"].lower()
    assert "UNVERIFIED hypothetical" in messages[0]["content"]
    assert "buy, sell, or hold" in messages[0]["content"]


def test_local_market_ollama_response_is_actual_api_data(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "message": {"content": "The outcome is unknown."}
            }).encode()

    def fake_open(request, timeout):
        assert request.full_url == "http://127.0.0.1:11434/api/chat"
        body = json.loads(request.data)
        assert body["model"] == "gemma3:1b"
        assert body["stream"] is False
        return FakeResponse()

    monkeypatch.setattr(local_gemma, "urlopen", fake_open)
    assert local_gemma.ask_local_market_research(
        "Research the outlook.", {"ticker": "AAPL", "news": []}
    ) == "The outcome is unknown."
