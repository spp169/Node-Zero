"""Tests for offline historical prompting and localhost Gemma integration."""
import json
from urllib.error import URLError

import pytest

from scripts import local_gemma


def evidence():
    return [{
        "title": "Example historical headline",
        "source_reported_date": "2023-04-03",
        "source_url": "https://example.org/story",
        "publisher": "Example source",
        "evidence_type": "headline_only",
    }]


def test_prompt_uses_selected_date_rank_and_only_supplied_headlines():
    messages = local_gemma.build_messages(
        "nvda", "2023-04-04", 0.74,
        "What information was available?", evidence(),
    )
    assert messages[0]["role"] == "system"
    prompt = messages[1]["content"]
    assert '"ranking_score": 0.74' in prompt
    assert '"ticker": "NVDA"' in prompt
    assert '"historical_signal_date": "2023-04-04"' in prompt
    assert '"source_url": "https://example.org/story"' in prompt
    assert "No calibrated one-day" in prompt
    assert "Do not advise buying, selling, or holding" in messages[0]["content"]
    assert "DOES NOT measure risk, stability" in messages[0]["content"]
    assert "headlines only" in messages[1]["content"].lower()


def test_invalid_rank_rejected():
    with pytest.raises(ValueError):
        local_gemma.build_messages("AAPL", "2023-04-04", 2.0, "Question", [])


def test_local_api_request_and_answer(monkeypatch):
    recorded = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "message": {"content": "The evidence is limited."}
            }).encode("utf-8")

    def fake_open(request, timeout):
        recorded["url"] = request.full_url
        recorded["body"] = json.loads(request.data)
        recorded["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(local_gemma, "urlopen", fake_open)
    answer = local_gemma.ask_local_gemma(
        "NVDA", "2023-04-04", 0.5, "Research question", []
    )
    assert answer == "The evidence is limited."
    assert recorded["url"] == "http://127.0.0.1:11434/api/chat"
    assert recorded["body"]["model"] == "gemma3:1b"
    assert recorded["body"]["stream"] is False


def test_missing_ollama_has_explanatory_error(monkeypatch):
    def fake_open(*args, **kwargs):
        raise URLError("connection refused")

    monkeypatch.setattr(local_gemma, "urlopen", fake_open)
    with pytest.raises(RuntimeError, match="Cannot connect to local Ollama"):
        local_gemma.ask_local_gemma("AAPL", "2023-04-04", 0.5, "Question", [])
