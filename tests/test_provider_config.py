"""Provider wiring: OpenAI, gpt-5 reasoning parameters, and the offline fallback.

Reasoning is on by default, and these tests pin the two consequences that are easy to
get wrong because both fail silently:

1. A reasoning model accepts only `temperature=1`, and `langchain-openai` *drops* any
   other value rather than raising. So temperature is deliberately not sent at all
   when reasoning is enabled — sending it would be a lie in the code about what the
   provider honours.
2. Reasoning tokens are billed as output tokens and share the answer's budget. Too
   small a budget gets consumed by reasoning and the model returns empty content,
   which would silently degrade every answer to the extractive fallback.
"""
from __future__ import annotations

import pytest

from app.config import PROVIDER_DEFAULTS, REASONING_MODEL_PREFIXES, Settings


def _settings(**kwargs) -> Settings:
    base = {"llm_provider": "openai", "openai_api_key": "sk-test-not-used"}
    return Settings(**{**base, **kwargs})


# ────────────────────────── provider surface ──────────────────────────

def test_openai_is_the_only_configured_provider():
    assert set(PROVIDER_DEFAULTS) == {"openai"}


def test_the_default_model_is_gpt_5_mini():
    assert _settings().chat_model == "gpt-5-mini"


def test_reasoning_is_on_by_default():
    s = _settings()
    assert s.llm_reasoning_effort == "low"
    assert s.reasoning_enabled is True


def test_an_invalid_effort_fails_at_startup_not_mid_conversation():
    with pytest.raises(ValueError):
        _settings(llm_reasoning_effort="hgih")


def test_openai_uses_native_structured_output():
    assert _settings().structured_output_method == "json_schema"


def test_any_openai_compatible_endpoint_is_still_reachable():
    """DeepSeek is gone as a named provider, but the mechanism that served it stays."""
    s = _settings(llm_base_url="https://api.deepseek.com/v1", llm_model="deepseek-chat")
    assert s.base_url == "https://api.deepseek.com/v1"
    assert s.chat_model == "deepseek-chat"


def test_a_removed_provider_gives_a_readable_error():
    """An existing .env can still say deepseek; a raw literal_error is a poor way to
    find that out."""
    with pytest.raises(ValueError, match="not supported"):
        Settings(llm_provider="deepseek")
    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        Settings(llm_provider="deepseek")


def test_no_key_falls_back_to_offline_rather_than_crashing():
    s = Settings(llm_provider="openai", openai_api_key=None)
    assert s.llm_provider == "offline"
    assert s.llm_available is False


# ────────────────────────── gpt-5 parameter handling ──────────────────────────

@pytest.mark.parametrize("model,expected", [
    ("gpt-5-mini", True), ("gpt-5", True), ("gpt-5.1", True),
    ("o1-mini", True), ("o3", True),
    ("gpt-4o-mini", False), ("gpt-4.1", False), ("deepseek-chat", False),
])
def test_reasoning_models_are_recognised(model, expected):
    assert _settings(llm_model=model).is_reasoning_model is expected


def test_reasoning_prefixes_cover_the_gpt_5_family():
    assert "gpt-5" in REASONING_MODEL_PREFIXES


def test_temperature_is_silently_dropped_without_an_explicit_effort():
    """Documents the upstream behaviour this configuration exists to work around."""
    from langchain_openai import ChatOpenAI

    unguarded = ChatOpenAI(model="gpt-5-mini", temperature=0.0,
                           api_key="sk-test-not-used")
    assert unguarded.temperature is None, (
        "upstream no longer drops temperature for gpt-5 — the reasoning_effort "
        "workaround in app/llm.py may be removable"
    )


def test_effort_none_is_the_only_way_to_keep_temperature():
    """Any reasoning at all costs temperature control — which is why the setting is a
    documented trade-off rather than a free win."""
    from langchain_openai import ChatOpenAI

    off = ChatOpenAI(model="gpt-5-mini", temperature=0.0,
                     reasoning_effort="none", api_key="sk-test-not-used")
    assert off.temperature == 0.0

    for effort in ("minimal", "low", "medium", "high"):
        on = ChatOpenAI(model="gpt-5-mini", temperature=0.0,
                        reasoning_effort=effort, api_key="sk-test-not-used")
        assert on.temperature is None, effort


# ────────────────────────── temperature is not faked ──────────────────────────

def test_temperature_applies_only_when_reasoning_is_off():
    assert _settings(llm_reasoning_effort="none").temperature_applies is True
    assert _settings(llm_reasoning_effort="low").temperature_applies is False
    # A non-reasoning model honours temperature whatever the effort setting says.
    assert _settings(llm_model="gpt-4o-mini",
                     llm_reasoning_effort="low").temperature_applies is True


def test_health_reports_the_temperature_the_provider_will_honour():
    """Reporting temperature=0 while the provider ignores it would be misleading."""
    on = _settings(llm_reasoning_effort="low").describe()
    assert on["temperature"] is None
    assert on["temperature_applies"] is False
    assert "verification" in on["determinism"]

    off = _settings(llm_reasoning_effort="none").describe()
    assert off["temperature"] == 0.0
    assert "temperature=0" in off["determinism"]


# ────────────────────────── the reasoning token budget ──────────────────────────

def test_reasoning_gets_its_own_token_headroom():
    """Reasoning tokens share the answer's budget, so the answer needs its own room."""
    plain = _settings(llm_reasoning_effort="none")
    thinking = _settings(llm_reasoning_effort="low")
    assert plain.effective_max_tokens == plain.llm_max_tokens
    assert thinking.effective_max_tokens == (
        thinking.llm_max_tokens + thinking.llm_reasoning_token_headroom
    )
    assert thinking.effective_max_tokens > plain.effective_max_tokens


def test_the_budget_actually_reaches_the_provider_as_max_completion_tokens():
    from langchain_openai import ChatOpenAI

    m = ChatOpenAI(model="gpt-5-mini", reasoning_effort="low", max_tokens=3200,
                   api_key="sk-test-not-used")
    payload = m._get_request_payload([("human", "hi")])
    # Reasoning models take max_completion_tokens, not max_tokens.
    assert payload.get("max_completion_tokens") == 3200
    assert "temperature" not in payload


def test_empty_content_from_a_spent_budget_is_reported_not_swallowed(caplog):
    """Otherwise the only symptom is 'every answer is suddenly extractive'."""
    import logging

    import app.agent.nodes as nodes

    class SpentResponse:
        text = ""
        usage_metadata = {"input_tokens": 900, "output_tokens": 3200,
                          "total_tokens": 4100,
                          "output_token_details": {"reasoning": 3200}}

    class Stub:
        def invoke(self, _messages):
            return SpentResponse()

    original_settings = nodes.settings
    nodes.settings = _settings(llm_reasoning_effort="low")
    try:
        with caplog.at_level(logging.ERROR):
            text, usage = nodes._llm_text([], purpose="generation",
                                          _model_factory=lambda **_: Stub())
    finally:
        nodes.settings = original_settings

    assert text is None
    assert usage["reasoning_tokens"] == 3200
    assert any("reasoning likely consumed the budget" in r.message.lower()
               or "consumed the budget" in r.getMessage().lower()
               for r in caplog.records), caplog.text


def test_the_factory_sends_effort_for_gpt_5_and_omits_temperature(monkeypatch):
    import app.llm as llm_module

    captured = {}

    def fake_init(**kwargs):
        captured.update(kwargs)

        class Stub:
            temperature = kwargs.get("temperature")
            reasoning_effort = kwargs.get("reasoning_effort")

        return Stub()

    monkeypatch.setattr(llm_module, "get_settings",
                        lambda: _settings(llm_model="gpt-5-mini",
                                          llm_reasoning_effort="low"))
    monkeypatch.setitem(__import__("sys").modules, "langchain.chat_models",
                        type("M", (), {"init_chat_model": staticmethod(fake_init)}))
    llm_module.get_chat_model.cache_clear()
    try:
        llm_module.get_chat_model()
    finally:
        llm_module.get_chat_model.cache_clear()

    assert captured["reasoning_effort"] == "low"
    assert captured["model"] == "gpt-5-mini"
    # Deliberately absent: the provider would ignore it.
    assert "temperature" not in captured
    assert captured["max_tokens"] == 700 + 2500


def test_the_factory_omits_effort_for_a_non_reasoning_model(monkeypatch):
    """Sending reasoning_effort to gpt-4o-mini would be an unknown parameter."""
    import app.llm as llm_module

    captured = {}

    def fake_init(**kwargs):
        captured.update(kwargs)
        return type("Stub", (), {"temperature": kwargs.get("temperature"),
                                 "reasoning_effort": None})()

    monkeypatch.setattr(llm_module, "get_settings",
                        lambda: _settings(llm_model="gpt-4o-mini"))
    monkeypatch.setitem(__import__("sys").modules, "langchain.chat_models",
                        type("M", (), {"init_chat_model": staticmethod(fake_init)}))
    llm_module.get_chat_model.cache_clear()
    try:
        llm_module.get_chat_model()
    finally:
        llm_module.get_chat_model.cache_clear()

    assert "reasoning_effort" not in captured
    assert captured["temperature"] == 0.0


def test_health_reports_the_effort_only_when_it_applies(client):
    body = client.get("/api/v1/health").json()
    cfg = body["provider"]["configured"]
    assert "reasoning_effort" in cfg
    # The suite runs offline, so there is no model and no effort to report.
    assert cfg["llm_available"] is False
    assert cfg["reasoning_effort"] is None
    assert cfg["max_output_tokens"] is None
