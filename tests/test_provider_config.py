"""Provider wiring: OpenAI, gpt-5 parameter handling, and the offline fallback.

The gpt-5 tests exist because the failure mode is silent. `langchain-openai` does not
raise when you pass `temperature=0` to a reasoning model — it *drops the parameter*.
Every answer would then be sampled, and the determinism the grounding story rests on
would be gone with nothing in the logs to say so.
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


def test_effort_none_keeps_temperature_in_force():
    from langchain_openai import ChatOpenAI

    guarded = ChatOpenAI(model="gpt-5-mini", temperature=0.0,
                         reasoning_effort="none", api_key="sk-test-not-used")
    assert guarded.temperature == 0.0
    assert guarded.reasoning_effort == "none"


def test_the_factory_sends_effort_for_gpt_5_and_keeps_temperature(monkeypatch):
    import app.llm as llm_module

    captured = {}

    def fake_init(**kwargs):
        captured.update(kwargs)

        class Stub:
            temperature = kwargs.get("temperature")
            reasoning_effort = kwargs.get("reasoning_effort")

        return Stub()

    monkeypatch.setattr(llm_module, "get_settings",
                        lambda: _settings(llm_model="gpt-5-mini"))
    monkeypatch.setitem(__import__("sys").modules, "langchain.chat_models",
                        type("M", (), {"init_chat_model": staticmethod(fake_init)}))
    llm_module.get_chat_model.cache_clear()
    try:
        llm_module.get_chat_model()
    finally:
        llm_module.get_chat_model.cache_clear()

    assert captured["reasoning_effort"] == "none"
    assert captured["temperature"] == 0.0
    assert captured["model"] == "gpt-5-mini"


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
