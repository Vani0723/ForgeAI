"""Free-tier fallback: a model that hits its daily quota is skipped and the next model answers."""
import json

import pytest

import forge.llm as llm_mod
from forge.config import Settings
from forge.llm import LLM, Budget, DailyLimitReached


class FakeResp:
    def __init__(self, status: int, body: dict | str, headers: dict | None = None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = body if isinstance(body, str) else ""

    def json(self):
        return self._body


def ok(content: str) -> FakeResp:
    return FakeResp(200, {"choices": [{"message": {"content": content}}],
                          "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


DAILY = FakeResp(429, "Rate limit reached for model: tokens per day (TPD): Limit 200000", {"retry-after": "3600"})


MINUTE = FakeResp(429, "Rate limit reached for model: tokens per minute (TPM): Limit 8000. Please try again in 2s.",
                  {"retry-after": "2"})


@pytest.fixture
def llm(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "_EXHAUSTED", {})
    monkeypatch.setattr(llm_mod, "_COOLDOWN", {})
    monkeypatch.setattr(llm_mod.Budget, "wait", lambda self, s: None)  # no real sleeping in tests
    monkeypatch.setattr(llm_mod.random, "uniform", lambda a, b: 0.0)
    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("FORGE_AGENT_FALLBACKS", "model-b,model-c")
    s = Settings(provider="groq", api_key="test", agent_model="model-a")
    s.cache = False
    return LLM(s, Budget())


def _route(llm, monkeypatch, answers: dict):
    seen = []

    def post(url, headers=None, json=None, timeout=None):
        seen.append(json["model"])
        return answers[json["model"]]

    monkeypatch.setattr(llm._session, "post", post)
    return seen


def test_chain_order_and_dedup(llm):
    assert llm.model_chain("agent") == ["model-a", "model-b", "model-c"]
    assert llm.model_chain("agent", model="model-b") == ["model-b", "model-a", "model-c"]


def test_exhausted_model_falls_back_and_is_skipped_afterwards(llm, monkeypatch):
    seen = _route(llm, monkeypatch, {"model-a": DAILY, "model-b": ok("from b"), "model-c": ok("from c")})
    assert llm.chat([{"role": "user", "content": "q1"}], role="agent") == "from b"
    assert llm.chat([{"role": "user", "content": "q2"}], role="agent") == "from b"
    assert seen == ["model-a", "model-b", "model-b"]  # model-a is not retried once its quota is known to be gone
    assert llm.budget.fallbacks == {"agent: model-a -> model-b": 2}
    assert set(llm.budget.by_model) == {"model-b"}


def test_all_models_exhausted_raises_daily_limit(llm, monkeypatch):
    _route(llm, monkeypatch, {"model-a": DAILY, "model-b": DAILY, "model-c": DAILY})
    with pytest.raises(DailyLimitReached, match="Daily token limit"):
        llm.chat([{"role": "user", "content": "q"}], role="agent")


def test_per_minute_limit_is_retried_patiently_not_counted_as_daily(llm, monkeypatch):
    """More than 8 per-minute 429s in a row must not fail the call while there is still patience left."""
    replies = iter([MINUTE] * 12 + [ok("after the minute")])
    seen = []

    def post(url, headers=None, json=None, timeout=None):
        seen.append(json["model"])
        llm_mod._COOLDOWN.clear()  # simulate the cooldown having elapsed
        return next(replies)

    monkeypatch.setattr(llm._session, "post", post)
    assert llm.chat([{"role": "user", "content": "q"}], role="agent") == "after the minute"
    assert set(seen) == {"model-a"} and len(seen) == 13
    assert llm_mod._EXHAUSTED == {}  # a per-minute limit never marks the model's daily quota as gone


def test_model_busy_past_patience_falls_back_to_next_model(llm, monkeypatch):
    monkeypatch.setenv("FORGE_RATE_LIMIT_PATIENCE", "0")
    seen = _route(llm, monkeypatch, {"model-a": MINUTE, "model-b": ok("from b"), "model-c": ok("from c")})
    assert llm.chat([{"role": "user", "content": "q"}], role="agent") == "from b"
    assert seen == ["model-a", "model-b"]


def test_all_models_busy_says_busy_not_daily(llm, monkeypatch):
    monkeypatch.setenv("FORGE_RATE_LIMIT_PATIENCE", "0")
    _route(llm, monkeypatch, {"model-a": MINUTE, "model-b": MINUTE, "model-c": MINUTE})
    with pytest.raises(llm_mod.ModelBusy, match="busy right now"):
        llm.chat([{"role": "user", "content": "q"}], role="agent")


NATIVE_TOOL = FakeResp(400, {"error": {
    "message": "Tool choice is none, but model called a tool", "type": "invalid_request_error",
    "code": "tool_use_failed",
    "failed_generation": '{"name": "calculator.exec", "arguments": {"expression":"28/38*100"}}'}})
NATIVE_TOOL.text = "tool_use_failed"


def test_native_tool_call_is_translated_not_fatal(llm, monkeypatch):
    """gpt-oss sometimes uses its built-in function-call format; Groq rejects it with HTTP 400 tool_use_failed.
    The call must become ForgeAI's JSON tool protocol instead of failing the build."""
    _route(llm, monkeypatch, {"model-a": NATIVE_TOOL})
    out = llm.chat([{"role": "user", "content": "attendance %?"}], role="agent", json_mode=True)
    assert json.loads(out) == {"action": "tool", "tool": "calculator", "args": {"expression": "28/38*100"}}


def test_fallbacks_can_be_disabled(llm, monkeypatch):
    monkeypatch.setenv("FORGE_AGENT_FALLBACKS", "")
    _route(llm, monkeypatch, {"model-a": DAILY})
    assert llm.model_chain("agent") == ["model-a"]
    with pytest.raises(DailyLimitReached):
        llm.chat([{"role": "user", "content": "q"}], role="agent")
