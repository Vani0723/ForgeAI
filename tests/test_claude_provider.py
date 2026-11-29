"""Claude provider wiring, without network: message conversion, routing, caching, error surfacing."""
import pytest

from forge import claude
from forge.config import Settings
from forge.llm import LLM, Budget, LLMError


def test_to_anthropic_moves_system_and_starts_with_user():
    system, turns = claude.to_anthropic([
        {"role": "system", "content": "rules A"},
        {"role": "system", "content": "rules B"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "q"},
    ])
    assert system == "rules A\n\nrules B"
    assert turns[0]["role"] == "user"
    assert [t["role"] for t in turns] == ["user", "assistant", "user"]


def test_effort_defaults_and_env_override(monkeypatch):
    assert claude.effort_for("judge") == "low"
    monkeypatch.setenv("FORGE_EFFORT_AGENT", "high")
    assert claude.effort_for("agent") == "high"


def _llm(tmp_path, monkeypatch, cache: bool):
    monkeypatch.setattr("forge.llm.CACHE_DIR", tmp_path)
    s = Settings(provider="anthropic", api_key="test-key")
    s.cache = cache
    return LLM(s, Budget())


def test_claude_defaults(monkeypatch):
    for role in ("FACTORY", "AGENT", "JUDGE"):  # ignore model pins from a local .env
        monkeypatch.delenv(f"FORGE_{role}_MODEL", raising=False)
    s = Settings(provider="anthropic", api_key="k")
    assert (s.factory_model, s.agent_model, s.judge_model) == ("claude-opus-5-5", "claude-opus-5-5", "claude-sonnet-5-5")


def test_llm_routes_to_claude_and_caches(tmp_path, monkeypatch):
    calls = []

    def fake_chat(settings, model, messages, role, json_mode=False):
        calls.append((model, role, json_mode))
        return '{"ok": true}', 120, 30

    monkeypatch.setattr(claude, "chat", fake_chat)
    llm = _llm(tmp_path, monkeypatch, cache=True)
    assert llm.json("say ok", role="judge") == {"ok": True}
    assert calls == [("claude-sonnet-5-5", "judge", True)]
    assert llm.budget.tokens == 150
    llm.json("say ok", role="judge")  # identical request -> served from the disk cache
    assert len(calls) == 1


def test_claude_errors_surface_as_llm_errors(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise claude.ClaudeError("The Anthropic account is out of credit.")

    monkeypatch.setattr(claude, "chat", boom)
    llm = _llm(tmp_path, monkeypatch, cache=False)
    with pytest.raises(LLMError, match="out of credit"):
        llm.chat([{"role": "user", "content": "hi"}], role="agent")
