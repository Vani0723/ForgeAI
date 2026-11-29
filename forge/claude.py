"""Anthropic Claude provider (native Messages API via the official `anthropic` SDK).

`LLM.chat` routes here when FORGE_PROVIDER=anthropic. Everything above this layer (disk cache, budget,
call log, JSON extraction and repair) is shared with the OpenAI-compatible providers.

Notes on current Claude models:
  * no sampling parameters (temperature/top_p) and no seed: reproducibility comes from the disk cache;
  * thinking is adaptive and always on; `effort` (per role, env-configurable) controls depth and cost;
  * thinking tokens count against `max_tokens`, so the cap is kept generous;
  * refusals arrive as stop_reason == "refusal"; server-side fallbacks re-run the request on another model.
"""
from __future__ import annotations

import os
import threading

import anthropic

from .config import Settings

# effort per role: the factory writes prompts and test sets, the agent answers users, the judge grades yes/no
DEFAULT_EFFORT = {"factory": "medium", "agent": "medium", "judge": "low"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOKENS = 16_000  # includes adaptive thinking; non-streaming requests stay well inside SDK timeouts

_clients: dict[tuple, anthropic.Anthropic] = {}
_lock = threading.Lock()


class ClaudeError(RuntimeError):
    pass


def _client(settings: Settings) -> anthropic.Anthropic:
    key = (settings.api_key, settings.request_timeout)
    with _lock:
        if key not in _clients:
            # the SDK retries 408/409/429/5xx and connection errors with exponential backoff
            _clients[key] = anthropic.Anthropic(api_key=settings.api_key or None, max_retries=6,
                                                timeout=max(float(settings.request_timeout), 300.0))
        return _clients[key]


def effort_for(role: str) -> str:
    return os.getenv(f"FORGE_EFFORT_{role.upper()}", DEFAULT_EFFORT.get(role, "medium"))


def to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
    """OpenAI-style messages -> (system prompt, Messages API turns). The first turn must be the user's."""
    system = "\n\n".join(str(m["content"]) for m in messages if m["role"] == "system")
    turns = [{"role": m["role"], "content": str(m["content"])} for m in messages if m["role"] in ("user", "assistant")]
    if not turns or turns[0]["role"] != "user":
        turns.insert(0, {"role": "user", "content": "(conversation start)"})
    return system, turns


def chat(settings: Settings, model: str, messages: list[dict], role: str, json_mode: bool = False) -> tuple[str, int, int]:
    """One Messages API call. Returns (text, input_tokens, output_tokens)."""
    system, turns = to_anthropic(messages)
    if json_mode:
        system += ("\n\n" if system else "") + "Reply with a single valid JSON value only: no prose, no code fences."
    kwargs: dict = {"model": model, "max_tokens": MAX_TOKENS, "messages": turns,
                    "output_config": {"effort": effort_for(role)}}
    if system:
        kwargs["system"] = system
    client = _client(settings)
    try:
        if model.startswith("claude-haiku"):  # no server-side fallback for Haiku
            resp = client.messages.create(**kwargs)
        else:
            resp = client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
    except anthropic.AuthenticationError as e:
        raise ClaudeError("Anthropic rejected the API key. Check ANTHROPIC_API_KEY in .env.") from e
    except anthropic.PermissionDeniedError as e:
        raise ClaudeError(f"The Anthropic key has no access to {model}: {e.message}") from e
    except anthropic.NotFoundError as e:
        raise ClaudeError(f"Unknown Claude model '{model}'. Check FORGE_*_MODEL settings.") from e
    except anthropic.RateLimitError as e:
        raise ClaudeError(f"Claude rate limit still hit after retries for {model}; try again in a minute.") from e
    except anthropic.BadRequestError as e:
        msg = e.message or str(e)
        if "credit" in msg.lower() or "billing" in msg.lower():
            raise ClaudeError("The Anthropic account is out of credit. Add credit in the Claude Console "
                              "(Plans & Billing), then try again.") from e
        raise ClaudeError(f"Claude rejected the request: {msg[:300]}") from e
    except anthropic.APIStatusError as e:
        raise ClaudeError(f"Claude API error {e.status_code} after retries: {(e.message or '')[:200]}") from e
    except anthropic.APIConnectionError as e:
        raise ClaudeError(f"Could not reach the Claude API (network): {e}") from e

    if resp.stop_reason == "refusal":
        raise ClaudeError(f"Claude declined this request (safety classifier) for {model}.")
    text = "".join(b.text for b in resp.content if b.type == "text")
    u = resp.usage
    pt = int(u.input_tokens or 0) + int(getattr(u, "cache_read_input_tokens", 0) or 0) \
        + int(getattr(u, "cache_creation_input_tokens", 0) or 0)
    return text, pt, int(u.output_tokens or 0)
