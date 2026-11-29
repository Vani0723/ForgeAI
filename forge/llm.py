"""LLM client: one OpenAI-compatible wrapper used by every stage.

Small open models are unreliable, so this layer is defensive:
  * JSON extraction that survives code fences, <think> blocks and chatter
  * schema validation with a repair retry that feeds the error back
  * 429 / 5xx handling that honours the provider's retry hint
  * a disk cache (identical request -> identical answer, cheap re-runs)
  * a token / wall-clock budget shared by the whole factory run
  * an append-only call log so every number in the report is traceable
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Type, TypeVar

import requests
from pydantic import BaseModel, ValidationError

from .config import CACHE_DIR, Settings

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


class DailyLimitReached(LLMError):
    """The provider's daily quota is exhausted; waiting minutes inside a request is pointless."""

    def __init__(self, model: str, wait_s: float):
        self.model, self.wait_s = model, wait_s
        super().__init__(f"Daily token limit of the free LLM tier reached for {model}. "
                         f"Capacity returns gradually; try again in about {max(1, round(wait_s / 60))} min.")


# --------------------------------------------------------------------------- free-tier model fallback
# Groq's free tier gives every model its own daily token quota. When one runs out, the role continues on the
# next model instead of failing. Override per role with FORGE_<ROLE>_FALLBACKS="model,model" ("" disables).
DEFAULT_FALLBACKS: dict[str, dict[str, list[str]]] = {
    "groq": {
        "agent": ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
        "factory": ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
        # the judge prefers a different model family from the agent; gpt-oss only as a last resort
        "judge": ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"],
    },
}

_EXHAUSTED: dict[tuple[str, str], float] = {}  # (provider, model) -> time its daily quota should be back
_EXHAUSTED_LOCK = threading.Lock()


def _mark_exhausted(provider: str, model: str, wait_s: float) -> None:
    with _EXHAUSTED_LOCK:
        _EXHAUSTED[(provider, model)] = max(_EXHAUSTED.get((provider, model), 0.0), time.time() + max(30.0, wait_s))


def _exhausted_for(provider: str, model: str) -> float:
    """Seconds until this model's daily quota is expected back (0 = available)."""
    with _EXHAUSTED_LOCK:
        return max(0.0, _EXHAUSTED.get((provider, model), 0.0) - time.time())


def native_tool_call_to_protocol(resp: Any) -> str | None:
    """Turn a provider-rejected native tool call (e.g. {"name": "calculator.exec", "arguments": {...}}) into
    ForgeAI's JSON tool protocol {"action": "tool", "tool": ..., "args": ...}. None if it cannot be read."""
    try:
        gen = (resp.json().get("error") or {}).get("failed_generation")
        call = json.loads(gen) if isinstance(gen, str) else gen
        if isinstance(call, list) and call:
            call = call[0]
        if not isinstance(call, dict):
            return None
        call = call.get("function", call)
        name = str(call.get("name") or call.get("tool") or "")
        args = call.get("arguments", call.get("args", call.get("parameters", {})))
        if isinstance(args, str):
            args = json.loads(args) if args.strip() else {}
    except (ValueError, AttributeError, TypeError):
        return None
    for prefix in ("functions.", "tools.", "tool."):
        if name.startswith(prefix):
            name = name[len(prefix):]
    name = re.sub(r"\.(exec|run|call|invoke)$", "", name)
    if not name or not isinstance(args, dict):
        return None
    return json.dumps({"action": "tool", "tool": name, "args": args})


class ModelBusy(LLMError):
    """A model stayed over its per-minute limit for longer than we are willing to wait for it."""

    def __init__(self, model: str, detail: str = ""):
        self.model = model
        super().__init__("The free AI service is busy right now (too many requests per minute) and did not free up "
                         f"in time for {model}. Wait a minute and try again. {detail}".strip())


# Per-minute limits (Groq free tier: 8k tokens/min per model) are shared by every thread and user of this process.
# When one call is told to back off, all calls to that model wait the same cooldown instead of hammering the limit
# and burning their retries.
_COOLDOWN: dict[tuple[str, str], float] = {}


def _cool_down(provider: str, model: str, wait_s: float) -> None:
    with _EXHAUSTED_LOCK:
        _COOLDOWN[(provider, model)] = max(_COOLDOWN.get((provider, model), 0.0), time.time() + wait_s)


def _cooldown_left(provider: str, model: str) -> float:
    with _EXHAUSTED_LOCK:
        return max(0.0, _COOLDOWN.get((provider, model), 0.0) - time.time())


# --------------------------------------------------------------------------- budget
@dataclass
class Budget:
    """Token + time budget for one factory run.

    `soft` limits are checked by the orchestrator between stages/iterations
    (early stopping). The hard limit (soft * 1.25) aborts runaway calls.
    """

    max_tokens: int = 600_000
    max_seconds: float = 60 * 60
    started: float = field(default_factory=time.time)
    by_role: dict = field(default_factory=dict)
    by_stage: dict = field(default_factory=dict)
    by_model: dict = field(default_factory=dict)
    fallbacks: dict = field(default_factory=dict)  # "role: primary -> used" -> number of calls answered by a fallback
    calls: int = 0
    cached_calls: int = 0
    waited: float = 0.0  # wall-clock seconds in which some call was sleeping on a rate limit (not work)
    _waiters: int = field(default=0, repr=False)
    _wait_started: float = field(default=0.0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def tokens(self) -> int:
        return sum(v["tokens"] for v in self.by_role.values())

    @property
    def elapsed(self) -> float:
        # provider quota waits are reported separately; they are not work the factory did
        return time.time() - self.started - self.waited

    def wait(self, seconds: float) -> None:
        """Sleep on a rate limit. Overlapping waits from parallel workers count once (wall clock)."""
        with self._lock:
            if self._waiters == 0:
                self._wait_started = time.time()
            self._waiters += 1
        try:
            time.sleep(seconds)
        finally:
            with self._lock:
                self._waiters -= 1
                if self._waiters == 0:
                    self.waited += time.time() - self._wait_started

    def note_fallback(self, role: str, primary: str, used: str) -> None:
        with self._lock:
            k = f"{role}: {primary} -> {used}"
            self.fallbacks[k] = self.fallbacks.get(k, 0) + 1

    def record(self, role: str, stage: str, prompt_t: int, completion_t: int, cached: bool, model: str = "") -> None:
        with self._lock:
            self.calls += 1
            if cached:
                self.cached_calls += 1
                return  # cached calls cost nothing
            buckets = [(self.by_role, role), (self.by_stage, stage)] + ([(self.by_model, model)] if model else [])
            for bucket, key in buckets:
                b = bucket.setdefault(key, {"tokens": 0, "prompt": 0, "completion": 0, "calls": 0})
                b["tokens"] += prompt_t + completion_t
                b["prompt"] += prompt_t
                b["completion"] += completion_t
                b["calls"] += 1

    def soft_exhausted(self) -> str | None:
        if self.tokens >= self.max_tokens:
            return f"token budget exhausted ({self.tokens:,}/{self.max_tokens:,})"
        if self.elapsed >= self.max_seconds:
            return f"time budget exhausted ({self.elapsed/60:.1f}/{self.max_seconds/60:.0f} min)"
        return None

    def check_hard(self) -> None:
        if self.tokens >= self.max_tokens * 1.25 or self.elapsed >= self.max_seconds * 1.25:
            raise BudgetExceeded(self.soft_exhausted() or "hard budget limit")

    def summary(self) -> dict:
        return {
            "tokens_total": self.tokens,
            "max_tokens": self.max_tokens,
            "elapsed_seconds": round(self.elapsed, 1),
            "max_seconds": self.max_seconds,
            "rate_limit_wait_seconds": round(self.waited, 1),
            "by_model": self.by_model,
            "fallbacks": self.fallbacks,
            "calls": self.calls,
            "cached_calls": self.cached_calls,
            "by_role": self.by_role,
            "by_stage": self.by_stage,
        }


# --------------------------------------------------------------------------- json helpers
_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def strip_reasoning(text: str) -> str:
    text = _THINK_RE.sub("", text or "")
    # unterminated <think> (model ran out of tokens while thinking)
    if "<think>" in text.lower():
        text = text[: text.lower().index("<think>")]
    return text.strip()


def _balanced_span(text: str, open_ch: str, close_ch: str) -> str | None:
    start = text.find(open_ch)
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        start = text.find(open_ch, start + 1)
    return None


def extract_json(text: str) -> Any:
    """Best-effort extraction of the first JSON object/array in model output."""
    text = strip_reasoning(text)
    candidates: list[str] = [text]
    candidates += [m.strip() for m in _FENCE_RE.findall(text)]
    for o, c in (("{", "}"), ("[", "]")):
        span = _balanced_span(text, o, c)
        if span:
            candidates.append(span)
    for cand in candidates:
        for variant in (cand, _repair_json(cand)):
            try:
                return json.loads(variant)
            except Exception:
                continue
    raise ValueError("no parseable JSON found in model output")


def _repair_json(s: str) -> str:
    s = re.sub(r",\s*([}\]])", r"\1", s)  # trailing commas
    s = s.replace("“", '"').replace("”", '"').replace("’", "'")
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)
    s = re.sub(r"\bNone\b", "null", s)
    return s


# --------------------------------------------------------------------------- client
class LLM:
    def __init__(self, settings: Settings | None = None, budget: Budget | None = None,
                 log_path: Path | None = None, on_event: Callable[[dict], None] | None = None):
        self.settings = settings or Settings()
        self.budget = budget or Budget()
        self.log_path = log_path
        self.on_event = on_event
        self.cache_dir = CACHE_DIR / "llm"
        if self.settings.cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._session = requests.Session()
        self._json_mode_broken: set[str] = set()

    # ---------------------------------------------------------------- plumbing
    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.settings.api_key:
            h["Authorization"] = f"Bearer {self.settings.api_key}"
        return h

    def _cache_key(self, payload: dict) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _log(self, entry: dict) -> None:
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if self.on_event:
            try:
                self.on_event(entry)
            except Exception:
                pass

    @staticmethod
    def _retry_after(resp: requests.Response, attempt: int) -> float:
        hdr = resp.headers.get("retry-after")
        if hdr:
            try:
                return min(float(hdr) + 0.5, 90)
            except ValueError:
                pass
        m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", resp.text or "")
        if m:
            return min(float(m.group(1) or 0) * 60 + float(m.group(2)) + 0.5, 90)
        return min(2 ** attempt, 30)

    # ---------------------------------------------------------------- public API
    def model_chain(self, role: str, model: str | None = None) -> list[str]:
        """The requested model first, then the role's fallbacks (each free-tier model has its own daily quota)."""
        configured = self.settings.model_for(role)
        env = os.getenv(f"FORGE_{role.upper()}_FALLBACKS")
        if env is not None:
            extra = [m.strip() for m in env.split(",") if m.strip()]
        else:
            extra = DEFAULT_FALLBACKS.get(self.settings.provider, {}).get(role, [])
        chain: list[str] = []
        # an explicitly requested model (e.g. the one in agent.yaml) first, then the role's model, then fallbacks
        for m in [model, configured, *extra]:
            if m and m not in chain:
                chain.append(m)
        return chain

    def chat(self, messages: list[dict], *, role: str = "factory", stage: str = "misc",
             temperature: float = 0.2, max_tokens: int = 900, json_mode: bool = False,
             model: str | None = None) -> str:
        """Answer with the first model in the role's chain whose daily quota is not used up.

        A model that hits its daily limit is skipped by every caller in this process until its quota returns,
        so one exhausted model never stops a build or a chat while another free model still has capacity."""
        self.budget.check_hard()
        chain = self.model_chain(role, model)
        if not chain:
            raise LLMError(f"No model configured for role '{role}'. Set FORGE_{role.upper()}_MODEL.")
        if self.settings.provider not in ("ollama",) and not self.settings.api_key:
            raise LLMError(f"No API key for provider '{self.settings.provider}'. Put it in .env (see .env.example).")
        provider = self.settings.provider
        max_wait = float(os.getenv("FORGE_MAX_DAILY_WAIT", "0"))  # CLI batch runs may opt in to waiting
        while True:
            last: DailyLimitReached | None = None
            busy: ModelBusy | None = None
            for m in chain:
                if _exhausted_for(provider, m) > 0:
                    continue
                try:
                    out = self._chat_model(m, messages, role=role, stage=stage, temperature=temperature,
                                           max_tokens=max_tokens, json_mode=json_mode)
                except ModelBusy as e:
                    # per-minute limit that did not clear in time: try the next model, keep this one available
                    self._log({"t": time.time(), "role": role, "stage": stage, "model": m, "event": "busy_fallback"})
                    busy = e
                    continue
                except DailyLimitReached as e:
                    _mark_exhausted(provider, m, e.wait_s)
                    nxt = next((x for x in chain if _exhausted_for(provider, x) <= 0), None)
                    self._log({"t": time.time(), "role": role, "stage": stage, "model": m, "event": "fallback",
                               "to": nxt, "wait": e.wait_s})
                    last = e
                    continue
                if m != chain[0]:
                    self.budget.note_fallback(role, chain[0], m)
                return out
            if busy is not None:  # at least one model only had a per-minute problem; that is not a daily limit
                raise busy
            # every model in the chain is out of quota
            soonest = min(_exhausted_for(provider, m) for m in chain)
            if soonest > max_wait:
                raise DailyLimitReached(", ".join(chain), soonest) from last
            self._log({"t": time.time(), "role": role, "stage": stage, "model": chain[0],
                       "event": "daily_limit_wait", "wait": soonest + 1})
            self.budget.wait(soonest + 1)

    def _chat_model(self, model: str, messages: list[dict], *, role: str, stage: str, temperature: float,
                    max_tokens: int, json_mode: bool) -> str:
        """One model: disk cache, then the provider call with retries on transient errors."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": self.settings.seed,
        }
        if "gpt-oss" in model and self.settings.provider != "ollama":
            # reasoning tokens count against max_tokens and the rate limit; low effort is plenty here
            payload["reasoning_effort"] = os.getenv("FORGE_REASONING_EFFORT", "low")
            payload["max_tokens"] = max_tokens + 600
        use_json = json_mode and model not in self._json_mode_broken
        if use_json:
            payload["response_format"] = {"type": "json_object"}

        key = self._cache_key({**payload, "provider": self.settings.provider})
        cache_file = self.cache_dir / f"{key}.json"
        if self.settings.cache and cache_file.exists():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            self.budget.record(role, stage, 0, 0, cached=True)
            self._log({"t": time.time(), "role": role, "stage": stage, "model": model, "cached": True,
                       "prompt_tokens": data.get("prompt_tokens", 0), "completion_tokens": data.get("completion_tokens", 0)})
            return data["content"]

        if self.settings.provider == "anthropic":
            from . import claude  # imported lazily so the SDK is only needed when Claude is configured
            t0 = time.time()
            try:
                content, pt, ct = claude.chat(self.settings, model, messages, role, json_mode=json_mode)
            except claude.ClaudeError as e:
                self._log({"t": time.time(), "role": role, "stage": stage, "model": model, "event": "error",
                           "error": str(e)[:300]})
                raise LLMError(str(e)) from e
            return self._finish(role, stage, model, content, pt, ct, t0, cache_file)

        url = self.settings.base_url.rstrip("/") + "/chat/completions"
        provider = self.settings.provider
        # per-minute limits clear by themselves: be patient for a while (by time, not by attempt count)
        deadline = time.time() + float(os.getenv("FORGE_RATE_LIMIT_PATIENCE", "240"))
        last_err = ""
        attempt = errors = 0
        while errors < 8:
            attempt += 1
            left = _cooldown_left(provider, model)
            if left > 0:
                if time.time() + left > deadline:
                    raise ModelBusy(model, last_err[:200])
                self.budget.wait(left + random.uniform(0.2, 1.5))  # jitter so parallel workers don't collide again
            t0 = time.time()
            try:
                resp = self._session.post(url, headers=self._headers(), json=payload,
                                          timeout=self.settings.request_timeout)
            except requests.RequestException as e:
                last_err = f"network error: {e}"
                errors += 1
                time.sleep(min(2 ** errors, 20))
                continue
            if resp.status_code == 429 and "per day" in resp.text:
                # daily quota: never sleep here; chat() moves on to the next model or decides to wait
                hdr = resp.headers.get("retry-after")
                wait_s = float(hdr) if hdr and hdr.replace(".", "").isdigit() else 600.0
                self._log({"t": time.time(), "role": role, "stage": stage, "model": model, "event": "daily_limit",
                           "wait": wait_s})
                raise DailyLimitReached(model, wait_s)
            if resp.status_code == 429:
                wait = self._retry_after(resp, attempt)
                last_err = f"HTTP 429: {resp.text[:200]}"
                self._log({"t": time.time(), "role": role, "stage": stage, "model": model,
                           "event": "retry", "status": 429, "wait": wait})
                _cool_down(provider, model, wait)  # every caller of this model now waits, not just this one
                continue
            if resp.status_code >= 500:
                errors += 1
                wait = self._retry_after(resp, errors)
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                self._log({"t": time.time(), "role": role, "stage": stage, "model": model,
                           "event": "retry", "status": resp.status_code, "wait": wait})
                self.budget.wait(wait)
                continue
            if resp.status_code == 400 and "tool_use_failed" in resp.text:
                # gpt-oss sometimes emits its *native* function-call format instead of our JSON tool protocol, and
                # the provider rejects it because no tools were declared. The intent is intact in failed_generation:
                # translate it into the protocol the runtime understands instead of failing the whole request.
                content = native_tool_call_to_protocol(resp)
                if content is not None:
                    self._log({"t": time.time(), "role": role, "stage": stage, "model": model,
                               "event": "native_tool_call_translated"})
                    return self._finish(role, stage, model, content, 0, 0, t0, cache_file)
                errors += 1
                last_err = f"HTTP 400: {resp.text[:200]}"
                payload["seed"] = payload.get("seed", 0) + errors  # a different sample is usually well-formed
                continue
            if resp.status_code == 400 and use_json and ("json" in resp.text.lower()):
                # Some models reject json_object mode or fail its validator: fall back to plain text.
                self._json_mode_broken.add(model)
                payload.pop("response_format", None)
                use_json = False
                continue
            if resp.status_code >= 400:
                raise LLMError(f"HTTP {resp.status_code} from {self.settings.provider}/{model}: {resp.text[:400]}")

            data = resp.json()
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            usage = data.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            if not pt:  # some local servers omit usage; estimate
                pt = sum(len(str(m.get("content", ""))) for m in messages) // 4
                ct = len(content) // 4
            return self._finish(role, stage, model, content, pt, ct, t0, cache_file)
        raise LLMError(f"LLM call failed after retries: {last_err}")

    def _finish(self, role: str, stage: str, model: str, content: str, pt: int, ct: int, t0: float,
                cache_file: Path) -> str:
        """Record tokens, log the call and cache the answer (shared by every provider)."""
        self.budget.record(role, stage, pt, ct, cached=False, model=model)
        self._log({"t": time.time(), "role": role, "stage": stage, "model": model, "cached": False,
                   "prompt_tokens": pt, "completion_tokens": ct, "latency": round(time.time() - t0, 2)})
        if self.settings.cache and content.strip():
            cache_file.write_text(json.dumps({"content": content, "prompt_tokens": pt,
                                              "completion_tokens": ct}), encoding="utf-8")
        return content

    def json(self, messages: list[dict] | str, schema: Type[T] | None = None, *, role: str = "factory",
             stage: str = "misc", temperature: float = 0.1, max_tokens: int = 1200, retries: int = 2,
             model: str | None = None) -> T | Any:
        """Call the model and return validated JSON (pydantic object if schema given)."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        msgs = list(messages)
        last_err = ""
        for attempt in range(retries + 1):
            raw = self.chat(msgs, role=role, stage=stage, temperature=temperature if attempt == 0 else 0.0,
                            max_tokens=max_tokens, json_mode=True, model=model)
            try:
                obj = extract_json(raw)
                if schema is None:
                    return obj
                if isinstance(obj, list) and "items" in schema.model_fields:
                    obj = {"items": obj}
                return schema.model_validate(obj)
            except (ValueError, ValidationError) as e:
                last_err = str(e)[:600]
                msgs = list(messages) + [
                    {"role": "assistant", "content": strip_reasoning(raw)[:2000]},
                    {"role": "user", "content": "Your previous reply was not valid. Error:\n" + last_err +
                     "\nReply again with ONLY the corrected JSON object, no prose."},
                ]
        raise LLMError(f"model did not return valid JSON for stage '{stage}': {last_err}")

    def ping(self) -> dict:
        """Quick connectivity check for each role's model."""
        out = {}
        for role in ("factory", "agent", "judge"):
            try:
                txt = self.chat([{"role": "user", "content": "Reply with the single word: ok"}],
                                role=role, stage="ping", max_tokens=200, temperature=0)
                out[role] = {"model": self.settings.model_for(role), "ok": True, "reply": strip_reasoning(txt)[:40]}
            except Exception as e:  # noqa: BLE001
                out[role] = {"model": self.settings.model_for(role), "ok": False, "error": str(e)[:200]}
        return out
