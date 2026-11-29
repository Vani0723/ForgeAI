"""Runtime settings for ForgeAI.

Everything is driven by environment variables (or a local `.env` file) so the
same code runs against Groq (hosted open models), a local Ollama server, or any
other OpenAI-compatible endpoint without code changes.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT / "prompts"
CACHE_DIR = ROOT / ".cache"


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Tiny .env loader (avoids an extra dependency). Real env vars win."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv()

# Every provider below speaks the OpenAI chat-completions protocol.
PROVIDERS: dict[str, dict] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "defaults": {
            # gpt-oss-20b: open-weight MoE, ~3.6B active parameters -> the "small open model"
            "factory": "openai/gpt-oss-20b",
            "agent": "openai/gpt-oss-20b",
            # A different model family for the judge reduces self-preference bias.
            "judge": "qwen/qwen3.8-27b",
        },
    },
    # Anthropic Claude through its native Messages API (forge/claude.py, official SDK)
    "anthropic": {
        "base_url": "https://api.anthropic.com",
        "key_env": "ANTHROPIC_API_KEY",
        "defaults": {
            "factory": "claude-opus-5-5",
            "agent": "claude-opus-5-5",
            # a different model than the agent for grading (same vendor, so the report keeps its bias warning)
            "judge": "claude-sonnet-5-5",
        },
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "key_env": None,
        "defaults": {
            "factory": "qwen2.5:3b",
            "agent": "qwen2.5:3b",
            "judge": "llama3.2:3b",
        },
    },
    "openai_compat": {
        "base_url": os.getenv("FORGE_BASE_URL", ""),
        "key_env": "FORGE_API_KEY",
        "defaults": {"factory": "", "agent": "", "judge": ""},
    },
}


def _env(name: str, default: str = "") -> str:
    val = os.getenv(name)
    return val if val not in (None, "") else default


@dataclass
class Settings:
    provider: str = field(default_factory=lambda: _env("FORGE_PROVIDER", "groq"))
    factory_model: str = ""
    agent_model: str = ""
    judge_model: str = ""
    base_url: str = ""
    api_key: str = ""
    cache: bool = field(default_factory=lambda: _env("FORGE_CACHE", "1") == "1")
    request_timeout: int = field(default_factory=lambda: int(_env("FORGE_TIMEOUT", "120")))
    seed: int = field(default_factory=lambda: int(_env("FORGE_SEED", "7")))

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unknown FORGE_PROVIDER '{self.provider}'. Use one of {list(PROVIDERS)}")
        spec = PROVIDERS[self.provider]
        d = spec["defaults"]
        self.factory_model = self.factory_model or _env("FORGE_FACTORY_MODEL", d["factory"])
        self.agent_model = self.agent_model or _env("FORGE_AGENT_MODEL", d["agent"])
        self.judge_model = self.judge_model or _env("FORGE_JUDGE_MODEL", d["judge"])
        self.base_url = self.base_url or _env("FORGE_BASE_URL", spec["base_url"])
        if not self.api_key and spec["key_env"]:
            self.api_key = _env(spec["key_env"]).strip().strip('"').strip("'")

    def model_for(self, role: str) -> str:
        return {"factory": self.factory_model, "agent": self.agent_model, "judge": self.judge_model}[role]

    def describe(self) -> dict:
        return {
            "provider": self.provider,
            "factory_model": self.factory_model,
            "agent_model": self.agent_model,
            "judge_model": self.judge_model,
        }
