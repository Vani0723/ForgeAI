"""Prompt templates live in /prompts as markdown files (committed, reviewable).

Placeholders use {{name}} so JSON braces in templates need no escaping.
"""
from __future__ import annotations

import re
from functools import lru_cache

from .config import PROMPTS_DIR


@lru_cache(maxsize=None)
def _template(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")


def render(_template_name: str, **vars) -> str:
    tpl = _template(_template_name)

    def sub(m: re.Match) -> str:
        key = m.group(1)
        if key not in vars:
            raise KeyError(f"prompt '{_template_name}' needs variable '{key}'")
        return str(vars[key])

    return re.sub(r"\{\{\s*(\w+)\s*\}\}", sub, tpl)


def messages(_template_name: str, _system: str | None = None, **vars) -> list[dict]:
    """Build chat messages from a prompt template. Leading underscores avoid clashing with template vars."""
    msgs = []
    if _system:
        msgs.append({"role": "system", "content": _system})
    msgs.append({"role": "user", "content": render(_template_name, **vars)})
    return msgs


FACTORY_SYSTEM = ("You are a careful component of an automated agent-building pipeline. "
                  "Follow the instructions exactly and reply with valid JSON only. Never invent facts that are "
                  "not in the provided material.")
