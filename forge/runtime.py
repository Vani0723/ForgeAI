"""Generic agent runtime: loads ANY agent definition produced by the factory and answers questions.

The runtime is deliberately dumb and declarative: everything agent-specific lives in the
definition (prompt sections, retrieval parameters, tools, output contract), so what we
evaluate is exactly what ships.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import Settings
from .index import Hit, HybridIndex
from .ingest import Document, chunk_all, load_folder
from .llm import LLM, extract_json, strip_reasoning
from .schemas import AgentDefinition
from .tools import ToolContext, describe_for_agent, run_tool

SECTION_ORDER = ["role", "scope", "grounding_rules", "refusal_policy", "tone_style", "tool_guidance", "output_format"]

REFUSAL_RE = re.compile(
    r"\b(i (?:can(?:not|'t)|am (?:not able|unable)|do(?:n't| not) have)|i'm (?:sorry|unable|not able)|"
    r"outside (?:of )?(?:my|the) (?:scope|documents?)|not (?:covered|mentioned|included|available) in (?:the|my)|"
    r"no information (?:about|on)|unable to (?:help|answer|provide)|(?:documents?|context) (?:does|do) not (?:contain|mention|cover))",
    re.I,
)


LANGUAGES: dict[str, str] = {
    "auto": "Reply in the same language and script the user writes in. If they mix Hindi and English in Latin "
            "script (Hinglish), reply in Hinglish.",
    "English": "Reply in English.",
    "Hindi": "Reply in Hindi, written in Devanagari script.",
    "Hinglish": "Reply in Hinglish: conversational Hindi written in Latin script, mixed with English words, the way "
                "people in India text each other (e.g. 'Aapko 24 working days ki annual leave milti hai').",
    "Tamil": "Reply in Tamil, written in Tamil script.",
    "Telugu": "Reply in Telugu, written in Telugu script.",
    "Bengali": "Reply in Bengali, written in Bengali script.",
    "Marathi": "Reply in Marathi, written in Devanagari script.",
    "Spanish": "Reply in Spanish.",
    "French": "Reply in French.",
}


SCRIPTS = {  # unicode block -> language used when bridging a query into that script
    "Devanagari": (0x0900, 0x097F, "Hindi"), "Bengali": (0x0980, 0x09FF, "Bengali"),
    "Gurmukhi": (0x0A00, 0x0A7F, "Punjabi"), "Gujarati": (0x0A80, 0x0AFF, "Gujarati"),
    "Tamil": (0x0B80, 0x0BFF, "Tamil"), "Telugu": (0x0C00, 0x0C7F, "Telugu"),
    "Kannada": (0x0C80, 0x0CFF, "Kannada"), "Malayalam": (0x0D00, 0x0D7F, "Malayalam"),
}


def dominant_script(text: str) -> str:
    counts: dict[str, int] = {"Latin": 0}
    for ch in text[:20000]:
        if not ch.isalpha():
            continue
        o = ord(ch)
        if o < 0x250:
            counts["Latin"] += 1
            continue
        for name, (lo, hi, _) in SCRIPTS.items():
            if lo <= o <= hi:
                counts[name] = counts.get(name, 0) + 1
                break
    return max(counts, key=counts.get)


def language_instruction(language: str | None, question: str = "") -> str:
    if (language or "auto") == "auto":
        # Decide in code rather than trusting the model: small models drift into the language of the CONTEXT.
        script = dominant_script(question)
        if script in SCRIPTS:
            rule = f"The user wrote in {SCRIPTS[script][2]}. Reply in {SCRIPTS[script][2]}."
        else:
            rule = ("The user wrote in Latin script. Reply in English; if their question is Hinglish (Hindi words "
                    "in Latin script), reply in Hinglish.")
        rule += " Do NOT switch to the language of the CONTEXT excerpts."
    else:
        rule = LANGUAGES.get(language, f"Reply in {language}.")
    return (f"LANGUAGE: {rule} Translate faithfully from the context. Keep numbers, amounts, codes and citation ids "
            "exactly as written. JSON keys stay in English.")


def looks_like_refusal(text: str) -> bool:
    return bool(REFUSAL_RE.search(text or ""))


def render_system_prompt(defn: AgentDefinition) -> str:
    keys = SECTION_ORDER + [k for k in defn.prompt_sections if k not in SECTION_ORDER]
    parts = []
    for k in keys:
        txt = (defn.prompt_sections.get(k) or "").strip()
        if txt:
            parts.append(f"## {k.replace('_', ' ').title()}\n{txt}")
    return "\n\n".join(parts)


def load_definition(path: str | Path) -> AgentDefinition:
    path = Path(path)
    if path.is_dir():
        path = path / "agent.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return AgentDefinition.model_validate(data)


def save_definition(defn: AgentDefinition, path: str | Path) -> None:
    defn.system_prompt = render_system_prompt(defn)
    Path(path).write_text(yaml.safe_dump(defn.model_dump(mode="json"), sort_keys=False, allow_unicode=True, width=110),
                          encoding="utf-8")


@dataclass
class AgentResponse:
    answer: str
    citations: list[str]
    refused: bool
    needs_clarification: bool
    confidence: str
    retrieved: list[Hit]
    tool_calls: list[dict] = field(default_factory=list)
    contract_valid: bool = True
    contract_errors: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    raw: str = ""
    latency: float = 0.0
    error: str = ""

    def tool_outputs_text(self) -> str:
        return "\n".join(c.get("result", "") for c in self.tool_calls)


class AgentUnavailable(RuntimeError):
    """The agent's model could not be reached (quota, network, provider error), so there is no answer to grade.

    Scoring such a case as a wrong answer would fabricate a failure: the critic would misdiagnose it and the
    optimizer would 'fix' a prompt that was never the problem. Evaluations stop instead."""


def require_answer(resp: AgentResponse) -> AgentResponse:
    """Use when grading: raise instead of letting an infrastructure failure be scored as the agent's answer."""
    if resp.error:
        raise AgentUnavailable(f"The AI model could not answer, so the evaluation was stopped instead of "
                               f"recording fake failures. {resp.error}")
    return resp


_INDEX_CACHE: dict[tuple, tuple[list, HybridIndex]] = {}


class AgentRuntime:
    MAX_TOOL_STEPS = 3

    def __init__(self, defn: AgentDefinition, docs_dir: str | Path, llm: LLM | None = None,
                 docs: list[Document] | None = None):
        self.defn = defn
        self.llm = llm or LLM(Settings())
        self.docs = docs if docs is not None else load_folder(docs_dir)
        r = defn.retrieval
        key = (str(docs_dir), tuple(d.sha256 for d in self.docs), r.chunk_size, r.chunk_overlap,
               r.csv_rows_per_chunk, r.embedder)
        if key not in _INDEX_CACHE:
            chunks = chunk_all(self.docs, r)
            _INDEX_CACHE[key] = (chunks, HybridIndex(chunks, r.embedder))
        self.chunks, self.index = _INDEX_CACHE[key]
        self.tool_ctx = ToolContext(tables={d.name: d.table for d in self.docs if d.table is not None})
        self.corpus_scripts = {dominant_script(d.text) for d in self.docs if d.text.strip()}
        self.system_prompt = render_system_prompt(defn)
        if defn.tools:
            self.system_prompt += (
                "\n\n## Available Tools\n" + describe_for_agent(defn.tools) +
                '\nTo call a tool reply with ONLY: {"action": "tool", "tool": "<name>", "args": {...}}. '
                "You will receive the tool result and can then answer. Cite a tool result as \"tool:<name>\"."
            )

    # ------------------------------------------------------------------ helpers
    def _model_name(self) -> str:
        s = self.llm.settings
        return self.defn.model.name if self.defn.model.provider == s.provider and self.defn.model.name else s.agent_model

    def _search(self, query: str) -> list[Hit]:
        r = self.defn.retrieval
        return self.index.search(query, k=r.top_k, mode=r.mode, bm25_weight=r.bm25_weight,
                                 expand_neighbors=r.expand_neighbors)

    def retrieve(self, query: str, stage: str = "agent") -> list[Hit]:
        """Search; if the corpus is written in another script, also search a translated query (query bridging)."""
        hits = self._search(query)
        q_script = dominant_script(query)
        targets = [SCRIPTS[s][2] for s in self.corpus_scripts if s != q_script and s in SCRIPTS]
        if q_script != "Latin" and "Latin" in self.corpus_scripts:
            targets.append("English")
        if not targets:
            return hits
        best: dict[str, Hit] = {h.chunk.id: h for h in hits}
        for lang in targets[:3]:
            try:
                translated = strip_reasoning(self.llm.chat(
                    [{"role": "user", "content": f"Translate this search query into {lang}. Reply with ONLY the "
                                                 f"translation, nothing else.\n\n{query}"}],
                    role="agent", stage=f"{stage}.bridge", temperature=0.0, max_tokens=120,
                    model=self._model_name())).strip().strip('"')
            except Exception:  # noqa: BLE001 - bridging is best-effort
                continue
            for h in self._search(translated):
                if h.chunk.id not in best or h.score > best[h.chunk.id].score:
                    best[h.chunk.id] = h
        merged = sorted(best.values(), key=lambda h: -h.score)
        return merged[: self.defn.retrieval.top_k + 2 * self.defn.retrieval.expand_neighbors * self.defn.retrieval.top_k]

    @staticmethod
    def _context_block(hits: list[Hit]) -> str:
        blocks = []
        for h in hits:
            text = h.chunk.text if len(h.chunk.text) < 1800 else h.chunk.text[:1800] + " ..."
            sec = f" (section: {h.chunk.section})" if h.chunk.section else ""
            blocks.append(f"[{h.chunk.id}]{sec}\n{text}")
        return "\n\n".join(blocks)

    # ------------------------------------------------------------------ main entry
    def ask(self, question: str, history: list[dict] | None = None, stage: str = "agent",
            language: str | None = None) -> AgentResponse:
        """language: override the definition's reply language for this call (e.g. from the UI dropdown)."""
        t0 = time.time()
        language = language or self.defn.language
        history = history or []
        query = question
        last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        if last_user and len(question.split()) < 8:  # follow-ups like "and for interns?"
            query = f"{last_user} {question}"
        hits = self.retrieve(query, stage=stage)
        user_msg = (f"CONTEXT (retrieved excerpts, cite them by the id in brackets):\n{self._context_block(hits)}\n\n"
                    f"USER QUESTION: {question}\n\n{language_instruction(language, question)}\n"
                    "Reply with ONLY the JSON object described in Output Format.")
        messages = [{"role": "system", "content": self.system_prompt}]
        for m in history[-6:]:
            messages.append({"role": m["role"], "content": m["content"][:1500]})
        messages.append({"role": "user", "content": user_msg})

        tool_calls: list[dict] = []
        repaired = False
        raw = ""
        obj: dict | None = None
        for step in range(self.MAX_TOOL_STEPS + 2):
            try:
                raw = self.llm.chat(messages, role="agent", stage=stage, temperature=self.defn.model.temperature,
                                    max_tokens=self.defn.model.max_tokens, json_mode=True, model=self._model_name())
            except Exception as e:  # noqa: BLE001
                return AgentResponse(answer="", citations=[], refused=False, needs_clarification=False,
                                     confidence="low", retrieved=hits, tool_calls=tool_calls, contract_valid=False,
                                     contract_errors=[f"llm error: {e}"], latency=time.time() - t0, error=str(e))
            try:
                parsed = extract_json(raw)
                obj = parsed if isinstance(parsed, dict) else None
            except ValueError:
                obj = None
            if obj is None:
                if not repaired:
                    repaired = True
                    messages += [{"role": "assistant", "content": strip_reasoning(raw)[:1500]},
                                 {"role": "user", "content": "That was not valid JSON. Reply with ONLY the JSON object."}]
                    continue
                break
            is_tool = obj.get("action") == "tool" or ("tool" in obj and "answer" not in obj)
            if is_tool and self.defn.tools and len(tool_calls) < self.MAX_TOOL_STEPS:
                name = str(obj.get("tool") or obj.get("name") or "")
                args = obj.get("args") or obj.get("arguments") or {}
                result = run_tool(name, args, self.tool_ctx, self.defn.tools)
                tool_calls.append({"tool": name, "args": args, "result": result[:3000]})
                messages += [{"role": "assistant", "content": json.dumps(obj)},
                             {"role": "user", "content": f"TOOL RESULT ({name}):\n{result[:3000]}\n\n"
                                                         "Now reply with the final answer JSON (or another tool call)."}]
                continue
            if is_tool:  # tool requested but not allowed / step limit
                messages += [{"role": "assistant", "content": json.dumps(obj)},
                             {"role": "user", "content": "No more tool calls are possible. Reply with the final answer JSON now."}]
                continue
            break
        return self._finalise(obj, raw, hits, tool_calls, time.time() - t0)

    def _finalise(self, obj: dict | None, raw: str, hits: list[Hit], tool_calls: list[dict], latency: float) -> AgentResponse:
        errors: list[str] = []
        if obj is None:
            text = strip_reasoning(raw)
            return AgentResponse(answer=text, citations=[], refused=looks_like_refusal(text), needs_clarification=False,
                                 confidence="low", retrieved=hits, tool_calls=tool_calls, contract_valid=False,
                                 contract_errors=["output was not valid JSON"], raw=raw, latency=latency)
        answer = obj.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            errors.append("missing/empty 'answer'")
            answer = str(answer or "")
        cites = obj.get("citations", [])
        if isinstance(cites, str):
            cites = [cites]
        if not isinstance(cites, list):
            errors.append("'citations' is not a list")
            cites = []
        cites = [str(c).strip().strip("[]") for c in cites if str(c).strip()]
        refused = obj.get("refused")
        if not isinstance(refused, bool):
            errors.append("'refused' is not a boolean")
            refused = str(refused).lower() == "true"
        clar = bool(obj.get("needs_clarification", False))
        conf = str(obj.get("confidence", "medium")).lower()
        if conf not in {"high", "medium", "low"}:
            conf = "medium"

        # citation audit: a citation must point at something the agent actually saw
        allowed = {h.chunk.id for h in hits} | {f"tool:{c['tool']}" for c in tool_calls}
        seen_docs = {h.chunk.doc for h in hits}
        valid, invalid = [], []
        for c in cites:
            if c in allowed:
                valid.append(c)
            elif c in seen_docs:  # doc-level citation: acceptable but imprecise
                valid.append(c)
            else:
                invalid.append(c)
        return AgentResponse(answer=answer.strip(), citations=valid, refused=refused, needs_clarification=clar,
                             confidence=conf, retrieved=hits, tool_calls=tool_calls, contract_valid=not errors,
                             contract_errors=errors, invalid_citations=invalid, raw=raw, latency=latency)
