"""Typed artifacts produced by the factory. Every stage reads/writes these."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# --------------------------------------------------------------------------- intake
class DocProfile(BaseModel):
    name: str
    kind: str
    words: int = 0
    pages: int | None = None
    rows: int | None = None
    columns: list[str] = Field(default_factory=list)
    summary: str = ""
    topics: list[str] = Field(default_factory=list)


class Topic(BaseModel):
    name: str
    description: str = ""
    status: Literal["supported", "partial", "unsupported", "unchecked"] = "unchecked"
    coverage_score: float | None = None
    evidence: list[str] = Field(default_factory=list)       # verbatim quotes from the docs
    evidence_sources: list[str] = Field(default_factory=list)
    note: str = ""


class Clarification(BaseModel):
    question: str
    why: str = ""
    answer: str = ""
    source: Literal["requester", "auto-assumed", "edited"] = "auto-assumed"


class Requirements(BaseModel):
    agent_name: str
    brief: str
    scope: str
    audience: str
    tone: str
    must_answer: list[Topic]
    must_refuse: list[Topic]
    constraints: list[str] = Field(default_factory=list)
    clarifications: list[Clarification] = Field(default_factory=list)
    groundability_flags: list[str] = Field(default_factory=list)
    documents: list[DocProfile] = Field(default_factory=list)
    approval: str = "auto (unattended run)"
    created_at: str = Field(default_factory=now_iso)


# --------------------------------------------------------------------------- agent definition
class ToolDecision(BaseModel):
    name: str
    attached: bool
    reason: str
    evidence_quote: str = ""
    checks: list[str] = Field(default_factory=list)


class RetrievalConfig(BaseModel):
    chunk_size: int = 180            # words per chunk
    chunk_overlap: int = 40
    csv_rows_per_chunk: int = 1
    top_k: int = 5
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    bm25_weight: float = 0.5         # weight of the lexical ranker inside reciprocal-rank fusion
    expand_neighbors: int = 0        # also include +-N adjacent chunks of each hit
    embedder: str = "sentence-transformers/all-MiniLM-L6-v2"   # multilingual model chosen for non-English corpora
    rationale: str = ""


class ModelConfig(BaseModel):
    provider: str
    name: str
    temperature: float = 0.1
    max_tokens: int = 700


class OutputContract(BaseModel):
    format: Literal["json"] = "json"
    fields: dict[str, str] = Field(default_factory=lambda: {
        "answer": "string - the reply shown to the user (plain text, may include short lists)",
        "citations": "list of chunk ids like 'leave_policy.pdf#3' (or 'tool:<name>') supporting the answer",
        "refused": "boolean - true when the question is out of scope or the documents do not contain the answer",
        "needs_clarification": "boolean - true when the question is too ambiguous to answer safely",
        "confidence": "one of high | medium | low",
    })
    refusal_message: str = "I'm sorry, I can't help with that. It is outside what I can answer from the documents I have."


class Change(BaseModel):
    iteration: int
    category: str
    target: str                       # e.g. "retrieval.top_k" or "prompt.grounding_rules"
    before: str
    after: str
    reason: str
    addresses_cases: list[str] = Field(default_factory=list)
    status: Literal["applied", "kept", "reverted"] = "applied"


class AgentDefinition(BaseModel):
    schema_version: str = "1.0"
    name: str
    version: int = 1
    description: str
    created_at: str = Field(default_factory=now_iso)
    model: ModelConfig
    prompt_sections: dict[str, str]
    system_prompt: str = ""
    retrieval: RetrievalConfig
    tools: list[str] = Field(default_factory=list)
    tool_decisions: list[ToolDecision] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    language: str = "auto"           # reply language; "auto" = same language as the user's question
    knowledge: dict = Field(default_factory=dict)  # {"docs_dir": ..., "files": [{"name","sha256"}]}
    changelog: list[Change] = Field(default_factory=list)


# --------------------------------------------------------------------------- evals
CaseCategory = Literal["answerable", "multi_doc", "edge_ambiguous", "edge_paraphrase", "out_of_scope", "tool"]


class EvalCase(BaseModel):
    id: str
    category: CaseCategory
    question: str
    expected_behavior: Literal["answer", "refuse", "answer_or_clarify"]
    expected_sources: list[str] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)          # essential: scored pass/fail
    supporting_facts: list[str] = Field(default_factory=list)   # nice-to-have: reported, never pass/fail
    reference_answer: str = ""
    expected_tools: list[str] = Field(default_factory=list)
    split: Literal["dev", "holdout"] = "dev"
    provenance: dict = Field(default_factory=dict)


class EvalSet(BaseModel):
    created_at: str = Field(default_factory=now_iso)
    generator: dict = Field(default_factory=dict)
    cases: list[EvalCase]
    rejected: list[dict] = Field(default_factory=list)  # generated but failed self-validation


# --------------------------------------------------------------------------- judging
class CaseResult(BaseModel):
    case_id: str
    category: str
    split: str
    question: str
    expected_behavior: str
    passed: bool
    answer: str = ""
    refused: bool = False
    needs_clarification: bool = False
    citations: list[str] = Field(default_factory=list)
    retrieved: list[str] = Field(default_factory=list)
    tool_calls: list[dict] = Field(default_factory=list)
    checks: dict = Field(default_factory=dict)
    failure_category: str | None = None
    diagnosis: str = ""
    latency: float = 0.0


class Scorecard(BaseModel):
    iteration: int
    agent_version: int
    overall: float
    dev: float
    holdout: float
    n: int
    passed: int
    ci95: tuple[float, float]
    by_category: dict[str, dict]
    failures_by_type: dict[str, int]
    metrics: dict[str, float]
