"""Stage 2 - groundability guard.

For every must-answer topic we ask: can the documents actually support it?
Two independent signals must agree before a topic counts as supported:
  1. retrieval signal  - best dense similarity between the topic and any chunk
  2. LLM verdict       - but ONLY counted if its evidence quotes are verified verbatim in the retrieved text
An LLM that says "supported" without a verifiable quote is not believed.
Unsupported topics are moved to must-refuse so the generated agent cannot hallucinate the gap away.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .index import HybridIndex
from .llm import LLM
from .prompts import FACTORY_SYSTEM, messages
from .schemas import Requirements, Topic
from .textmatch import quote_in_text

WEAK_SIMILARITY = 0.30   # below this, retrieval found nothing topical


class _Verdict(BaseModel):
    verdict: Literal["supported", "partial", "unsupported"]
    evidence_quotes: list[str] = Field(default_factory=list)
    missing: str = ""


def check_topic(topic: Topic, index: HybridIndex, llm: LLM) -> Topic:
    query = f"{topic.name}. {topic.description}"
    hits = index.search(query, k=8, mode="hybrid")
    best_sim = max((h.dense for h in hits), default=0.0)
    excerpts = "\n\n".join(h.chunk.render()[:1200] for h in hits)
    try:
        v = llm.json(messages("groundability_check", FACTORY_SYSTEM, topic=topic.name,
                              description=topic.description or "-", excerpts=excerpts),
                     _Verdict, stage="guard", max_tokens=600, temperature=0.0)
    except Exception as e:  # noqa: BLE001
        v = _Verdict(verdict="partial", missing=f"LLM check failed: {e}")
    verified, sources = [], []
    for q in v.evidence_quotes[:4]:
        for h in hits:
            if quote_in_text(q, h.chunk.text):
                verified.append(q.strip()[:300])
                sources.append(h.chunk.id)
                break
    status = v.verdict
    notes = []
    if status in ("supported", "partial") and not verified:
        status = "unsupported" if best_sim < WEAK_SIMILARITY else "partial"
        notes.append("LLM claimed support but none of its evidence quotes could be found in the documents")
    if status == "supported" and best_sim < WEAK_SIMILARITY:
        status = "partial"
        notes.append(f"weak retrieval similarity ({best_sim:.2f})")
    if v.missing:
        notes.append(f"missing: {v.missing}")
    topic.status = status
    topic.coverage_score = round(best_sim, 3)
    topic.evidence = verified
    topic.evidence_sources = sorted(set(sources))
    topic.note = "; ".join(notes)
    return topic


def run_guard(req: Requirements, index: HybridIndex, llm: LLM, log=print) -> Requirements:
    log("[guard] checking that every must-answer topic is grounded in the documents")
    kept: list[Topic] = []
    flags: list[str] = []
    for t in req.must_answer:
        t = check_topic(t, index, llm)
        log(f"  {t.status:<11} sim={t.coverage_score:.2f}  {t.name}")
        if t.status == "unsupported":
            flags.append(f"UNSUPPORTED: '{t.name}' was requested but the documents do not cover it "
                         f"({t.note or 'no evidence found'}). Moved to must-refuse; the agent will decline it.")
            req.must_refuse.append(Topic(name=t.name, description=f"Requested in the brief but NOT covered by the "
                                         f"documents. {t.description}", status="unsupported",
                                         coverage_score=t.coverage_score, note="moved by groundability guard"))
        else:
            if t.status == "partial":
                flags.append(f"PARTIAL: '{t.name}' is only partly covered ({t.note}). The agent must answer only "
                             f"the covered aspects and say what is missing.")
            kept.append(t)
    req.must_answer = kept
    if not kept:
        flags.append("CRITICAL: none of the requested topics are supported by the documents. The generated "
                     "agent will refuse almost everything; supply better documents.")
    req.groundability_flags = flags
    return req
