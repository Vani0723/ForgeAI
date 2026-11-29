"""Stage 1 - intake interviewer: profile the documents, ask <= 5 questions, write requirements."""
from __future__ import annotations

from typing import Callable

from pydantic import BaseModel, Field

from .ingest import Document
from .llm import LLM
from .prompts import FACTORY_SYSTEM, messages
from .schemas import Clarification, DocProfile, Requirements, Topic

MAX_QUESTIONS = 5


class _Profile(BaseModel):
    summary: str
    topics: list[str] = Field(default_factory=list)


class _Question(BaseModel):
    question: str
    why: str = ""
    default_answer: str = ""


class _Questions(BaseModel):
    questions: list[_Question] = Field(default_factory=list)


class _TopicIn(BaseModel):
    name: str
    description: str = ""


class _ReqDraft(BaseModel):
    agent_name: str
    scope: str
    audience: str
    tone: str
    must_answer: list[_TopicIn]
    must_refuse: list[_TopicIn] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)


def _excerpt(doc: Document, max_words: int = 1400) -> str:
    if doc.table is not None:
        df = doc.table
        return (f"TABLE with {len(df)} rows. Columns: {list(df.columns)}\nSample rows:\n"
                f"{df.head(12).to_csv(index=False)}")
    words = doc.text.split()
    if len(words) <= max_words:
        return doc.text
    # beginning + middle + end so long documents are not judged by their first page only
    third = max_words // 3
    mid = len(words) // 2
    return " ".join(words[:third]) + "\n[...]\n" + " ".join(words[mid : mid + third]) + "\n[...]\n" + " ".join(words[-third:])


def profile_documents(docs: list[Document], llm: LLM, log=print) -> list[DocProfile]:
    profiles = []
    for d in docs:
        log(f"  profiling {d.name} ({d.kind}, {d.words:,} words)")
        try:
            p = llm.json(messages("profile_document", FACTORY_SYSTEM, name=d.name, kind=d.kind, excerpt=_excerpt(d)),
                         _Profile, stage="intake.profile", max_tokens=500)
            summary, topics = p.summary, p.topics[:12]
        except Exception as e:  # noqa: BLE001
            log(f"    profile failed ({e}); using fallback")
            summary, topics = d.text[:300], []
        profiles.append(DocProfile(
            name=d.name, kind=d.kind, words=d.words, pages=d.pages,
            rows=len(d.table) if d.table is not None else None,
            columns=[str(c) for c in d.table.columns] if d.table is not None else [],
            summary=summary, topics=topics))
    return profiles


def _profiles_text(profiles: list[DocProfile]) -> str:
    lines = []
    for p in profiles:
        extra = f", {p.rows} rows, columns {p.columns}" if p.rows is not None else f", {p.words} words"
        lines.append(f"- {p.name} ({p.kind}{extra})\n  summary: {p.summary}\n  topics: {', '.join(p.topics)}")
    return "\n".join(lines)


def generate_questions(brief: str, profiles: list[DocProfile], llm: LLM) -> list[Clarification]:
    try:
        q = llm.json(messages("intake_questions", FACTORY_SYSTEM, brief=brief, documents=_profiles_text(profiles),
                              max_questions=MAX_QUESTIONS), _Questions, stage="intake.questions", max_tokens=900)
        items = q.questions
    except Exception:  # noqa: BLE001
        items = []
    out = []
    for item in items[:MAX_QUESTIONS]:  # hard cap, whatever the model says
        if item.question.strip():
            out.append(Clarification(question=item.question.strip(), why=item.why, answer=item.default_answer,
                                     source="auto-assumed"))
    return out


def ask_cli(clarifications: list[Clarification]) -> list[Clarification]:
    """Interactive CLI dialogue. Enter keeps the factory's proposed default."""
    print(f"\nForgeAI has {len(clarifications)} clarifying question(s). Press Enter to accept the proposed default.\n")
    for i, c in enumerate(clarifications, 1):
        print(f"Q{i}. {c.question}")
        if c.why:
            print(f"    (why: {c.why})")
        ans = input(f"    [default: {c.answer}] > ").strip()
        if ans:
            c.answer, c.source = ans, "requester"
    return clarifications


def draft_requirements(brief: str, profiles: list[DocProfile], clarifications: list[Clarification],
                       llm: LLM) -> Requirements:
    qa = "\n".join(f"Q: {c.question}\nA: {c.answer} ({c.source})" for c in clarifications) or "(no questions asked)"
    d = llm.json(messages("intake_requirements", FACTORY_SYSTEM, brief=brief, documents=_profiles_text(profiles),
                          qa=qa), _ReqDraft, stage="intake.requirements", max_tokens=1400)
    must_refuse = [Topic(name=t.name, description=t.description) for t in d.must_refuse]
    if not any("unrelated" in t.name.lower() or "off-topic" in t.name.lower() for t in must_refuse):
        must_refuse.append(Topic(name="Unrelated / off-topic requests",
                                 description="Anything outside the agent's scope (general knowledge, coding, other domains)."))
    return Requirements(
        agent_name=d.agent_name.strip() or "Generated Assistant",
        brief=brief, scope=d.scope, audience=d.audience, tone=d.tone,
        must_answer=[Topic(name=t.name, description=t.description) for t in d.must_answer][:12],
        must_refuse=must_refuse[:10], constraints=d.constraints[:10],
        clarifications=clarifications, documents=profiles,
    )


def run_intake(brief: str, docs: list[Document], llm: LLM, interactive: bool,
               answer_fn: Callable[[list[Clarification]], list[Clarification]] | None = None,
               log=print) -> Requirements:
    log("[intake] profiling documents")
    profiles = profile_documents(docs, llm, log)
    log("[intake] generating clarifying questions")
    clar = generate_questions(brief, profiles, llm)
    if answer_fn is not None:
        clar = answer_fn(clar)
    elif interactive:
        clar = ask_cli(clar)
    else:
        log(f"  unattended mode: {len(clar)} question(s) answered with the factory's stated assumptions")
    log("[intake] drafting requirements")
    return draft_requirements(brief, profiles, clar, llm)
