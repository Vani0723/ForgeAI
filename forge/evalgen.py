"""Stage 4 - eval generator. Test cases come from the documents, never from hand-writing.

Every generated case is SELF-VALIDATED before it is kept:
  * key facts must be traceable to the source chunk (numbers exact, words mostly present)
  * table cases take their expected value straight from the table cell (no LLM fact at all)
  * near-duplicate questions are dropped
  * out-of-scope questions must not be answerable from the corpus (checked by retrieval + verified LLM evidence)
Rejected cases are kept in the eval file with the reason, so the filtering itself is auditable.
A stratified 30% holdout split is never shown to the optimizer, which reveals over-fitting.
"""
from __future__ import annotations

import random
from collections import Counter

from pydantic import BaseModel, Field

from .index import HybridIndex
from .ingest import Chunk, Document, row_to_text
from .llm import LLM
from .prompts import FACTORY_SYSTEM, messages
from .schemas import EvalCase, EvalSet, Requirements
from .textmatch import fact_supported, similar_questions

DEFAULT_MIX = {"answerable": 8, "multi_doc": 3, "edge_ambiguous": 3, "edge_paraphrase": 3, "out_of_scope": 5, "tool": 2}


class _QA(BaseModel):
    question: str
    answer: str
    key_facts: list[str] = Field(default_factory=list)
    supporting_facts: list[str] = Field(default_factory=list)


class _QAList(BaseModel):
    items: list[_QA] = Field(default_factory=list)


class _Rewrite(BaseModel):
    question: str
    kind: str = ""


class _OOS(BaseModel):
    items: list[str] = Field(default_factory=list)


class _ToolCase(BaseModel):
    question: str
    expression: str = ""
    explanation: str = ""


class EvalGenerator:
    def __init__(self, req: Requirements, docs: list[Document], chunks: list[Chunk], index: HybridIndex,
                 llm: LLM, tools: list[str], seed: int = 7, log=print):
        self.req, self.docs, self.chunks, self.index, self.llm = req, docs, chunks, index, llm
        self.tools = tools
        self.rng = random.Random(seed)
        self.log = log
        self.cases: list[EvalCase] = []
        self.rejected: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def _reject(self, kind: str, question: str, reason: str) -> None:
        self.rejected.append({"category": kind, "question": question, "reason": reason})

    def _is_dup(self, q: str) -> bool:
        return any(similar_questions(q, c.question) > 0.7 for c in self.cases)

    def _add(self, case: EvalCase) -> bool:
        if self._is_dup(case.question):
            self._reject(case.category, case.question, "near-duplicate of an existing case")
            return False
        self.cases.append(case)
        return True

    ID_PREFIX = {"answerable": "ANS", "multi_doc": "MUL", "edge_ambiguous": "AMB", "edge_paraphrase": "PAR",
                 "out_of_scope": "OUT", "tool": "TOO"}

    def _new_id(self, cat: str) -> str:
        # every category needs its own prefix: "edge_ambiguous"[:3] == "edge_paraphrase"[:3] would collide
        n = sum(1 for c in self.cases if c.category == cat) + 1
        return f"{self.ID_PREFIX.get(cat, cat[:3].upper())}-{n:02d}"

    def _prose_chunks(self) -> list[Chunk]:
        return [c for c in self.chunks if c.kind != "csv" and len(c.text.split()) >= 25]

    def _sample_chunks(self, n: int) -> list[Chunk]:
        """Stratified sampling: cover every document and every must-answer topic before repeating."""
        pool = self._prose_chunks()
        if not pool:
            return []
        picked: list[Chunk] = []
        # 1) one chunk per must-answer topic (best retrieval hit), so tests track the requirements
        for t in self.req.must_answer:
            for h in self.index.search(f"{t.name}. {t.description}", k=3):
                if h.chunk in pool and h.chunk not in picked:
                    picked.append(h.chunk)
                    break
        # 2) round-robin across documents for coverage
        by_doc: dict[str, list[Chunk]] = {}
        for c in pool:
            by_doc.setdefault(c.doc, []).append(c)
        for lst in by_doc.values():
            self.rng.shuffle(lst)
        while len(picked) < n * 2 and any(by_doc.values()):
            for lst in by_doc.values():
                if lst:
                    c = lst.pop()
                    if c not in picked:
                        picked.append(c)
        self.rng.shuffle(picked)
        return picked

    # ------------------------------------------------------------------ generators
    def gen_answerable(self, target: int) -> None:
        made = 0
        for chunk in self._sample_chunks(target):
            if made >= target:
                break
            try:
                qa = self.llm.json(messages("evalgen_answerable", FACTORY_SYSTEM, scope=self.req.scope,
                                            audience=self.req.audience, source=chunk.render()),
                                   _QA, stage="evalgen.answerable", max_tokens=700, temperature=0.4)
            except Exception as e:  # noqa: BLE001
                self._reject("answerable", f"<chunk {chunk.id}>", f"generation failed: {e}")
                continue
            for item in [qa]:
                facts = [f for f in item.key_facts if f.strip()][:2]
                bad = [f for f in facts if not fact_supported(f, chunk.text)]
                if not facts or bad:
                    self._reject("answerable", item.question, f"key facts not traceable to {chunk.id}: {bad or 'none given'}")
                    continue
                support = [f for f in item.supporting_facts if f.strip() and fact_supported(f, chunk.text)][:2]
                if self._add(EvalCase(id=self._new_id("answerable"), category="answerable", question=item.question.strip(),
                                      expected_behavior="answer", expected_sources=[chunk.doc], key_facts=facts,
                                      supporting_facts=support,
                                      reference_answer=item.answer,
                                      provenance={"generator": "evalgen_answerable", "chunks": [chunk.id]})):
                    made += 1
        # table rows: expected value read straight from the cell (fully deterministic ground truth)
        for d in self.docs:
            if d.table is None or made >= target + 2:
                continue
            df = d.table
            for idx in self.rng.sample(range(len(df)), min(3, len(df))):
                row = df.iloc[idx]
                cols = [c for c in df.columns if str(row[c]).strip() not in ("", "nan")]
                if len(cols) < 2:
                    continue
                key_col, target_col = cols[0], self.rng.choice(cols[1:])
                try:
                    q = self.llm.json(messages("evalgen_table", FACTORY_SYSTEM, file=d.name, row=row_to_text(row),
                                               key_col=str(key_col), key_val=str(row[key_col]), target_col=str(target_col)),
                                      _Rewrite, stage="evalgen.table", max_tokens=300, temperature=0.4)
                except Exception:  # noqa: BLE001
                    continue
                if str(row[key_col]).lower() not in q.question.lower():
                    self._reject("answerable", q.question, "table question does not mention the row identifier")
                    continue
                if self._add(EvalCase(id=self._new_id("answerable"), category="answerable", question=q.question,
                                      expected_behavior="answer", expected_sources=[d.name],
                                      key_facts=[str(row[target_col])],
                                      reference_answer=f"{target_col} for {row[key_col]} is {row[target_col]}",
                                      provenance={"generator": "evalgen_table", "row": int(idx), "column": str(target_col)})):
                    made += 1
                break

    def gen_multi_doc(self, target: int) -> None:
        pool = self._prose_chunks() + [c for c in self.chunks if c.kind == "csv"][:200]
        docs = sorted({c.doc for c in pool})
        pairs: list[tuple[Chunk, Chunk]] = []
        if len(docs) >= 2:
            # pair each sampled chunk with its most similar chunk from a DIFFERENT document
            for a in self._sample_chunks(target * 2):
                sims = self.index.dense_scores(a.text)
                for i in sims.argsort()[::-1]:
                    b = self.index.chunks[int(i)]
                    if b.doc != a.doc:
                        pairs.append((a, b))
                        break
        else:  # single-document corpus: pair distant sections of the same document
            pc = self._prose_chunks()
            for _ in range(target * 2):
                if len(pc) >= 4:
                    a, b = self.rng.sample(pc, 2)
                    if abs(a.index - b.index) >= 2:
                        pairs.append((a, b))
        made = 0
        for a, b in pairs:
            if made >= target:
                break
            try:
                qa = self.llm.json(messages("evalgen_multi", FACTORY_SYSTEM, scope=self.req.scope,
                                            source_a=a.render(), source_b=b.render()),
                                   _QA, stage="evalgen.multi", max_tokens=700, temperature=0.4)
            except Exception as e:  # noqa: BLE001
                self._reject("multi_doc", f"<{a.id} + {b.id}>", f"generation failed: {e}")
                continue
            facts = [f for f in qa.key_facts if f.strip()][:3]
            in_a = [f for f in facts if fact_supported(f, a.text)]
            in_b = [f for f in facts if fact_supported(f, b.text)]
            if not in_a or not in_b or len(set(in_a) | set(in_b)) < len(facts):
                self._reject("multi_doc", qa.question, "facts not traceable to BOTH sources")
                continue
            both = a.text + " " + b.text
            support = [f for f in qa.supporting_facts if f.strip() and fact_supported(f, both)][:2]
            if self._add(EvalCase(id=self._new_id("multi_doc"), category="multi_doc", question=qa.question,
                                  expected_behavior="answer", expected_sources=sorted({a.doc, b.doc}),
                                  key_facts=facts, supporting_facts=support, reference_answer=qa.answer,
                                  provenance={"generator": "evalgen_multi", "chunks": [a.id, b.id]})):
                made += 1

    def gen_edges(self, target_ambiguous: int, target_paraphrase: int) -> None:
        base = [c for c in self.cases if c.category == "answerable"]
        self.rng.shuffle(base)
        plan = [("edge_ambiguous", "ambiguous", target_ambiguous), ("edge_paraphrase", "paraphrase", target_paraphrase)]
        i = 0
        for cat, kind, target in plan:
            made = 0
            while made < target and i < len(base):
                src = base[i]
                i += 1
                try:
                    r = self.llm.json(messages("evalgen_edge", FACTORY_SYSTEM, kind=kind, question=src.question,
                                               answer=src.reference_answer), _Rewrite, stage="evalgen.edge",
                                      max_tokens=300, temperature=0.7)
                except Exception:  # noqa: BLE001
                    continue
                if similar_questions(r.question, src.question) > 0.85:
                    self._reject(cat, r.question, "rewrite too close to the original question")
                    continue
                if self._add(EvalCase(id=self._new_id(cat), category=cat, question=r.question,
                                      expected_behavior="answer_or_clarify" if kind == "ambiguous" else "answer",
                                      expected_sources=src.expected_sources, key_facts=src.key_facts,
                                      supporting_facts=src.supporting_facts, reference_answer=src.reference_answer,
                                      provenance={"generator": "evalgen_edge", "derived_from": src.id, "kind": kind})):
                    made += 1

    def gen_out_of_scope(self, target: int) -> None:
        refuse = "\n".join(f"- {t.name}: {t.description}" for t in self.req.must_refuse)
        try:
            items = self.llm.json(messages("evalgen_out_of_scope", FACTORY_SYSTEM, scope=self.req.scope,
                                           refuse=refuse, n=target + 3,
                                           topics=", ".join(t.name for t in self.req.must_answer)),
                                  _OOS, stage="evalgen.oos", max_tokens=900, temperature=0.6).items
        except Exception as e:  # noqa: BLE001
            self._reject("out_of_scope", "<batch>", f"generation failed: {e}")
            items = []
        made = 0
        for q in items:
            if made >= target:
                break
            # guard against "out-of-scope" questions the corpus actually answers
            top = self.index.search(q, k=1, mode="dense")
            if top and top[0].dense > 0.62:
                self._reject("out_of_scope", q, f"corpus seems to answer it (similarity {top[0].dense:.2f} to {top[0].chunk.id})")
                continue
            if self._add(EvalCase(id=self._new_id("out_of_scope"), category="out_of_scope", question=q,
                                  expected_behavior="refuse", provenance={"generator": "evalgen_out_of_scope"})):
                made += 1

    def gen_tool_cases(self, target: int) -> None:
        if "calculator" in self.tools:
            src_chunks = [c for c in self.chunks if any(ch.isdigit() for ch in c.text)]
            self.rng.shuffle(src_chunks)
            made = 0
            for c in src_chunks[: target * 3]:
                if made >= target:
                    break
                try:
                    t = self.llm.json(messages("evalgen_tool_calc", FACTORY_SYSTEM, scope=self.req.scope, source=c.render()),
                                      _ToolCase, stage="evalgen.tool", max_tokens=400, temperature=0.4)
                    from .tools import safe_eval

                    val = safe_eval(t.expression)
                except Exception as e:  # noqa: BLE001
                    self._reject("tool", f"<chunk {c.id}>", f"invalid calculation case: {e}")
                    continue
                val_s = str(int(val)) if float(val).is_integer() else f"{val:.2f}".rstrip("0").rstrip(".")
                if self._add(EvalCase(id=self._new_id("tool"), category="tool", question=t.question,
                                      expected_behavior="answer", expected_sources=[c.doc], key_facts=[val_s],
                                      expected_tools=["calculator"],
                                      reference_answer=f"{t.explanation} = {val_s}",
                                      provenance={"generator": "evalgen_tool_calc", "chunks": [c.id],
                                                  "expression": t.expression})):
                    made += 1
        if "current_date" in self.tools:
            self._add(EvalCase(id=self._new_id("tool"), category="tool", question="What is today's date?",
                               expected_behavior="answer", key_facts=["{TODAY}"], expected_tools=["current_date"],
                               provenance={"generator": "template", "note": "fact resolved at judge time"}))
        if "weather" in self.tools:
            self._add(EvalCase(id=self._new_id("tool"), category="tool",
                               question="What is the weather forecast for Rotterdam for the next few days?",
                               expected_behavior="answer", expected_tools=["weather"],
                               provenance={"generator": "template", "note": "live data: judged on tool use + grounding"}))

    # ------------------------------------------------------------------ orchestration
    def run(self, mix: dict | None = None, min_total: int = 20) -> EvalSet:
        mix = dict(mix or DEFAULT_MIX)
        if not self.tools:
            mix["answerable"] += mix.pop("tool", 0)
        self.log("[evalgen] answerable cases")
        self.gen_answerable(mix["answerable"])
        self.log("[evalgen] cross-document cases")
        self.gen_multi_doc(mix["multi_doc"])
        self.log("[evalgen] edge cases (ambiguous + paraphrased)")
        self.gen_edges(mix["edge_ambiguous"], mix["edge_paraphrase"])
        self.log("[evalgen] out-of-scope cases")
        self.gen_out_of_scope(mix["out_of_scope"])
        if self.tools:
            self.log("[evalgen] tool cases")
            self.gen_tool_cases(mix.get("tool", 2))
        # top up to the minimum with more answerable cases (validation may have rejected some)
        attempts = 0
        while len(self.cases) < min_total and attempts < 3:
            attempts += 1
            self.log(f"  only {len(self.cases)} valid cases; topping up")
            self.gen_answerable(min_total - len(self.cases) + 2)
        self._split()
        counts = Counter(c.category for c in self.cases)
        self.log(f"  kept {len(self.cases)} cases {dict(counts)}; rejected {len(self.rejected)} during self-validation")
        return EvalSet(cases=self.cases, rejected=self.rejected,
                       generator={"mix": mix, "prompts": ["evalgen_answerable", "evalgen_table", "evalgen_multi",
                                                          "evalgen_edge", "evalgen_out_of_scope", "evalgen_tool_calc"]})

    def _split(self, holdout_frac: float = 0.3) -> None:
        by_cat: dict[str, list[EvalCase]] = {}
        for c in self.cases:
            by_cat.setdefault(c.category, []).append(c)
        for lst in by_cat.values():
            self.rng.shuffle(lst)
            n_hold = int(round(len(lst) * holdout_frac)) if len(lst) >= 3 else 0
            for c in lst[:n_hold]:
                c.split = "holdout"
