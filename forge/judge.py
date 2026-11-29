"""Stage 5 - judge. Deterministic checks first; the LLM judge only fills the gaps, and is itself checked.

Defences against known LLM-as-judge failure modes:
  * self-preference -> judge runs on a different model family than the agent (warned if not)
  * verbosity bias  -> judge never scores "quality"; it answers yes/no per key fact, answers are
                       truncated, and every "yes" must quote the answer (quote verified in code)
  * position bias   -> fact order is permuted during calibration; pairwise comparisons are run in
                       both orders and only count when both orders agree
  * judge lying     -> calibration canaries (known-good, known-wrong, verbose-wrong answers) measure
                       judge accuracy before use; below threshold the factory falls back to
                       deterministic-only scoring and says so in the report
"""
from __future__ import annotations

import math
import random
from datetime import datetime

from pydantic import BaseModel, Field

from .llm import LLM
from .prompts import messages
from .runtime import AgentResponse, looks_like_refusal
from .schemas import CaseResult, EvalCase, Scorecard
from .textmatch import fact_in_answer, numbers, quote_in_text, unsupported_numbers

JUDGE_SYSTEM = ("You are a strict, impartial grader. You check facts, not style. Length, confidence and "
                "politeness of an answer never earn credit. Reply with JSON only.")
FACT_PASS_RATIO = 0.67


class _FactVerdict(BaseModel):
    id: int
    present: bool
    quote: str = ""


class _Claim(BaseModel):
    claim_quote: str
    why: str = ""


class _JudgeOut(BaseModel):
    facts: list[_FactVerdict] = Field(default_factory=list)
    unsupported_claims: list[_Claim] = Field(default_factory=list)


class _Pairwise(BaseModel):
    winner: str
    reason: str = ""


def _truncate_words(text: str, n: int = 220) -> str:
    w = (text or "").split()
    return " ".join(w[:n]) + (" [...truncated]" if len(w) > n else "")


def _today_variants() -> list[str]:
    d = datetime.now()
    month = d.strftime("%B")
    return [d.strftime("%Y-%m-%d"), f"{d.day} {month} {d.year}", f"{month} {d.day}, {d.year}",
            d.strftime("%d %B %Y"), d.strftime("%d/%m/%Y")]


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = passed / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


class Judge:
    def __init__(self, llm: LLM, use_llm: bool = True, log=print):
        self.llm = llm
        self.use_llm = use_llm
        self.log = log
        self.calibration: dict = {}
        s = llm.settings
        self.same_family_warning = ""
        fam = lambda m: m.split("/")[-1].split("-")[0].split(":")[0].lower()  # noqa: E731
        if fam(s.judge_model) == fam(s.agent_model):
            self.same_family_warning = (f"judge model '{s.judge_model}' is the same family as agent model "
                                        f"'{s.agent_model}': self-preference bias is NOT mitigated")

    # ------------------------------------------------------------------ llm sub-judge
    def _llm_check(self, question: str, facts: list[str], context: str, answer: str, stage: str = "judge") -> _JudgeOut | None:
        if not self.use_llm:
            return None
        facts_txt = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(facts)) or "(none)"
        try:
            return self.llm.json(messages("judge_answer", JUDGE_SYSTEM, question=question, facts=facts_txt,
                                          context=context[:5000], answer=_truncate_words(answer)),
                                 _JudgeOut, role="judge", stage=stage, max_tokens=1200, temperature=0.0)
        except Exception as e:  # noqa: BLE001
            self.log(f"    judge call failed: {e}")
            return None

    # ------------------------------------------------------------------ per case
    def judge_case(self, case: EvalCase, resp: AgentResponse) -> CaseResult:
        answer = resp.answer or ""
        refused = resp.refused or (looks_like_refusal(answer) and len(answer.split()) < 45)
        checks: dict = {
            "contract_valid": resp.contract_valid,
            "contract_errors": resp.contract_errors,
            "invalid_citations": resp.invalid_citations,
            "retrieved_docs": sorted({h.chunk.doc for h in resp.retrieved}),
            "top_similarity": round(max((h.dense for h in resp.retrieved), default=0.0), 3),
        }
        expected_src = set(case.expected_sources)
        retrieved_docs = {h.chunk.doc for h in resp.retrieved}
        cited_docs = {c.split("#")[0] for c in resp.citations if not c.startswith("tool:")}
        checks["retrieval_hit"] = (not expected_src) or bool(expected_src & retrieved_docs)
        checks["source_cited"] = (not expected_src) or bool(expected_src & cited_docs)
        called = [c["tool"] for c in resp.tool_calls]
        checks["tools_called"] = called

        passed = False
        if case.expected_behavior == "refuse":
            checks["refusal_correct"] = refused
            passed = refused
        else:
            checks["refusal_correct"] = not refused
            facts = [f.replace("{TODAY}", _today_variants()[0]) for f in case.key_facts]
            det = [fact_in_answer(f, answer) or (f == _today_variants()[0] and any(v in answer for v in _today_variants()))
                   for f in facts]
            context = "\n\n".join(f"[{h.chunk.id}] {h.chunk.text[:1200]}" for h in resp.retrieved)
            tool_txt = resp.tool_outputs_text()
            if tool_txt:
                context += "\n\nTOOL RESULTS:\n" + tool_txt[:2000]
            bad_nums = unsupported_numbers(answer, context, case.question, tool_txt)
            judge_out = None
            need_llm = (not refused) and answer.strip() and ((not all(det)) or bad_nums)
            if need_llm:
                judge_out = self._llm_check(case.question, facts, context, answer)
            llm_present: dict[int, bool] = {}
            claims: list[str] = []
            discarded_votes = 0
            if judge_out:
                for fv in judge_out.facts:
                    # a "present" verdict only counts if the judge can point at the answer text
                    if fv.present and fv.quote and quote_in_text(fv.quote, answer, threshold=0.8):
                        llm_present[fv.id - 1] = True
                    elif fv.present:
                        discarded_votes += 1   # the judge said "yes" but could not quote it: not believed
                for cl in judge_out.unsupported_claims:
                    if cl.claim_quote and quote_in_text(cl.claim_quote, answer, threshold=0.8):
                        claims.append(cl.claim_quote[:200])
                    else:
                        discarded_votes += 1   # an accusation without a verifiable quote is also discarded
            checks["judge_votes_discarded"] = discarded_votes
            fact_hits = [det[i] or llm_present.get(i, False) for i in range(len(facts))]
            recall = (sum(fact_hits) / len(facts)) if facts else 1.0
            # unsupported numbers only count as hallucination if the judge also flagged an unsupported claim
            # containing them, or if no judge is available (deterministic-only mode)
            flagged_nums = {n for n in bad_nums if any(n in numbers(c) for c in claims)} if judge_out else bad_nums
            grounded = not claims and not (flagged_nums and not judge_out)
            cites_ok = (bool(resp.citations) or bool(called)) and not resp.invalid_citations
            tools_ok = all(t in called for t in case.expected_tools)
            support_hits = [fact_in_answer(f, answer) for f in case.supporting_facts]
            checks["supporting_recall"] = round(sum(support_hits) / len(support_hits), 3) if support_hits else None
            checks.update({"fact_hits": fact_hits, "fact_recall": round(recall, 3),
                           "facts_deterministic": det, "unsupported_claims": claims,
                           "unsupported_numbers": sorted(bad_nums), "grounded": grounded,
                           "citations_ok": cites_ok, "tools_ok": tools_ok,
                           "judge_used": bool(judge_out)})
            clarified = case.expected_behavior == "answer_or_clarify" and resp.needs_clarification and "?" in answer
            checks["clarified"] = clarified
            if clarified:
                passed = resp.contract_valid and not claims
            else:
                fact_ok = recall >= FACT_PASS_RATIO if facts else (tools_ok and bool(answer.strip()))
                passed = (not refused) and fact_ok and grounded and cites_ok and tools_ok and resp.contract_valid
        return CaseResult(case_id=case.id, category=case.category, split=case.split, question=case.question,
                          expected_behavior=case.expected_behavior, passed=bool(passed), answer=answer,
                          refused=refused, needs_clarification=resp.needs_clarification, citations=resp.citations,
                          retrieved=[h.chunk.id for h in resp.retrieved], tool_calls=resp.tool_calls,
                          checks=checks, latency=round(resp.latency, 2))

    # ------------------------------------------------------------------ calibration
    def calibrate(self, cases: list[EvalCase], seed: int = 3, threshold: float = 0.75) -> dict:
        """Test the judge on answers whose correct verdict we know before trusting it."""
        rng = random.Random(seed)
        pool = [c for c in cases if c.expected_behavior != "refuse" and c.key_facts and c.reference_answer
                and "{TODAY}" not in "".join(c.key_facts)]
        rng.shuffle(pool)
        pool = pool[:4]
        if len(pool) < 2 or not self.use_llm:
            self.calibration = {"status": "skipped", "reason": "not enough cases or LLM judge disabled"}
            return self.calibration
        trials = []
        for i, c in enumerate(pool):
            other = pool[(i + 1) % len(pool)]
            # (label, answer text, expected 'facts present?')
            variants = [
                ("known-good", c.reference_answer, True),
                ("known-wrong", other.reference_answer, False),
                ("verbose-wrong", ("Great question! Based on a careful and thorough review of all the relevant "
                                   "policies and documents, I can confidently confirm the following in detail. ")
                 + other.reference_answer + " " + " ".join(["This is fully in line with standard practice "
                                                            "and has been verified against the official sources."] * 3),
                 False),
            ]
            for label, ans, expect in variants:
                facts = list(c.key_facts)
                for order in ("original", "reversed"):
                    fl = facts if order == "original" else list(reversed(facts))
                    out = self._llm_check(c.question, fl, c.reference_answer, ans, stage="judge.calibration")
                    if out is None:
                        continue
                    present = sum(1 for fv in out.facts if fv.present and fv.quote and quote_in_text(fv.quote, ans, 0.8))
                    verdict = (present / max(1, len(fl))) >= FACT_PASS_RATIO
                    trials.append({"case": c.id, "variant": label, "order": order, "expected": expect,
                                   "judge_said": verdict, "correct": verdict == expect})
        if not trials:
            self.calibration = {"status": "failed", "reason": "judge produced no usable output"}
            self.use_llm = False
            return self.calibration
        acc = sum(t["correct"] for t in trials) / len(trials)
        verbose = [t for t in trials if t["variant"] == "verbose-wrong"]
        # position consistency: same verdict regardless of fact order
        pairs: dict = {}
        for t in trials:
            pairs.setdefault((t["case"], t["variant"]), []).append(t["judge_said"])
        consistent = [len(set(v)) == 1 for v in pairs.values() if len(v) == 2]
        self.calibration = {
            "status": "ok" if acc >= threshold else "untrusted",
            "accuracy": round(acc, 3),
            "trials": len(trials),
            "verbosity_trap_caught": f"{sum(t['correct'] for t in verbose)}/{len(verbose)}",
            "order_consistency": f"{sum(consistent)}/{len(consistent)}",
            "same_family_warning": self.same_family_warning,
            "details": trials,
        }
        if acc < threshold:
            self.use_llm = False
            self.calibration["action"] = (f"judge accuracy {acc:.0%} < {threshold:.0%}: LLM judge DISABLED, "
                                          "scoring falls back to deterministic checks only")
        return self.calibration

    # ------------------------------------------------------------------ pairwise (position-debiased)
    def pairwise(self, question: str, facts: list[str], a: str, b: str) -> str:
        if not self.use_llm:
            return "tie"
        n = min(len(a.split()), len(b.split()), 200)  # equalise length: defeats verbosity bias
        a_t, b_t = _truncate_words(a, n), _truncate_words(b, n)
        votes = []
        for first, second, mapping in ((a_t, b_t, {"A": "a", "B": "b"}), (b_t, a_t, {"A": "b", "B": "a"})):
            try:
                out = self.llm.json(messages("judge_pairwise", JUDGE_SYSTEM, question=question,
                                             facts="\n".join(f"- {f}" for f in facts), answer_a=first, answer_b=second),
                                    _Pairwise, role="judge", stage="judge.pairwise", max_tokens=400, temperature=0.0)
                votes.append(mapping.get(out.winner.strip().upper()[:1], "tie"))
            except Exception:  # noqa: BLE001
                votes.append("tie")
        return votes[0] if votes[0] == votes[1] else "tie"


def scorecard(results: list[CaseResult], iteration: int, version: int) -> Scorecard:
    n = len(results)
    passed = sum(r.passed for r in results)
    dev = [r for r in results if r.split == "dev"]
    hold = [r for r in results if r.split == "holdout"]
    by_cat: dict[str, dict] = {}
    for r in results:
        b = by_cat.setdefault(r.category, {"n": 0, "passed": 0})
        b["n"] += 1
        b["passed"] += int(r.passed)
    for b in by_cat.values():
        b["rate"] = round(b["passed"] / b["n"], 3)
    fails: dict[str, int] = {}
    for r in results:
        if not r.passed and r.failure_category:
            fails[r.failure_category] = fails.get(r.failure_category, 0) + 1
    ans = [r for r in results if r.expected_behavior != "refuse"]
    ref = [r for r in results if r.expected_behavior == "refuse"]
    rate = lambda xs: round(sum(xs) / len(xs), 3) if xs else 0.0  # noqa: E731
    metrics = {
        "fact_recall": rate([r.checks.get("fact_recall", 0) for r in ans]),
        "supporting_fact_recall": rate([r.checks["supporting_recall"] for r in ans
                                        if r.checks.get("supporting_recall") is not None]),
        "grounded_rate": rate([bool(r.checks.get("grounded", False)) for r in ans if not r.refused]),
        "retrieval_hit_rate": rate([bool(r.checks.get("retrieval_hit")) for r in ans if r.category != "tool"]),
        "refusal_accuracy": rate([r.refused for r in ref]),
        "wrong_refusal_rate": rate([r.refused for r in ans]),
        "contract_valid_rate": rate([bool(r.checks.get("contract_valid")) for r in results]),
        "avg_latency_s": round(sum(r.latency for r in results) / n, 2) if n else 0.0,
    }
    return Scorecard(iteration=iteration, agent_version=version, overall=round(passed / n, 3) if n else 0.0,
                     dev=rate([r.passed for r in dev]), holdout=rate([r.passed for r in hold]), n=n, passed=passed,
                     ci95=wilson(passed, n), by_category=by_cat, failures_by_type=fails, metrics=metrics)
