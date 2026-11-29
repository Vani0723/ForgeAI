"""An unreachable model (quota, network) must stop an evaluation, never be graded as a wrong answer.

Regression: a build during a daily-quota outage scored 1/9 (11%): empty answers were judged as failures,
diagnosed as 'hallucination' / 'prompt_defect', and the optimizer tried to fix them.
"""
from types import SimpleNamespace

import pytest

import forge.factory as factory_mod
from forge.runtime import AgentResponse, AgentUnavailable, require_answer


def _resp(error: str = "", answer: str = "") -> AgentResponse:
    return AgentResponse(answer=answer, citations=[], refused=False, needs_clarification=False,
                         confidence="low", retrieved=[], error=error)


def test_require_answer_raises_on_model_error():
    with pytest.raises(AgentUnavailable, match="Daily token limit"):
        require_answer(_resp(error="Daily token limit of the free LLM tier reached for x"))


def test_require_answer_passes_real_answers_through():
    r = _resp(answer="Annual leave is 24 days.")
    assert require_answer(r) is r
    # an empty but error-free answer is a genuine (bad) answer and must still be graded
    assert require_answer(_resp()).answer == ""


def test_factory_evaluate_stops_instead_of_grading_outage(monkeypatch):
    class DownRuntime:
        def __init__(self, *a, **k):
            pass

        def ask(self, question, stage=""):
            return _resp(error="Daily token limit of the free LLM tier reached for openai/gpt-oss-120b")

    class NeverJudge:
        def judge_case(self, case, resp):
            raise AssertionError("an outage must not reach the judge")

    monkeypatch.setattr(factory_mod, "AgentRuntime", DownRuntime)
    f = object.__new__(factory_mod.Factory)
    f.cfg = SimpleNamespace(workers=2)
    f.knowledge_dir, f.llm, f.docs = None, None, []
    cases = [SimpleNamespace(question="q1"), SimpleNamespace(question="q2")]
    with pytest.raises(AgentUnavailable):
        f.evaluate(None, cases, NeverJudge(), stage="agent.iter0")
