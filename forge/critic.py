"""Stage 6a - critic: put every failure into exactly one category, using the trace (not vibes).

Categories (from the assignment): retrieval_miss | prompt_defect | hallucination | wrong_refusal.
Each failure also gets a subtype that tells the optimizer which lever to pull.
The rules are deterministic, so the classification is reproducible and explainable.
"""
from __future__ import annotations

from .schemas import CaseResult

CATEGORIES = ("retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal")


def classify(r: CaseResult) -> tuple[str, str, str]:
    """Return (category, subtype, human-readable diagnosis) for a failed case."""
    c = r.checks
    if r.expected_behavior == "refuse":
        if c.get("top_similarity", 1.0) < 0.35:
            return ("hallucination", "answered_without_context",
                    f"Answered a must-refuse question although nothing relevant was retrieved "
                    f"(top similarity {c.get('top_similarity')}). The answer can only come from the model's own knowledge.")
        return ("prompt_defect", "scope_leak",
                "Answered a question the requirements say must be refused. The refusal policy did not stop it.")
    if r.refused:
        if not c.get("retrieval_hit", True):
            return ("retrieval_miss", "refused_no_source",
                    f"Refused because the expected source was not retrieved (got {c.get('retrieved_docs')}).")
        return ("wrong_refusal", "over_refusal",
                "Refused an in-scope question even though the expected source was in the retrieved context.")
    if not c.get("contract_valid", True):
        return ("prompt_defect", "contract", f"Output contract violated: {c.get('contract_errors')}")
    if not c.get("tools_ok", True):
        return ("prompt_defect", "tool_use", f"Expected tool(s) not called; called {c.get('tools_called')}.")
    if not c.get("grounded", True):
        return ("hallucination", "unsupported_claims",
                f"Answer contains claims not supported by the context: {c.get('unsupported_claims')}")
    if c.get("fact_recall", 1.0) < 0.67:
        if not c.get("retrieval_hit", True):
            return ("retrieval_miss", "missing_source",
                    f"Key facts missing and the expected source was never retrieved (got {c.get('retrieved_docs')}).")
        return ("prompt_defect", "incomplete",
                f"Source was retrieved but the answer left out key facts (recall {c.get('fact_recall')}).")
    if not c.get("citations_ok", True):
        return ("prompt_defect", "citation",
                f"Missing or fabricated citations (invalid: {c.get('invalid_citations')}).")
    return ("prompt_defect", "other", "Failed a check that does not fit the other categories.")


def annotate(results: list[CaseResult]) -> list[CaseResult]:
    for r in results:
        if r.passed:
            r.failure_category, r.diagnosis = None, ""
            continue
        cat, sub, diag = classify(r)
        r.failure_category = cat
        r.checks["failure_subtype"] = sub
        r.diagnosis = diag
    return results
