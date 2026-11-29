"""Stage 6b - optimizer: one targeted fix per failure category. Never a full regeneration.

Levers:
  retrieval_miss  -> retrieval parameters, chosen by probing WHERE the expected source actually ranks
  hallucination   -> grounding_rules section patch + temperature 0
  wrong_refusal   -> refusal_policy section patch
  prompt_defect   -> the section matching the subtype (output_format / tool_guidance / refusal_policy / grounding_rules)

Every LLM-written patch is checked before it is accepted:
  * it must keep the code-owned guardrail keywords of that section
  * it must not leak eval questions or expected answers into the prompt (that would be teaching to the test)
  * on failure, a deterministic fallback rule is used instead
The optimizer only ever sees DEV failures. Holdout cases are invisible to it.
"""
from __future__ import annotations

import statistics
from collections import defaultdict

from pydantic import BaseModel

from .index import HybridIndex
from .llm import LLM
from .prompts import FACTORY_SYSTEM, messages
from .schemas import AgentDefinition, CaseResult, Change, EvalCase
from .textmatch import normalize, similar_questions

SUBTYPE_SECTION = {
    "contract": "output_format",
    "citation": "output_format",
    "tool_use": "tool_guidance",
    "scope_leak": "refusal_policy",
    "answered_without_context": "refusal_policy",
    "over_refusal": "refusal_policy",
    "unsupported_claims": "grounding_rules",
    "incomplete": "grounding_rules",
    "other": "tone_style",
}

REQUIRED_KEYWORDS = {
    "grounding_rules": ["context", "refused"],
    "output_format": ['"answer"', '"citations"', '"refused"'],
    "refusal_policy": ["refused"],
}

FALLBACK_RULES = {
    "contract": "- Your ENTIRE reply must be a single JSON object that starts with { and ends with }. No text before or after it.",
    "citation": "- Every answer that is not a refusal MUST include at least one citation id copied exactly from the CONTEXT brackets.",
    "tool_use": "- When a question involves a calculation, a table record or a date, call the matching tool FIRST, then answer from its result.",
    "scope_leak": "- Before answering, check the question against the refusal list above. If it matches any item, refuse even if you know the answer.",
    "answered_without_context": "- If none of the CONTEXT excerpts is about the question, you MUST refuse. Never answer from general knowledge.",
    "over_refusal": "- If any CONTEXT excerpt answers the question, even partially or under different wording, answer it. Refuse only when nothing relevant is present.",
    "unsupported_claims": "- After drafting, re-check each sentence: if you cannot point to a context id that states it, delete that sentence.",
    "incomplete": "- Include every condition, exception, limit and number from the excerpts that bears on the question, not just the first one.",
    "other": "- Answer the exact question asked first, in one sentence, before giving any details.",
}


class _Patch(BaseModel):
    new_text: str
    rationale: str = ""


class Optimizer:
    def __init__(self, llm: LLM, all_cases: list[EvalCase], log=print):
        self.llm = llm
        self.all_cases = all_cases
        self.tried: set[str] = set()
        self.tried_texts: set[tuple[str, str]] = set()      # (section, text) of every patch already tried
        self.reverted: dict[str, list[str]] = defaultdict(list)  # section -> feedback on reverted patches
        self.events: list[dict] = []   # every patch the optimizer refused to trust (shown in the Trust Ledger)
        self.iteration = 0
        self.log = log

    def record_revert(self, changes: list[Change], broke: list[str]) -> None:
        """Called by the loop when an iteration is reverted, so the next attempt does something different."""
        for ch in changes:
            if ch.target.startswith("prompt."):
                sec = ch.target.split(".", 1)[1]
                self.reverted[sec].append(f"This edit was tried and REVERTED because it broke other cases "
                                          f"({', '.join(broke) or 'no net gain'}):\n\"\"\"{ch.after[:900]}\"\"\"")

    # ------------------------------------------------------------------ guards against teaching-to-the-test
    def _leaks(self, text: str) -> str | None:
        norm = normalize(text)
        for c in self.all_cases:
            for line in text.splitlines():
                if len(line.split()) >= 5 and similar_questions(line, c.question) > 0.6:
                    return f"copies eval question {c.id}"
            for f in c.key_facts:
                nf = normalize(f)
                if len(nf) >= 18 and nf in norm:
                    return f"contains expected answer fact of {c.id}"
        return None

    def _patch_section(self, defn: AgentDefinition, section: str, category: str, subtypes: list[str],
                       failures: list[CaseResult]) -> tuple[str, str]:
        current = defn.prompt_sections.get(section, "")
        examples = "\n\n".join(
            f"- Question: {r.question}\n  Agent answer: {r.answer[:300]}\n  Problem: {r.diagnosis}" for r in failures[:4])
        history = "\n\n".join(self.reverted.get(section, [])) or "none"
        try:
            p = self.llm.json(messages("optimizer_patch", FACTORY_SYSTEM, section=section, current=current or "(empty)",
                                       category=category, subtypes=", ".join(sorted(set(subtypes))), examples=examples,
                                       history=history),
                              _Patch, stage="optimizer.patch", max_tokens=900,
                              temperature=0.2 if history == "none" else 0.6)
            new = p.new_text.strip()
            problems = []
            if not new:
                problems.append("empty patch")
            if (section, new) in self.tried_texts:
                problems.append("identical to a patch that was already tried")
            if len(new.split()) > max(300, 2.5 * len(current.split())):
                problems.append("patch too long")
            for kw in REQUIRED_KEYWORDS.get(section, []):
                if kw.lower() in current.lower() and kw.lower() not in new.lower():
                    problems.append(f"dropped required guardrail keyword {kw}")
            leak = self._leaks(new)
            if leak:
                problems.append(f"leakage: {leak}")
            if not problems:
                self.tried_texts.add((section, new))
                return new, f"LLM patch: {p.rationale}"
            self.log(f"    patch for {section} rejected ({'; '.join(problems)}); using deterministic rule")
            self.events.append({"iteration": self.iteration, "section": section, "kind": "patch_rejected",
                                "problems": problems, "rejected_text": new[:600]})
        except Exception as e:  # noqa: BLE001
            self.log(f"    patch generation failed ({e}); using deterministic rule")
            self.events.append({"iteration": self.iteration, "section": section, "kind": "patch_failed",
                                "problems": [str(e)[:200]]})
        rules = [FALLBACK_RULES[s] for s in dict.fromkeys(subtypes) if s in FALLBACK_RULES and FALLBACK_RULES[s] not in current]
        new = (current + "\n" + "\n".join(rules)).strip()
        if not rules or (section, new) in self.tried_texts:
            return current, "no new rule available"
        self.tried_texts.add((section, new))
        return new, "deterministic fallback rule(s) appended"

    # ------------------------------------------------------------------ retrieval probing
    def _retrieval_fix(self, defn: AgentDefinition, failures: list[CaseResult], cases: dict[str, EvalCase],
                       index: HybridIndex) -> tuple[str, str, str, str] | None:
        r = defn.retrieval
        ranks = []
        for f in failures:
            exp = set(cases[f.case_id].expected_sources)
            hits = index.search(f.question, k=25, mode=r.mode, bm25_weight=r.bm25_weight)
            rank = next((i + 1 for i, h in enumerate(hits) if h.chunk.doc in exp), None)
            ranks.append(rank)
        found = [x for x in ranks if x is not None]
        med = statistics.median(found) if found else None
        evidence = f"expected source rank per miss: {ranks}"
        options = []
        if found and med is not None and med <= 12 and r.top_k < 10:
            options.append(("retrieval.top_k", str(r.top_k), str(min(10, max(r.top_k + 2, int(med) + 1))),
                            f"expected sources sit just below the cut-off (median rank {med}); widen top_k. {evidence}"))
        if r.expand_neighbors == 0:
            options.append(("retrieval.expand_neighbors", "0", "1",
                            f"answers may straddle chunk boundaries; include adjacent chunks. {evidence}"))
        new_w = 0.75 if r.bm25_weight < 0.7 else 0.35
        options.append(("retrieval.bm25_weight", str(r.bm25_weight), str(new_w),
                        f"rebalance lexical vs semantic ranking ({'more lexical' if new_w > r.bm25_weight else 'more semantic'}). {evidence}"))
        if r.chunk_size > 110:
            options.append(("retrieval.chunk_size", str(r.chunk_size), str(max(100, int(r.chunk_size * 0.65))),
                            f"smaller, more focused chunks. {evidence}"))
        for target, before, after, why in options:
            key = f"{target}={after}"
            if key not in self.tried:
                self.tried.add(key)
                return target, before, after, why
        return None

    # ------------------------------------------------------------------ main
    def propose(self, defn: AgentDefinition, results: list[CaseResult], cases: list[EvalCase],
                index: HybridIndex, iteration: int, max_fixes: int = 2) -> tuple[AgentDefinition, list[Change]]:
        self.iteration = iteration
        dev_fail = [r for r in results if not r.passed and r.split == "dev" and r.failure_category]
        case_map = {c.id: c for c in cases}
        groups: dict[str, list[CaseResult]] = defaultdict(list)
        for r in dev_fail:
            groups[r.failure_category].append(r)
        new = defn.model_copy(deep=True)
        changes: list[Change] = []
        touched_sections: set[str] = set()
        for category, fails in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            if len(changes) >= max_fixes:
                break
            ids = [f.case_id for f in fails]
            if category == "retrieval_miss":
                fix = self._retrieval_fix(new, fails, case_map, index)
                if fix is None:
                    continue
                target, before, after, why = fix
                field = target.split(".", 1)[1]
                cast = type(getattr(new.retrieval, field))
                setattr(new.retrieval, field, cast(float(after)) if cast is int else cast(after))
                changes.append(Change(iteration=iteration, category=category, target=target, before=before,
                                      after=after, reason=why, addresses_cases=ids))
                continue
            # prompt-side fixes: route each subtype to its section
            by_section: dict[str, list[CaseResult]] = defaultdict(list)
            for f in fails:
                by_section[SUBTYPE_SECTION.get(f.checks.get("failure_subtype", "other"), "tone_style")].append(f)
            section, sfails = max(by_section.items(), key=lambda kv: len(kv[1]))
            if section in touched_sections:
                continue
            key = f"{section}:{category}:{iteration}"
            if key in self.tried:
                continue
            self.tried.add(key)
            subtypes = [f.checks.get("failure_subtype", "other") for f in sfails]
            before = new.prompt_sections.get(section, "")
            after, how = self._patch_section(new, section, category, subtypes, sfails)
            if after == before:
                continue
            new.prompt_sections[section] = after
            touched_sections.add(section)
            changes.append(Change(iteration=iteration, category=category, target=f"prompt.{section}", before=before,
                                  after=after, reason=f"{len(sfails)} {category} failure(s) ({', '.join(sorted(set(subtypes)))}); {how}",
                                  addresses_cases=[f.case_id for f in sfails]))
            if category == "hallucination" and new.model.temperature > 0:
                changes.append(Change(iteration=iteration, category=category, target="model.temperature",
                                      before=str(new.model.temperature), after="0.0",
                                      reason="remove sampling randomness to reduce unsupported claims",
                                      addresses_cases=[f.case_id for f in sfails]))
                new.model.temperature = 0.0
        if changes:
            new.version = defn.version + 1
            new.changelog = list(defn.changelog) + changes
        return new, changes
