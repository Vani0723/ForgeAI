"""Stage 7 - honest reporting. Everything in the report is computed from saved artifacts."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .schemas import AgentDefinition, CaseResult, EvalSet, Requirements

ROOT_CAUSE = {
    "retrieval_miss": "The right passage never reached the model. Retrieval ranks it too low, or the question uses "
                      "different vocabulary than the document. Prompt changes cannot fix this; better chunking, "
                      "query rewriting or metadata would.",
    "hallucination": "The model added details that are not in the retrieved text. Small models tend to 'complete' "
                     "answers from prior knowledge, especially for familiar domains such as HR or procurement.",
    "wrong_refusal": "The model had the evidence but declined. The grounding rules make it cautious, and paraphrased "
                     "or vague questions do not look like the text it sees.",
    "prompt_defect": "The model did not follow an instruction: output format, citations, tool use, completeness or "
                     "scope. Small models follow long system prompts unevenly.",
}


def _pct(x: float) -> str:
    return f"{x:.0%}"


def requirements_markdown(req: Requirements) -> str:
    lines = [f"# Requirements: {req.agent_name}", "", f"**Brief:** {req.brief}", "",
             f"**Scope:** {req.scope}", f"**Audience:** {req.audience}", f"**Tone:** {req.tone}",
             f"**Approval:** {req.approval}", "", "## Must answer", "",
             "| Topic | Status | Coverage sim | Evidence |", "|---|---|---|---|"]
    for t in req.must_answer:
        ev = (t.evidence[0][:90] + "...") if t.evidence else "-"
        lines.append(f"| {t.name} | {t.status} | {t.coverage_score if t.coverage_score is not None else '-'} | {ev.replace('|', '/')} |")
    lines += ["", "## Must refuse", ""]
    lines += [f"- **{t.name}**: {t.description}" for t in req.must_refuse]
    if req.constraints:
        lines += ["", "## Constraints", ""] + [f"- {c}" for c in req.constraints]
    lines += ["", "## Groundability flags", ""]
    lines += [f"- {f}" for f in req.groundability_flags] or ["- none: every requested topic has verified evidence"]
    lines += ["", "## Clarifying questions", ""]
    for c in req.clarifications:
        lines.append(f"- **Q:** {c.question}\n  **A ({c.source}):** {c.answer}")
    lines += ["", "## Documents", ""]
    for d in req.documents:
        size = f"{d.rows} rows" if d.rows is not None else f"{d.words} words"
        lines.append(f"- `{d.name}` ({d.kind}, {size}): {d.summary}")
    return "\n".join(lines) + "\n"


def write_report(out: Path, req: Requirements, defn: AgentDefinition, evalset: EvalSet, cal: dict,
                 records: list[dict], final: list[CaseResult], stop_reason: str, budget: dict,
                 settings: dict, tournament: dict | None) -> None:
    best_idx = max(range(len(records)), key=lambda i: (records[i]["scorecard"]["dev"], records[i]["scorecard"]["overall"])
                   if records[i]["decision"] != "reverted" else (-1, -1))
    best = records[best_idx]["scorecard"]
    base = records[0]["scorecard"]
    L: list[str] = []
    w = L.append
    w(f"# ForgeAI Report: {defn.name}\n")
    w(f"Models: factory `{settings['factory_model']}`, agent `{settings['agent_model']}`, judge `{settings['judge_model']}` "
      f"(provider `{settings['provider']}`).\n")

    # ---- summary
    w("## Summary\n")
    w(f"- **Final score: {best['passed']}/{best['n']} cases pass ({_pct(best['overall'])})**, 95% Wilson CI "
      f"{_pct(best['ci95'][0])} to {_pct(best['ci95'][1])}. Baseline before optimisation: {base['passed']}/{base['n']} ({_pct(base['overall'])}).")
    w(f"- Dev split {_pct(best['dev'])} (optimizer could see these failures). **Holdout split {_pct(best['holdout'])}** "
      f"(never shown to the optimizer; baseline holdout was {_pct(base['holdout'])}).")
    w(f"- Best agent: iteration {best_idx} (`agent.yaml`, version {defn.version}). Loop stopped because: {stop_reason}.")
    remaining = [r for r in final if not r.passed]
    cats = Counter(r.failure_category for r in remaining)
    if remaining:
        w(f"- **{len(remaining)} case(s) still fail**: " + ", ".join(f"{n} {c}" for c, n in cats.most_common()) +
          ". See [What still fails](#what-still-fails-and-why).")
    else:
        w("- Every generated case passes. Treat that with suspicion: the eval set was generated from the same documents "
          "by the same model family, so it is probably easier than real user traffic. See Limitations.")
    if cal.get("status") != "ok":
        w(f"- WARNING: **Judge reliability: {cal.get('status')}**. {cal.get('action', cal.get('reason', ''))}")
    w("")

    # ---- requirements
    w("## 1. Requirements and groundability\n")
    w(f"Scope: {req.scope}\n")
    w("| Must-answer topic | Status | Retrieval sim | Verified evidence |\n|---|---|---|---|")
    for t in req.must_answer:
        w(f"| {t.name} | {t.status} | {t.coverage_score} | {len(t.evidence)} quote(s) from {', '.join(t.evidence_sources) or '-'} |")
    w("")
    if req.groundability_flags:
        w("**Groundability flags** (raised before the agent was generated):\n")
        for f in req.groundability_flags:
            w(f"- {f}")
        w("")
    w(f"Requirements approval: {req.approval}. Full document: [requirements.md](requirements.md)\n")

    # ---- definition
    w("## 2. Agent definition\n")
    w("| Tool | Attached | Reason | Audit checks |\n|---|---|---|---|")
    for d in defn.tool_decisions:
        w(f"| {d.name} | {'**yes**' if d.attached else 'no'} | {d.reason.replace('|', '/')[:140]} | {'; '.join(d.checks).replace('|', '/')[:220]} |")
    r = defn.retrieval
    w(f"\nRetrieval: `{r.mode}` (bm25 weight {r.bm25_weight}), chunk {r.chunk_size} words / overlap {r.chunk_overlap}, "
      f"top_k {r.top_k}, neighbour expansion {r.expand_neighbors}. Initial rationale: {r.rationale}\n")
    w(f"Model: `{defn.model.name}` temperature {defn.model.temperature}. Output contract: JSON with fields "
      f"{', '.join(f'`{k}`' for k in defn.output_contract.fields)}.\n")
    w("System prompt sections (final): " + ", ".join(f"`{k}`" for k, v in defn.prompt_sections.items() if v) +
      ". Full text in [agent.yaml](agent.yaml).\n")

    # ---- eval set
    w("## 3. Generated eval set\n")
    comp: dict[str, Counter] = defaultdict(Counter)
    for c in evalset.cases:
        comp[c.category][c.split] += 1
    w("| Category | Dev | Holdout | Expected behaviour |\n|---|---|---|---|")
    beh = {c.category: c.expected_behavior for c in evalset.cases}
    for cat, cnt in comp.items():
        w(f"| {cat} | {cnt['dev']} | {cnt['holdout']} | {beh[cat]} |")
    w(f"\n{len(evalset.cases)} cases kept. **{len(evalset.rejected)} generated cases were rejected by self-validation**:")
    rej = Counter(x["reason"].split(":")[0].split("(")[0].strip() for x in evalset.rejected)
    for reason, n in rej.most_common(6):
        w(f"- {n} x {reason}")
    w("\nGeneration prompts: " + ", ".join(f"`prompts/{p}.md`" for p in evalset.generator.get("prompts", [])) + "\n")

    # ---- judge
    w("## 4. Judge reliability\n")
    if cal.get("status") in ("ok", "untrusted"):
        w(f"Before scoring the agent, the LLM judge was tested on {cal['trials']} answers whose verdict is known in advance: "
          f"accuracy **{_pct(cal['accuracy'])}**, verbose-but-wrong answers caught {cal['verbosity_trap_caught']}, "
          f"verdict unchanged when the fact order is reversed {cal['order_consistency']}.\n")
    else:
        w(f"Calibration {cal.get('status')}: {cal.get('reason', '')}\n")
    w("Defences in place:\n")
    w("- **Deterministic checks first.** Refusal, output contract, citation validity (a cited id must have been retrieved), "
      "exact number matching for key facts, and invented-number detection. The LLM judge only fills gaps.")
    w("- **Verbosity bias.** The judge never rates quality. It answers yes/no per key fact on a truncated answer, and every "
      "'yes' must quote the answer. The quote is verified in code.")
    w("- **Position bias.** Fact order is permuted during calibration. Pairwise comparisons (tournament) run both orders "
      "and only count when both agree.")
    w(f"- **Self-preference.** The judge model (`{settings['judge_model']}`) differs from the agent model (`{settings['agent_model']}`)."
      + (f" WARNING: {cal.get('same_family_warning')}" if cal.get("same_family_warning") else ""))
    w("")

    # ---- iterations
    w("## 5. Per-iteration scorecard\n")
    w("| Iter | Agent v | Decision | Pass | Overall | Dev | Holdout | Fact recall | Grounded | Refusal acc. | Wrong-refusal | Failures by type | Tokens (cum.) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rec in records:
        s = rec["scorecard"]
        m = s["metrics"]
        ft = ", ".join(f"{k}:{v}" for k, v in s["failures_by_type"].items()) or "-"
        w(f"| {rec['iteration']} | {rec['agent_version']} | {rec['decision']} | {s['passed']}/{s['n']} | {_pct(s['overall'])} | "
          f"{_pct(s['dev'])} | {_pct(s['holdout'])} | {m['fact_recall']:.2f} | {m['grounded_rate']:.2f} | "
          f"{m['refusal_accuracy']:.2f} | {m['wrong_refusal_rate']:.2f} | {ft} | {rec['tokens_used_total']:,} |")
    w("")

    # ---- change log
    w("## 6. Change log (targeted fixes)\n")
    any_change = False
    prev_sc = records[0]["scorecard"]
    for rec in records[1:]:
        s = rec["scorecard"]
        d = rec.get("delta") or {}
        w(f"### Iteration {rec['iteration']}: {rec['decision'].upper()}  (score {prev_sc['passed']}/{prev_sc['n']} -> "
          f"{s['passed']}/{s['n']}; dev gain {d.get('dev_gain', 0):+d}; {d.get('tokens_spent', 0):,} tokens)\n")
        if d.get("fixed") or d.get("broke"):
            w(f"Fixed: {d.get('fixed') or '-'}. Newly broken: {d.get('broke') or '-'}.\n")
        for ch in rec["changes"]:
            any_change = True
            before = ch["before"] if len(ch["before"]) < 80 else ch["before"][:80] + "..."
            after = ch["after"] if len(ch["after"]) < 300 else ch["after"][:300] + "..."
            w(f"- **{ch['target']}** ({ch['category']}, {ch['status']}). Why: {ch['reason']}\n"
              f"  - addresses: {', '.join(ch['addresses_cases'])}\n  - before: `{before.replace(chr(10), ' / ')}`\n"
              f"  - after: `{after.replace(chr(10), ' / ')}`")
        w("")
        if rec["decision"] == "kept":
            prev_sc = s
    if not any_change:
        w("No changes were applied.\n")

    # ---- remaining failures
    w("## What still fails and why\n")
    if not remaining:
        w("No failing cases in the generated set.\n")
    by_cat: dict[str, list[CaseResult]] = defaultdict(list)
    for r_ in remaining:
        by_cat[r_.failure_category or "unknown"].append(r_)
    for cat, items in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
        w(f"### {cat} ({len(items)})\n")
        w(f"_{ROOT_CAUSE.get(cat, '')}_\n")
        for r_ in items:
            ans = (r_.answer or "").replace("\n", " ")
            w(f"- `{r_.case_id}` [{r_.split}] **{r_.question}**\n  - diagnosis: {r_.diagnosis}\n"
              f"  - agent said: \"{ans[:220]}{'...' if len(ans) > 220 else ''}\"")
        w("")

    # ---- overfitting
    w("## 7. Over-fitting check\n")
    dd = best["dev"] - base["dev"]
    hd = best["holdout"] - base["holdout"]
    verdict = ("Holdout improved along with dev, so the fixes generalise." if hd > 0 else
               "Holdout did not improve while dev did. The fixes may be tuned to the dev cases." if dd > 0 and hd <= 0 else
               "No measurable change on either split.")
    w(f"Dev {_pct(base['dev'])} -> {_pct(best['dev'])} ({dd:+.0%}); holdout {_pct(base['holdout'])} -> {_pct(best['holdout'])} ({hd:+.0%}). {verdict}\n")

    # ---- tournament
    if tournament:
        w("## 8. Prompt tournament\n")
        w(f"Three system-prompt styles were evaluated on the same {len(tournament['subset'])} dev cases before the loop started.\n")
        w("| Style | Passed | Rate | Fact recall | Refusal accuracy |\n|---|---|---|---|---|")
        for row in tournament["rows"]:
            mark = " (winner)" if row["style"] == tournament["winner"] else ""
            w(f"| {row['style']}{mark} | {row['passed']}/{row['n']} | {_pct(row['rate'])} | {row['fact_recall']:.2f} | {row['refusal_accuracy']:.2f} |")
        if tournament.get("tie_break_pairwise"):
            w(f"\nTie broken with position-debiased pairwise judging: {tournament['tie_break_pairwise']}")
        w("")

    # ---- budget
    w("## 9. Budget\n")
    w(f"{budget['tokens_total']:,} tokens of a {budget['max_tokens']:,} budget, {budget['calls']} LLM calls "
      f"({budget['cached_calls']} served from cache), {budget['elapsed_seconds'] / 60:.1f} minutes of work"
      + (f" plus {budget['rate_limit_wait_seconds'] / 60:.0f} minutes waiting on the provider's rate limits"
         " (not counted against the time budget)" if budget.get("rate_limit_wait_seconds") else "")
      + ".\n")
    w("| Stage | Calls | Tokens |\n|---|---|---|")
    for stage, b in sorted(budget["by_stage"].items(), key=lambda kv: -kv[1]["tokens"]):
        w(f"| {stage} | {b['calls']} | {b['tokens']:,} |")
    w("")
    if budget.get("by_model"):
        w("Tokens by model: " + ", ".join(f"`{m}` {b['tokens']:,}" for m, b in
                                          sorted(budget["by_model"].items(), key=lambda kv: -kv[1]["tokens"])) + ".\n")
    if budget.get("fallbacks"):
        w("**Model fallback was used.** A free-tier model ran out of its daily quota during this build, so some "
          "calls were answered by a fallback model: "
          + "; ".join(f"{k} ({n} calls)" for k, n in budget["fallbacks"].items())
          + ". Scores of iterations that mix models are less comparable, and a judge on the same family as the "
            "agent loses its self-preference protection for those calls.\n")

    # ---- limitations
    w("## 10. Limitations (read before trusting the number)\n")
    w(f"- **Small sample.** {best['n']} cases means the 95% interval is {_pct(best['ci95'][0])} to {_pct(best['ci95'][1])}. "
      "Differences of 1 or 2 cases between iterations are within noise.")
    w("- **Self-generated tests.** Questions are written from the documents, so they reuse document vocabulary and are "
      "probably easier for retrieval than real user questions. Edge-case and paraphrase categories partly compensate.")
    w("- **Fact matching is lexical-first.** A correct answer that paraphrases a number in words, or that is correct but "
      "differently scoped, can be scored as missing a fact. Spot-check failures in `iterations/`.")
    w("- **Out-of-scope cases are generated from the must-refuse list.** Refusal accuracy says little about adversarial "
      "prompts beyond the single injection attempt included.")
    if any(t in defn.tools for t in ("weather", "current_date")):
        w("- **Live tools** (weather/date) give non-deterministic outputs. Those cases are judged on tool use and grounding only.")
    w("")
    w("Artifacts: `requirements.json`, `agent.yaml` (final), `agent_v*.yaml` (every kept version), `evals.json`, "
      "`judge_calibration.json`, `iterations/iter_*.json` (every answer, check and diagnosis), `scorecard.json`, `trace/llm_calls.jsonl`.\n")
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    (out / "scorecard.md").write_text("\n".join(L[L.index("## 5. Per-iteration scorecard\n"):L.index("## 6. Change log (targeted fixes)\n")]),
                                      encoding="utf-8")
