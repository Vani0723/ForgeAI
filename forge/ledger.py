"""Trust Ledger: every moment the factory refused to trust one of its own components.

Built purely from a run's saved artifacts, so it is reproducible and auditable. Each entry says which
stage was checked, what the small model claimed or produced, and which check caught it.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

STAGES = ["Groundability guard", "Tool selection", "Eval generation", "Judge", "Agent answers", "Optimizer"]


def _load(path: Path, default=None):
    if not path.exists():
        return default
    if path.suffix == ".yaml":
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    return json.loads(path.read_text(encoding="utf-8"))


def build_ledger(run: Path) -> dict:
    run = Path(run)
    req = _load(run / "requirements.json", {}) or {}
    agent = _load(run / "agent.yaml", {}) or {}
    evals = _load(run / "evals.json", {}) or {}
    cal = _load(run / "judge_calibration.json", {}) or {}
    iters = sorted((run / "iterations").glob("iter_*.json"), key=lambda p: int(p.stem.split("_")[1])) \
        if (run / "iterations").exists() else []
    iter_data = [_load(p) for p in iters]
    entries: list[dict] = []

    def add(stage: str, title: str, detail: str, check: str) -> None:
        entries.append({"stage": stage, "title": title, "detail": detail, "check": check})

    # ---- groundability guard
    for t in req.get("must_refuse", []):
        if t.get("status") == "unsupported":
            add("Groundability guard", f"Would not promise “{t['name']}”",
                f"The brief asked for it, but the documents do not cover it (best retrieval similarity "
                f"{t.get('coverage_score')}). It was moved to must-refuse, so the agent declines instead of inventing.",
                "retrieval similarity + verbatim evidence quotes")
    for t in req.get("must_answer", []):
        if "none of its evidence quotes" in (t.get("note") or ""):
            add("Groundability guard", f"Did not believe the LLM about “{t['name']}”",
                "The model claimed the topic was supported, but its evidence quotes were not in the documents.",
                "verbatim quote verification")

    # ---- tools
    for d in agent.get("tool_decisions", []):
        checks = " ".join(d.get("checks", []))
        if d.get("reason", "").startswith("Selector wanted"):
            add("Tool selection", f"Vetoed tool `{d['name']}`", d["reason"], "precondition / traceable justification")
        elif "disagreement re-check" in checks:
            add("Tool selection", f"Second opinion on `{d['name']}` → {'attached' if d['attached'] else 'declined'}",
                next(c for c in d["checks"] if "disagreement" in c), "keyword audit vs selector, focused re-check")
        elif not d.get("attached"):
            add("Tool selection", f"Declined `{d['name']}`", d.get("reason", ""),
                "only tools the brief needs (an unneeded tool is a factory defect)")

    # ---- eval generation
    for r in evals.get("rejected", []):
        add("Eval generation", f"Rejected a generated {r.get('category', '')} test",
            f"“{r.get('question', '')[:140]}”: {r.get('reason', '')}", "facts must trace back to the source text")

    # ---- judge
    if cal.get("status") in ("ok", "untrusted"):
        add("Judge", f"Tested the judge before trusting it: {cal['accuracy']:.0%} accurate",
            f"{cal['trials']} answers with known verdicts. Verbose-but-wrong answers caught "
            f"{cal['verbosity_trap_caught']}; same verdict with fact order reversed {cal['order_consistency']}."
            + (f" Judge was DISABLED: {cal.get('action')}" if cal.get("status") == "untrusted" else ""),
            "calibration canaries (verbosity + position bias)")
    discarded = 0
    for it in iter_data:
        for r in it.get("results", []):
            discarded += int(r.get("checks", {}).get("judge_votes_discarded") or 0)
    if discarded:
        add("Judge", f"Discarded {discarded} judge vote(s) it could not back up",
            "The LLM judge said a fact was present, or that a claim was invented, but could not quote the answer to prove it.",
            "every judge vote must quote the answer")

    # ---- agent answers (from the baseline evaluation, before any fixes)
    for it in iter_data[:1]:
        for r in it.get("results", []):
            c = r.get("checks", {})
            claims = list(dict.fromkeys(c.get("unsupported_claims") or []))
            if claims:
                add("Agent answers", f"Caught a hallucination in {r['case_id']}",
                    f"Q: “{r['question'][:120]}” → invented: " + " / ".join(f"“{x[:140]}”" for x in claims[:3]),
                    "claim checked against retrieved context")
            if c.get("invalid_citations"):
                add("Agent answers", f"Caught fabricated citation(s) in {r['case_id']}",
                    f"Cited {c['invalid_citations']} but never retrieved them.", "citations must exist in retrieved context")

    # ---- optimizer
    for it in iter_data[1:]:
        for ev in it.get("optimizer_events", []):
            add("Optimizer", f"Rejected an LLM-written prompt patch (iteration {it['iteration']})",
                f"Section `{ev['section']}`: {'; '.join(ev.get('problems', []))}",
                "patches must keep guardrails and must not leak test answers")
        if it.get("decision") == "reverted":
            d = it.get("delta") or {}
            add("Optimizer", f"Reverted iteration {it['iteration']}",
                f"The fix repaired {d.get('fixed') or 'nothing'} but broke {d.get('broke') or 'nothing'} "
                f"(dev change {d.get('dev_gain', 0):+d}). The previous agent was kept.", "keep only fixes that do not regress")
    if iter_data:
        base, best_sc = iter_data[0]["scorecard"], None
        sc = _load(run / "scorecard.json", {}) or {}
        if sc:
            best_sc = sc["iterations"][sc.get("best_iteration", 0)]
            add("Optimizer", "Kept 30% of tests hidden from the optimizer",
                f"Holdout {base['holdout']:.0%} → {best_sc['holdout']:.0%} while dev {base['dev']:.0%} → {best_sc['dev']:.0%}. "
                "If dev rises and holdout does not, the report flags over-fitting.", "dev/holdout split")

    counts = {s: sum(1 for e in entries if e["stage"] == s) for s in STAGES}
    return {"entries": entries, "counts": counts, "total": len(entries)}
