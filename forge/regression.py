"""Regression mode: documents changed -> rebuild the agent -> re-run the OLD eval set -> report what broke.

It separates "the agent broke" from "the document changed", because a fact that disappeared from
the new documents should now make the agent refuse, not answer.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

from .config import Settings
from .critic import annotate
from .generator import build_definition, select_tools
from .ingest import load_folder
from .judge import Judge, scorecard
from .llm import LLM, Budget
from .runtime import AgentRuntime, require_answer, save_definition
from .schemas import CaseResult, EvalSet, Requirements
from .textmatch import fact_supported


def run_regression(old_run: Path, new_docs: Path, out_dir: Path, settings: Settings | None = None, log=print) -> dict:
    settings = settings or Settings()
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = LLM(settings, Budget(), log_path=out_dir / "trace" / "llm_calls.jsonl")
    req = Requirements.model_validate_json((old_run / "requirements.json").read_text(encoding="utf-8"))
    evals = EvalSet.model_validate_json((old_run / "evals.json").read_text(encoding="utf-8"))
    old_results = {r["case_id"]: r for r in json.loads((old_run / "results_final.json").read_text(encoding="utf-8"))}

    kdir = out_dir / "knowledge"
    if kdir.exists():
        shutil.rmtree(kdir)
    shutil.copytree(new_docs, kdir)
    docs = load_folder(kdir, warn=log)
    old_agent = yaml.safe_load((old_run / "agent.yaml").read_text(encoding="utf-8"))
    old_files = {f["name"]: f["sha256"] for f in old_agent["knowledge"]["files"]}
    new_files = {d.name: d.sha256 for d in docs}
    doc_diff = {
        "added": sorted(set(new_files) - set(old_files)),
        "removed": sorted(set(old_files) - set(new_files)),
        "changed": sorted(n for n in set(new_files) & set(old_files) if new_files[n] != old_files[n]),
    }
    log(f"[regress] document diff: {doc_diff}")

    log("[regress] regenerating agent definition from the approved requirements + new documents")
    decisions = select_tools(req, docs, llm, log)
    defn = build_definition(req, docs, "knowledge", llm, settings, decisions)
    save_definition(defn, out_dir / "agent.yaml")

    judge = Judge(llm, log=log)
    runtime = AgentRuntime(defn, kdir, llm, docs=docs)
    results: list[CaseResult] = []
    for c in evals.cases:
        results.append(judge.judge_case(c, require_answer(runtime.ask(c.question, stage="regress"))))
    annotate(results)
    sc = scorecard(results, 0, defn.version)

    corpus = {d.name: d.text for d in docs}
    rows = []
    for r in results:
        old = old_results.get(r.case_id, {})
        case = next(c for c in evals.cases if c.id == r.case_id)
        # are the expected facts still present in the (new) expected source documents?
        still_there = None
        if case.key_facts and case.expected_sources:
            src = " ".join(corpus.get(s, "") for s in case.expected_sources)
            still_there = all(fact_supported(f, src, 0.6) for f in case.key_facts) if src else False
        status = ("still passing" if r.passed and old.get("passed") else
                  "newly passing" if r.passed else
                  "BROKEN (agent regression)" if old.get("passed") and still_there is not False else
                  "BROKEN (document changed: expected facts no longer in sources)" if old.get("passed") else
                  "still failing")
        rows.append({"case_id": r.case_id, "question": r.question, "old_passed": old.get("passed"),
                     "new_passed": r.passed, "facts_still_in_docs": still_there, "status": status,
                     "diagnosis": r.diagnosis})
    broken = [x for x in rows if x["status"].startswith("BROKEN")]
    md = ["# Regression report", "", f"Old run: `{old_run}`. New documents: `{new_docs}`.", "",
          f"Document diff: added {doc_diff['added'] or '-'}, removed {doc_diff['removed'] or '-'}, changed {doc_diff['changed'] or '-'}.", "",
          f"Old eval set re-run: **{sc.passed}/{sc.n} pass** ({sc.overall:.0%}). **{len(broken)} case(s) broke.**", "",
          "| Case | Old | New | Facts still in docs | Status |", "|---|---|---|---|---|"]
    for x in rows:
        md.append(f"| {x['case_id']} | {'pass' if x['old_passed'] else 'fail'} | {'pass' if x['new_passed'] else 'fail'} | "
                  f"{x['facts_still_in_docs']} | {x['status']} |")
    md += ["", "Cases marked *document changed* are EXPECTED failures. The old test's answer no longer exists in the "
           "documents, so the eval set itself needs regenerating for those topics."]
    (out_dir / "regression_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "regression.json").write_text(json.dumps({"doc_diff": doc_diff, "scorecard": sc.model_dump(mode="json"),
                                                         "cases": rows}, indent=2), encoding="utf-8")
    log(f"[regress] {sc.passed}/{sc.n} pass; {len(broken)} broken -> {out_dir / 'regression_report.md'}")
    return {"passed": sc.passed, "n": sc.n, "broken": len(broken)}
