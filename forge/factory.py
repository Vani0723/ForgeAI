"""The orchestrator: brief + documents -> requirements -> agent -> evals -> judge/critic/optimize -> report."""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from .config import Settings
from .critic import annotate
from .evalgen import EvalGenerator
from .generator import PROMPT_STYLES, build_definition, choose_retrieval, select_tools
from .guard import run_guard
from .index import HybridIndex
from .ingest import chunk_all, load_folder
from .intake import run_intake
from .judge import Judge, scorecard
from .llm import LLM, Budget, BudgetExceeded
from .optimizer import Optimizer
from .report import write_report, requirements_markdown
from .runtime import AgentRuntime, AgentUnavailable, require_answer, save_definition
from .schemas import AgentDefinition, CaseResult, EvalCase, EvalSet, Requirements


@dataclass
class FactoryConfig:
    brief: str
    docs_dir: Path
    out_dir: Path
    interactive: bool = False
    approve: bool = False                       # human checkpoint on the requirements (CLI)
    max_iters: int = 3
    budget_tokens: int = 600_000
    budget_minutes: float = 60
    tournament: bool = False
    min_cases: int = 20
    workers: int = 2
    seed: int = 7
    min_gain: int = 1                           # early stop when an iteration gains fewer dev passes than this
    answer_fn: Callable | None = None           # UI hook for clarifying questions
    approve_fn: Callable[[Requirements], Requirements] | None = None  # UI hook for the checkpoint
    requirements: Requirements | None = None    # pre-approved requirements (UI runs intake as a separate step)
    language: str = "auto"                      # reply language of the generated agent
    log: Callable[[str], None] = print
    settings: Settings = field(default_factory=Settings)


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(mode="json")
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _cli_checkpoint(req: Requirements, path: Path, log) -> Requirements:
    print("\n" + "=" * 70 + "\nHUMAN CHECKPOINT - review the requirements before the agent is generated\n" + "=" * 70)
    print(requirements_markdown(req))
    print(f"\nRequirements file: {path}")
    while True:
        choice = input("[a]pprove / [e]dit the JSON file then continue / [q]uit > ").strip().lower() or "a"
        if choice == "a":
            req.approval = "approved by requester (CLI checkpoint)"
            return req
        if choice == "e":
            input(f"Edit {path} in your editor, save it, then press Enter...")
            req = Requirements.model_validate_json(path.read_text(encoding="utf-8"))
            req.approval = "edited and approved by requester (CLI checkpoint)"
            return req
        if choice == "q":
            raise SystemExit("aborted at human checkpoint")


class Factory:
    def __init__(self, cfg: FactoryConfig):
        self.cfg = cfg
        self.out = cfg.out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = cfg.log
        self.budget = Budget(max_tokens=cfg.budget_tokens, max_seconds=cfg.budget_minutes * 60)
        self.llm = LLM(cfg.settings, self.budget, log_path=self.out / "trace" / "llm_calls.jsonl")

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, defn: AgentDefinition, cases: list[EvalCase], judge: Judge, stage: str) -> list[CaseResult]:
        runtime = AgentRuntime(defn, self.knowledge_dir, self.llm, docs=self.docs)

        def one(case: EvalCase) -> CaseResult:
            resp = require_answer(runtime.ask(case.question, stage=stage))
            return judge.judge_case(case, resp)

        with ThreadPoolExecutor(max_workers=max(1, self.cfg.workers)) as ex:
            results = list(ex.map(one, cases))
        return annotate(results)

    # ------------------------------------------------------------------ main
    def run(self) -> dict:
        cfg, log, out = self.cfg, self.log, self.out
        t0 = time.time()
        (out / "brief.txt").write_text(cfg.brief.strip() + "\n", encoding="utf-8")
        _dump(out / "trace" / "settings.json", {**cfg.settings.describe(), "max_iters": cfg.max_iters,
                                                "budget_tokens": cfg.budget_tokens, "budget_minutes": cfg.budget_minutes,
                                                "tournament": cfg.tournament, "seed": cfg.seed})

        # knowledge is copied into the run folder so every produced agent is self-contained
        self.knowledge_dir = out / "knowledge"
        if Path(cfg.docs_dir).resolve() != self.knowledge_dir.resolve():
            if self.knowledge_dir.exists():
                shutil.rmtree(self.knowledge_dir)
            shutil.copytree(cfg.docs_dir, self.knowledge_dir,
                            ignore=shutil.ignore_patterns("brief.txt", "brief.md", ".*"))
        log(f"[ingest] loading {cfg.docs_dir}")
        self.docs = load_folder(self.knowledge_dir, warn=log)
        for d in self.docs:
            log(f"  {d.name}: {d.kind}, {d.words:,} words" + (f", {len(d.table)} rows" if d.table is not None else ""))
        base = choose_retrieval(self.docs, cfg.language)
        chunks = chunk_all(self.docs, base)
        index = HybridIndex(chunks, base.embedder)
        log(f"  {len(chunks)} chunks indexed (embedder: {index.embedder.backend})")

        # 1-2. intake + groundability
        if cfg.requirements is not None:
            req = cfg.requirements
            log("[intake] using requirements approved in the UI checkpoint")
        else:
            req = run_intake(cfg.brief, self.docs, self.llm, cfg.interactive, cfg.answer_fn, log)
            req = run_guard(req, index, self.llm, log)
        req_path = out / "requirements.json"
        _dump(req_path, req)
        if cfg.approve_fn is not None:
            req = cfg.approve_fn(req)
        elif cfg.approve:
            req = _cli_checkpoint(req, req_path, log)
        _dump(req_path, req)
        (out / "requirements.md").write_text(requirements_markdown(req), encoding="utf-8")
        for f in req.groundability_flags:
            log(f"  FLAG {f}")

        # 3a. tools
        log("[generator] selecting tools")
        tool_decisions = select_tools(req, self.docs, self.llm, log)
        tools = [t.name for t in tool_decisions if t.attached]

        # 4. evals (generated BEFORE the prompt, so tests are not shaped around the agent)
        evalset = EvalGenerator(req, self.docs, chunks, index, self.llm, tools, seed=cfg.seed, log=log).run(min_total=cfg.min_cases)
        _dump(out / "evals.json", evalset)
        cases = evalset.cases

        # 5. judge calibration
        judge = Judge(self.llm, use_llm=True, log=log)
        log("[judge] calibrating the LLM judge on known-good / known-wrong / verbose-wrong answers")
        cal = judge.calibrate(cases)
        _dump(out / "judge_calibration.json", cal)
        log(f"  calibration: {cal.get('status')} accuracy={cal.get('accuracy')} "
            f"verbosity-trap={cal.get('verbosity_trap_caught')} order-consistency={cal.get('order_consistency')}")
        if judge.same_family_warning:
            log(f"  WARNING {judge.same_family_warning}")

        # 3b. agent definition (+ optional prompt tournament)
        tournament = None
        if cfg.tournament:
            defn, tournament = self._tournament(req, tool_decisions, cases, judge)
        else:
            log("[generator] writing agent definition")
            defn = build_definition(req, self.docs, "knowledge", self.llm, cfg.settings, tool_decisions,
                                    language=cfg.language)
        save_definition(defn, out / "agent_v1.yaml")

        # 6. critic-optimizer loop
        iterations, stop_reason = self._loop(defn, cases, judge)
        best = iterations["best_defn"]
        save_definition(best, out / "agent.yaml")
        _dump(out / "results_final.json", [r.model_dump(mode="json") for r in iterations["best_results"]])
        _dump(out / "scorecard.json", {"iterations": [it["scorecard"] for it in iterations["records"]],
                                       "best_iteration": iterations["best_iter"], "stop_reason": stop_reason,
                                       "budget": self.budget.summary()})
        # 7. report
        write_report(out, req, best, evalset, cal, iterations["records"], iterations["best_results"],
                     stop_reason, self.budget.summary(), cfg.settings.describe(), tournament)
        log(f"[done] {out / 'report.md'}  ({(time.time() - t0) / 60:.1f} min, {self.budget.tokens:,} tokens)")
        return {"out_dir": str(out), "best_iteration": iterations["best_iter"],
                "final": iterations["records"][iterations["best_iter"]]["scorecard"], "stop_reason": stop_reason}

    # ------------------------------------------------------------------ tournament
    def _tournament(self, req, tool_decisions, cases, judge):
        log = self.log
        log("[tournament] generating candidate system prompts")
        dev = [c for c in cases if c.split == "dev"]
        by_cat: dict[str, list] = {}
        for c in dev:
            by_cat.setdefault(c.category, []).append(c)
        subset = []
        while len(subset) < min(12, len(dev)):  # round-robin across categories
            for lst in by_cat.values():
                if lst and len(subset) < 12:
                    subset.append(lst.pop(0))
        rows, cands = [], {}
        for style in PROMPT_STYLES:
            d = build_definition(req, self.docs, "knowledge", self.llm, self.cfg.settings, tool_decisions, style=style,
                                 language=self.cfg.language)
            res = self.evaluate(d, subset, judge, stage=f"agent.tournament.{style}")
            sc = scorecard(res, 0, 1)
            cands[style] = (d, res)
            rows.append({"style": style, "passed": sc.passed, "n": sc.n, "rate": sc.overall,
                         "fact_recall": sc.metrics["fact_recall"], "refusal_accuracy": sc.metrics["refusal_accuracy"]})
            log(f"  {style:<11} {sc.passed}/{sc.n}")
        rows.sort(key=lambda r: (-r["passed"], -r["fact_recall"]))
        winner = rows[0]["style"]
        tie_break = None
        if len(rows) > 1 and rows[0]["passed"] == rows[1]["passed"]:
            # position-debiased pairwise judging on the cases where the two disagree
            a_style, b_style = rows[0]["style"], rows[1]["style"]
            ra = {r.case_id: r for r in cands[a_style][1]}
            rb = {r.case_id: r for r in cands[b_style][1]}
            votes = {a_style: 0, b_style: 0, "tie": 0}
            for c in subset:
                if c.expected_behavior == "refuse" or ra[c.id].answer == rb[c.id].answer:
                    continue
                w = judge.pairwise(c.question, c.key_facts, ra[c.id].answer, rb[c.id].answer)
                votes[{"a": a_style, "b": b_style}.get(w, "tie")] += 1
            if votes[b_style] > votes[a_style]:
                winner = b_style
            tie_break = votes
        log(f"  winner: {winner}")
        return cands[winner][0], {"subset": [c.id for c in subset], "rows": rows, "winner": winner,
                                  "tie_break_pairwise": tie_break,
                                  "prompts": {s: cands[s][0].prompt_sections for s in cands}}

    # ------------------------------------------------------------------ loop
    def _loop(self, defn: AgentDefinition, cases: list[EvalCase], judge: Judge):
        cfg, log, out = self.cfg, self.log, self.out
        optimizer = Optimizer(self.llm, cases, log)
        records = []
        log("[eval] iteration 0 (baseline)")
        results = self.evaluate(defn, cases, judge, stage="agent.iter0")
        sc = scorecard(results, 0, defn.version)
        cur_defn, cur_results, cur_sc = defn, results, sc
        best = {"defn": defn, "results": results, "sc": sc, "iter": 0}
        records.append(self._record(0, defn, sc, results, [], "baseline", None))
        log(f"  {self._fmt(sc)}")
        stop_reason = f"reached the maximum of {cfg.max_iters} improvement iterations"
        stale = 0
        for it in range(1, cfg.max_iters + 1):
            dev_fail = [r for r in cur_results if not r.passed and r.split == "dev"]
            if not dev_fail:
                stop_reason = "all dev cases pass; nothing left for the optimizer to fix (holdout reported separately)"
                break
            exhausted = self.budget.soft_exhausted()
            if exhausted:
                stop_reason = f"budget: {exhausted}"
                break
            log(f"[optimize] iteration {it}: {len(dev_fail)} dev failure(s) "
                f"{ {k: v for k, v in cur_sc.failures_by_type.items()} }")
            runtime = AgentRuntime(cur_defn, self.knowledge_dir, self.llm, docs=self.docs)
            new_defn, changes = optimizer.propose(cur_defn, cur_results, cases, runtime.index, it)
            if not changes:
                stop_reason = "optimizer found no untried targeted fix for the remaining failures"
                break
            for ch in changes:
                log(f"  change {ch.target}: {ch.before[:40]!r} -> {ch.after[:60]!r}  ({ch.reason[:80]})")
            tokens_before = self.budget.tokens
            try:
                new_results = self.evaluate(new_defn, cases, judge, stage=f"agent.iter{it}")
            except BudgetExceeded as e:
                stop_reason = f"budget: {e}"
                break
            except AgentUnavailable as e:
                # the baseline was measured on real answers; keep the best version so far, untested change discarded
                log(f"  stopped: {e}")
                stop_reason = f"stopped early, the AI model became unavailable (iteration {it} not scored): {e}"
                break
            new_sc = scorecard(new_results, it, new_defn.version)
            dev_gain = sum(r.passed for r in new_results if r.split == "dev") - sum(r.passed for r in cur_results if r.split == "dev")
            fixed = [r.case_id for r in new_results if r.passed and not next(x for x in cur_results if x.case_id == r.case_id).passed]
            broke = [r.case_id for r in new_results if not r.passed and next(x for x in cur_results if x.case_id == r.case_id).passed]
            if dev_gain >= 0:
                decision = "kept"
                for ch in changes:
                    ch.status = "kept"
                new_defn.changelog[-len(changes):] = changes
                cur_defn, cur_results, cur_sc = new_defn, new_results, new_sc
                save_definition(new_defn, out / f"agent_v{new_defn.version}.yaml")
            else:
                decision = "reverted"
                for ch in changes:
                    ch.status = "reverted"
                optimizer.record_revert(changes, broke)
            records.append(self._record(it, new_defn, new_sc, new_results, changes, decision,
                                        {"dev_gain": dev_gain, "fixed": fixed, "broke": broke,
                                         "tokens_spent": self.budget.tokens - tokens_before},
                                        events=[e for e in optimizer.events if e["iteration"] == it]))
            log(f"  {self._fmt(new_sc)}  -> {decision} (dev gain {dev_gain:+d}; fixed {fixed}; broke {broke})")
            if decision == "kept" and (new_sc.dev, new_sc.overall) >= (best["sc"].dev, best["sc"].overall):
                best = {"defn": new_defn, "results": new_results, "sc": new_sc, "iter": it}
            stale = stale + 1 if dev_gain < cfg.min_gain else 0
            if stale >= 2:
                stop_reason = (f"early stop: the last {stale} iterations gained < {cfg.min_gain} dev case(s), so "
                               "further iterations are not paying for their token cost")
                break
        return {"records": records, "best_defn": best["defn"], "best_results": best["results"],
                "best_iter": best["iter"]}, stop_reason

    @staticmethod
    def _fmt(sc) -> str:
        return (f"pass {sc.passed}/{sc.n} ({sc.overall:.0%}, 95% CI {sc.ci95[0]:.0%}-{sc.ci95[1]:.0%}) "
                f"dev {sc.dev:.0%} holdout {sc.holdout:.0%}")

    def _record(self, it, defn, sc, results, changes, decision, delta, events=None) -> dict:
        rec = {
            "iteration": it, "agent_version": defn.version, "decision": decision,
            "scorecard": sc.model_dump(mode="json"),
            "changes": [c.model_dump(mode="json") for c in changes],
            "delta": delta,
            "optimizer_events": events or [],
            "failures": [{"case_id": r.case_id, "split": r.split, "category": r.failure_category,
                          "subtype": r.checks.get("failure_subtype"), "diagnosis": r.diagnosis}
                         for r in results if not r.passed],
            "tokens_used_total": self.budget.tokens,
        }
        _dump(self.out / "iterations" / f"iter_{it}.json", {**rec, "results": [r.model_dump(mode="json") for r in results]})
        return rec


def run_factory(cfg: FactoryConfig) -> dict:
    return Factory(cfg).run()


def load_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    out = {"dir": run_dir}
    for name in ("requirements", "evals", "scorecard", "judge_calibration"):
        p = run_dir / f"{name}.json"
        if p.exists():
            out[name] = json.loads(p.read_text(encoding="utf-8"))
    if (run_dir / "agent.yaml").exists():
        out["agent"] = yaml.safe_load((run_dir / "agent.yaml").read_text(encoding="utf-8"))
    return out
