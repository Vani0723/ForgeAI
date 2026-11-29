"""Command line interface.

  python -m forge build   --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs --out runs/hr_policy --auto
  python -m forge chat    runs/hr_policy
  python -m forge evaluate --agent baselines/hr_policy_human.yaml --run runs/hr_policy
  python -m forge regress --run runs/hr_policy --docs demos/hr_policy/docs_v2 --out runs/hr_policy_regression
  python -m forge ping
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings


def _brief_text(arg: str) -> str:
    p = Path(arg)
    return p.read_text(encoding="utf-8") if p.exists() else arg


def cmd_build(a) -> None:
    from .factory import FactoryConfig, run_factory

    settings = Settings()
    cfg = FactoryConfig(brief=_brief_text(a.brief), docs_dir=Path(a.docs), out_dir=Path(a.out),
                        interactive=not a.auto, approve=a.approve, max_iters=min(3, a.max_iters),
                        budget_tokens=a.budget_tokens, budget_minutes=a.budget_minutes, tournament=a.tournament,
                        workers=a.workers, seed=a.seed, settings=settings,
                        language=a.language)
    print(f"ForgeAI | {settings.describe()}")
    res = run_factory(cfg)
    print(json.dumps({k: v for k, v in res.items() if k != "final"}, indent=2))


def cmd_chat(a) -> None:
    from .chat import main as chat_main

    chat_main(a.agent, a.docs, a.language)


def cmd_evaluate(a) -> None:
    """Evaluate any agent definition (e.g. a hand-written baseline) against a run's eval set."""
    from .critic import annotate
    from .judge import Judge, scorecard
    from .llm import LLM, Budget
    from .runtime import AgentRuntime, load_definition, require_answer
    from .schemas import EvalSet

    run = Path(a.run)
    settings = Settings()
    llm = LLM(settings, Budget())
    defn = load_definition(a.agent)
    docs_dir = Path(a.docs) if a.docs else run / "knowledge"
    evals = EvalSet.model_validate_json((run / "evals.json").read_text(encoding="utf-8"))
    judge = Judge(llm)
    rt = AgentRuntime(defn, docs_dir, llm)
    results = annotate([judge.judge_case(c, require_answer(rt.ask(c.question, stage="evaluate"))) for c in evals.cases])
    sc = scorecard(results, 0, defn.version)
    out = Path(a.out) if a.out else Path(a.agent).with_suffix(".results.json")
    out.write_text(json.dumps({"scorecard": sc.model_dump(mode="json"),
                               "results": [r.model_dump(mode="json") for r in results]}, indent=2), encoding="utf-8")
    print(f"{defn.name}: {sc.passed}/{sc.n} ({sc.overall:.0%})  dev {sc.dev:.0%} holdout {sc.holdout:.0%}")
    print(f"failures by type: {sc.failures_by_type}\nmetrics: {sc.metrics}\nsaved -> {out}")


def cmd_compare(a) -> None:
    from .compare import compare

    compare(Path(a.run), Path(a.baseline_results), Path(a.out))


def cmd_regress(a) -> None:
    from .regression import run_regression

    run_regression(Path(a.run), Path(a.docs), Path(a.out))


def cmd_users(a) -> None:
    import getpass

    from . import auth

    if a.action == "list":
        for u in auth.list_users():
            print(f"{u['username']:<24} {u['role']}")
    elif a.action == "add":
        pw = getpass.getpass(f"Password for {a.username}: ")
        auth.create_user(a.username, pw, role=a.role, overwrite=a.reset)
        print(f"{'reset' if a.reset else 'created'} {a.username} ({a.role})")
    elif a.action == "remove":
        print("removed" if auth.delete_user(a.username) else "no such user")


def cmd_ping(a) -> None:
    from .llm import LLM

    s = Settings()
    s.cache = False
    print(json.dumps(LLM(s).ping(), indent=2))


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="forge", description="ForgeAI: the agent that builds agents")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="run the factory end to end")
    b.add_argument("--brief", required=True, help="brief text or path to a .txt file")
    b.add_argument("--docs", required=True, help="folder of documents")
    b.add_argument("--out", required=True, help="output run folder")
    b.add_argument("--auto", action="store_true", help="unattended: answer clarifying questions with stated assumptions")
    b.add_argument("--approve", action="store_true", help="human checkpoint: approve/edit requirements before generation")
    b.add_argument("--tournament", action="store_true", help="prompt tournament between 3 candidate prompts")
    b.add_argument("--max-iters", type=int, default=3)
    b.add_argument("--budget-tokens", type=int, default=600_000)
    b.add_argument("--budget-minutes", type=float, default=60)
    b.add_argument("--workers", type=int, default=2)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--language", default="auto", help="reply language: auto, English, Hindi, Hinglish, Tamil, ...")
    b.set_defaults(fn=cmd_build)

    c = sub.add_parser("chat", help="chat with any produced agent")
    c.add_argument("agent", help="run folder or agent.yaml")
    c.add_argument("--docs", default=None, help="override knowledge folder")
    c.add_argument("--language", default=None, help="reply language override (auto, Hindi, Hinglish, Tamil, ...)")
    c.set_defaults(fn=cmd_chat)

    e = sub.add_parser("evaluate", help="score an agent definition on a run's eval set")
    e.add_argument("--agent", required=True)
    e.add_argument("--run", required=True)
    e.add_argument("--docs", default=None)
    e.add_argument("--out", default=None)
    e.set_defaults(fn=cmd_evaluate)

    cm = sub.add_parser("compare", help="factory vs hand-written baseline report")
    cm.add_argument("--run", required=True)
    cm.add_argument("--baseline-results", required=True)
    cm.add_argument("--out", required=True)
    cm.set_defaults(fn=cmd_compare)

    r = sub.add_parser("regress", help="re-run an old eval set after documents change")
    r.add_argument("--run", required=True)
    r.add_argument("--docs", required=True)
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_regress)

    us = sub.add_parser("users", help="manage web UI accounts")
    us.add_argument("action", choices=["list", "add", "remove"])
    us.add_argument("username", nargs="?")
    us.add_argument("--role", default="user", choices=["user", "admin"])
    us.add_argument("--reset", action="store_true", help="overwrite the password of an existing user")
    us.set_defaults(fn=cmd_users)

    pg = sub.add_parser("ping", help="check the configured models respond")
    pg.set_defaults(fn=cmd_ping)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
