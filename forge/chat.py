"""Generic chat runner: loads ANY agent definition produced by the factory."""
from __future__ import annotations

import sys
from pathlib import Path

from .config import Settings
from .llm import LLM, Budget
from .runtime import AgentRuntime, load_definition


def resolve(agent: str, docs: str | None) -> tuple[Path, Path]:
    p = Path(agent)
    yaml_path = p / "agent.yaml" if p.is_dir() else p
    defn = load_definition(yaml_path)
    if docs:
        return yaml_path, Path(docs)
    kd = Path(defn.knowledge.get("docs_dir", "knowledge"))
    return yaml_path, (kd if kd.is_absolute() else yaml_path.parent / kd)


def main(agent: str, docs: str | None = None, language: str | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    yaml_path, docs_dir = resolve(agent, docs)
    defn = load_definition(yaml_path)
    settings = Settings()
    settings.cache = False
    rt = AgentRuntime(defn, docs_dir, LLM(settings, Budget(max_tokens=10**9, max_seconds=10**9)))
    print(f"\n{defn.name} (v{defn.version})  |  tools: {', '.join(defn.tools) or 'none'}  |  model: {rt._model_name()}")
    print(f"knowledge: {docs_dir}  ({len(rt.docs)} files, {len(rt.chunks)} chunks)")
    print("Type a question. Commands: /sources (show retrieved chunks of last answer), /reset, /quit\n")
    history: list[dict] = []
    last = None
    while True:
        try:
            q = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in {"/quit", "/exit"}:
            break
        if q == "/reset":
            history.clear()
            print("(conversation reset)")
            continue
        if q == "/sources":
            if last:
                for h in last.retrieved:
                    print(f"  [{h.chunk.id}] sim={h.dense:.2f}  {h.chunk.text[:160]}...")
            continue
        last = rt.ask(q, history, language=language)
        tag = " [refused]" if last.refused else " [needs clarification]" if last.needs_clarification else ""
        print(f"\nagent{tag} > {last.answer}")
        if last.citations:
            print(f"  sources: {', '.join(last.citations)}")
        for tc in last.tool_calls:
            print(f"  tool: {tc['tool']}({tc['args']})")
        if not last.contract_valid:
            print(f"  (contract warning: {last.contract_errors})")
        print()
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": last.answer}]


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
