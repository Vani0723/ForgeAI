"""Factory vs human baseline: same eval set, side by side, per case and per category."""
from __future__ import annotations

import json
from pathlib import Path


def compare(run: Path, baseline_results: Path, out: Path) -> None:
    factory = {r["case_id"]: r for r in json.loads((run / "results_final.json").read_text(encoding="utf-8"))}
    base = json.loads(baseline_results.read_text(encoding="utf-8"))
    human = {r["case_id"]: r for r in base["results"]}
    rows, cat = [], {}
    for cid, f in factory.items():
        h = human.get(cid)
        if not h:
            continue
        c = cat.setdefault(f["category"], {"n": 0, "factory": 0, "human": 0})
        c["n"] += 1
        c["factory"] += int(f["passed"])
        c["human"] += int(h["passed"])
        if f["passed"] != h["passed"]:
            rows.append((cid, f["category"], f["question"], "factory" if f["passed"] else "human",
                         (h if f["passed"] else f).get("diagnosis", "")))
    fs = sum(int(f["passed"]) for f in factory.values())
    hs = sum(int(h["passed"]) for h in human.values())
    md = ["# Factory vs hand-written baseline", "",
          f"Same {len(factory)} generated eval cases, same judge. Factory: **{fs}/{len(factory)}**. Human baseline: **{hs}/{len(human)}**.", "",
          "| Category | n | Factory | Human |", "|---|---|---|---|"]
    md += [f"| {k} | {v['n']} | {v['factory']} | {v['human']} |" for k, v in cat.items()]
    md += ["", "## Cases where they disagree", "", "| Case | Category | Winner | Question | Why the loser failed |", "|---|---|---|---|---|"]
    md += [f"| {r[0]} | {r[1]} | {r[3]} | {r[2][:90]} | {r[4][:120]} |" for r in rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"factory {fs} vs human {hs} -> {out}")
