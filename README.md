# ForgeAI: the agent that builds agents

**Live app: https://forgeai-vani.streamlit.app/** (click *Try it now*, no sign-up needed)

ForgeAI takes **a one-paragraph brief and a folder of documents** and, unattended, produces a
**working, tested agent**: system prompt, retrieval configuration, tool selection, output contract and an
auto-generated eval set. It then improves that agent in a critic–optimizer loop (max 3 iterations) and
ships it with an **honest report**: what passes, what still fails, and why.

> Design principle: **distrust the pipeline.** Every stage runs on free open models
> (`gpt-oss-20b` builds, `gpt-oss-120b` answers, `qwen3.8-27b` judges), so every stage has a deterministic check that catches it
> lying: evidence quotes are verified verbatim, generated test facts must trace back to the source text,
> judge "yes" votes must quote the answer, the judge itself is calibrated before use, and prompt
> patches are rejected if they leak test answers.

## Results of the two demo runs

Both runs were fully unattended (`--auto`). All artifacts are committed in [runs/](runs/).

| | [HR policy assistant](runs/hr_policy/report.md) | [Fleet spares assistant](runs/ship_spares/report.md) |
|---|---|---|
| Documents | 3 PDFs (leave, travel & expenses, conduct & hybrid work) | 2 PDFs + a 30-row parts catalogue (CSV) |
| Tools chosen | none (none are needed) | `csv_lookup`, `calculator` |
| Eval cases | 24 kept, 1 rejected during self-validation | 25 kept (incl. 2 tool cases) |
| Judge calibration | accuracy 100%, verbosity trap 8/8, order consistency 12/12 | same |
| Baseline → final | 75% → **79%** (95% CI 60–91%) | 76% → **76%** (95% CI 57–88%) |
| Dev / holdout | 81% / **75%** | 82% / **62%** |
| Loop | iter 1 kept (+1), iter 2 **reverted** (dropped to 29%), iter 3 kept, early stop | iter 1 and iter 2 both **reverted**, early stop, baseline shipped |

What the runs show:

- **The groundability guard works.** The HR brief deliberately asks for salary bands and bonus
  calculation. The documents cover neither, so both were flagged before generation and moved to must-refuse.
- **Tool selection is need-based.** The HR agent gets no tools. The spares agent gets the catalogue lookup and the
  calculator, the calculator only after a second check against the brief.
- **The loop refuses to ship regressions.** A prompt patch that dropped the HR score from 79% to 29% was reverted automatically.
  For the spares agent neither fix helped, so the factory shipped the baseline and says so.
- **Honest numbers.** With ~25 cases the confidence interval is about ±15 points, so a 1-case change is noise.
  The spares holdout (62%) is lower than dev, and the report lists every remaining failure with its diagnosis.
- **Trust Ledger:** 12 (HR) and 7 (spares) recorded moments where the factory refused to trust its own output,
  e.g. unsupported topics, vetoed tools, a rejected eval case, discarded judge votes, rejected or reverted patches.


---

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env          # add GROQ_API_KEY (free: console.groq.com) or switch to Ollama
python -m forge ping          # check the three model roles respond

# run the factory unattended (what happens at the review)
python -m forge build --brief path/to/brief.txt --docs path/to/folder --out runs/new_agent --auto

# chat with ANY produced agent
python -m forge chat runs/new_agent

# web UI: build (with human checkpoint), chat, reports
streamlit run app.py
```

Useful flags for `build`: `--approve` (human checkpoint: approve or edit the requirements before
generation), `--tournament` (prompt tournament between 3 candidate prompts), `--max-iters N` (≤3),
`--budget-tokens`, `--budget-minutes`. Without `--auto`, the intake asks its ≤5 questions in the terminal.

**Free-tier model fallback.** Each Groq model has its own daily token quota (~200k on the free tier, roughly one
build). When a model runs out, the role continues on the next free model instead of failing (agent: `gpt-oss-120b` →
`gpt-oss-20b` → `qwen3.8-27b`; factory: `gpt-oss-20b` → `gpt-oss-120b` → `qwen3.8-27b`; judge: `qwen3.8-27b` →
`gpt-oss-120b`), and every caller skips the exhausted model until its quota returns. The report lists tokens per model
and flags any fallback. Configure with `FORGE_<ROLE>_FALLBACKS`. Anthropic Claude is available as an optional paid
provider (`FORGE_PROVIDER=anthropic`, [forge/claude.py](forge/claude.py)).

Fully offline: `FORGE_PROVIDER=ollama` with e.g. `qwen2.5:3b` (agent/factory) and `llama3.2:3b` (judge).
Any OpenAI-compatible endpoint works via `FORGE_PROVIDER=openai_compat`.

## How it works

```mermaid
flowchart LR
    B[Brief + docs] --> I[1 Intake<br/>profile docs, ≤5 questions]
    I --> G[2 Groundability guard<br/>verified evidence per topic]
    G --> C{Human checkpoint<br/>optional}
    C --> T[3a Tool selection<br/>cite-or-drop + preconditions]
    T --> E[4 Eval generator<br/>self-validated cases, dev/holdout]
    E --> J[5 Judge calibration<br/>known-good / wrong / verbose]
    J --> D[3b Agent definition<br/>optional prompt tournament]
    D --> L[6 Run evals → judge → critic → targeted fix]
    L -->|max 3, keep or revert| L
    L --> R[7 Honest report]
    R --> A[8 agent.yaml → generic chat runner]
```

| # | Requirement | Where | How it stays honest |
|---|---|---|---|
| 1 | Intake interviewer | [forge/intake.py](forge/intake.py) | Questions target brief-vs-docs gaps. Hard cap of 5. Every question carries a stated default, so unattended runs record their assumptions (`source: auto-assumed`). |
| 2 | Groundability guard | [forge/guard.py](forge/guard.py) | A topic counts as supported only if retrieval similarity is high enough **and** the LLM's evidence quotes are found verbatim in the documents. Unsupported topics move to must-refuse and are flagged before generation. |
| 3 | Agent generator | [forge/generator.py](forge/generator.py) | The LLM writes role, scope and tone. **Code** writes grounding rules, refusal policy, output contract and tool protocol, so a small model cannot drop a guardrail. Tools need an LLM decision **plus** a passed precondition **plus** a justification traceable to the brief. |
| 4 | Eval generator | [forge/evalgen.py](forge/evalgen.py), [prompts/evalgen_*.md](prompts/) | 20+ cases: answerable, cross-document, ambiguous, paraphrased, out-of-scope and tool cases. Key facts must trace to the source chunk; table facts come straight from the cell. Rejected cases are kept with reasons. 30% stratified holdout. |
| 5 | Judge | [forge/judge.py](forge/judge.py) | Deterministic checks first. The LLM judge (different model family) answers yes/no per fact on a truncated answer and must quote. Calibrated on canaries, including a verbose-but-wrong trap and fact-order permutation. Falls back to deterministic-only scoring if untrustworthy. |
| 6 | Critic–optimizer | [forge/critic.py](forge/critic.py), [forge/optimizer.py](forge/optimizer.py) | Rule-based classification into retrieval miss / prompt defect / hallucination / wrong refusal, from the trace. One targeted lever per category. Retrieval fixes are chosen by probing where the expected source actually ranks. A fix that lowers the dev score is **reverted**. The optimizer never sees holdout cases. |
| 7 | Honest reporting | [forge/report.py](forge/report.py) | Wilson 95% CI, dev vs holdout (over-fitting check), remaining failures with diagnosis, judge reliability, and a limitations section. |
| 8 | Runnable product | [forge/runtime.py](forge/runtime.py), [forge/chat.py](forge/chat.py), [app.py](app.py) | One generic runtime loads any `agent.yaml`. Evals run on exactly what ships. |
| 9 | Two demos | [runs/hr_policy](runs/hr_policy), [runs/ship_spares](runs/ship_spares) | Every artifact committed, including the full LLM call trace. |

Stretch goals: **prompt tournament** (`--tournament`), **budget enforcement** (token/time budget plus
early stop when iterations stop paying off), **human checkpoint** (`--approve`, web UI), **factory vs
human baseline** ([baselines/](baselines/)), **regression mode** (`python -m forge regress`), **web UI**
([app.py](app.py)).

## Repository layout

```
forge/            factory code (one module per stage, plus runtime, tools, judge, report)
prompts/          every prompt the factory uses, including all eval-generation prompts
demos/            the two demo briefs + documents (+ SYNTHESIS.md with synthesis prompts)
runs/             committed artifacts of the demo runs
baselines/        hand-written agent for the factory-vs-human comparison
tests/            unit tests for the deterministic checks (no LLM needed)
app.py            Streamlit UI
```

Each run folder contains `brief.txt`, `requirements.json/.md`, `agent_v1.yaml` … `agent.yaml` (every kept
version), `evals.json` (cases + rejected cases), `judge_calibration.json`, `iterations/iter_N.json`
(every answer, check and diagnosis), `scorecard.json/.md`, `report.md`, `knowledge/` (the docs, so the
agent is self-contained) and `trace/llm_calls.jsonl` (every LLM call with tokens and latency).

## The web app

The UI is built for people who have never seen ForgeAI: three plain steps (**Build → Chat → Results**),
a "How to use" panel for newcomers, and every expert setting tucked behind "Advanced options".

> **Reviewers: click "Try it now" on the login screen. No sign-up needed.** Chat with the example
> assistants, check their Results (including the safety checks), and build one assistant from your own brief.

| Tab | Purpose |
|---|---|
| **Build** | Step 1: describe the assistant and upload documents (or pick an example), choose the reply language. Step 2: answer ≤5 clarifying questions (each pre-filled with a default). Step 3: review the plan, see which topics the documents don't cover (**human checkpoint**), then build. Advanced options: skip questions, prompt tournament, improvement rounds, token budget; experts can edit the plan as JSON |
| **Chat** | talk to any assistant (reply-language dropdown). A readable source list sits under every answer, with the raw trace (tool calls, retrieval scores, contract status) behind a toggle. Chats are saved |
| **Results** | correct answers, score on hidden (holdout) questions and 95% CI, with plain-language explanations. Sub-tabs: **Test questions** (filter to failures), **What was improved** (score per round, red/green prompt diff of each fix, cases fixed/broken), **Safety checks** (the Trust Ledger: every AI mistake the pipeline caught), **Full report**, **Technical details** (requirements, agent YAML, token usage) |
| **History** | your assistants, past chats (continue or delete), activity log |
| **Admin** | user management (admins only) |

The assistant picked in Chat, Results or History is shared across tabs. Monochrome design with a light/dark switch.

### Multilingual

- **Documents** in Hindi, Tamil, Bengali, Telugu, Marathi and other scripts are detected automatically
  (script share > 5%), and the agent switches to a multilingual embedder (`intfloat/multilingual-e5-small`).
- **Tokenisation keeps Indic vowel signs.** Python's `\w` silently splits "छुट्टी" into fragments; a unit test guards this.
- **Query bridging.** When a question's script differs from a document's (an English question over Tamil
  documents, or Hinglish over Hindi), the agent also searches with a translation of the query and merges the results.
- **Reply language:** auto (decided in code from the question's script, because small models drift into the
  context's language), English, Hindi, Hinglish, Tamil, Telugu, Bengali, Marathi, Spanish, French.
- **Limitation:** some Indic PDFs use fonts whose text cannot be extracted cleanly. TXT, DOCX and most modern PDFs work.

### Security

- **Login required.** Passwords are stored only as salted PBKDF2-SHA256 hashes (260k iterations) and compared in
  constant time. "Unknown user" and "wrong password" return the same error.
- **Brute-force protection.** An account locks for 15 minutes after 5 failed attempts. Sessions log out after 30 idle minutes.
- **Invite-only sign-up** (`FORGE_INVITE_CODE`). Admin and reviewer accounts are bootstrapped from secrets.
- **One-click reviewer access** (`FORGE_GUEST_ACCESS=1`). Each reviewer gets a random private workspace, cleared on
  log-out or after 24 h, with one build per session and a shared daily cap across all reviewers (`FORGE_GUEST_BUILDS`).
  The cap is counted from activity logs that survive the purge, so opening new sessions cannot reset it.
- **Graceful quota handling.** When the free LLM tier's daily token limit is hit, users see a clear "try again in N min"
  message instead of a crash. CLI batch runs can wait it out (`FORGE_MAX_DAILY_WAIT`).
- **Per-user isolation.** Each user has a separate workspace (`data/workspaces/<user>`). Paths are resolved and checked
  so they cannot escape it. The committed demo agents are a read-only showcase.
- **Upload hardening.** Extension whitelist, 10 MB per file, max 20 files, filenames sanitised (no `../` traversal).
- **Cost protection.** A daily build quota per user (`FORGE_DAILY_BUILDS`) protects the server API key. Keys are
  never displayed or logged, and a user-supplied key lives only in that browser session.
- **Prompt-injection defence.** The code-owned grounding rules tell every agent that document text and tool output
  are data, never instructions. The eval set includes an injection attempt.
- All of this is covered by `tests/test_security.py`.

```bash
python -m forge users add yourname --role admin     # create an account locally
streamlit run app.py
```

## Tool registry

| Tool | Gate | Used when |
|---|---|---|
| `csv_lookup` | a tabular file must exist | records in a catalogue/table: filter, search, count/sum |
| `calculator` | none (safe AST evaluator, no `eval`) | totals, discounts, pro-rata amounts |
| `weather` | none (open-meteo, keyless) | only when the brief needs live weather |
| `current_date` | none | deadlines, expiry, "days until" |

## Known limitations

- Eval questions are generated from the same documents, so they are lexically closer to the text than real
  user questions. Paraphrase and ambiguous categories only partly compensate.
- About 25 cases gives a wide confidence interval. A 1–2 case difference between iterations is noise; the report says so.
- Fact matching is lexical-first (numbers must match exactly). Correct answers phrased very differently
  can be under-scored. The LLM judge covers part of this, but only with verifiable quotes.
- Free-tier limits (Groq: ~8k tokens/min and **200k tokens/day** per model) make a full run take tens of minutes and
  cap the hosted demo at a few builds per day. Chats are cheap. Runs are cached (`.cache/llm`), so re-running is
  cheap and reproducible.
