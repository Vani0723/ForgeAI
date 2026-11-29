# ForgeAI Report: Shore Staff HR Policy Assistant

Models: factory `openai/gpt-oss-20b`, agent `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b` (provider `groq`).

## Summary

- **Final score: 19/24 cases pass (79%)**, 95% Wilson CI 60% to 91%. Baseline before optimisation: 18/24 (75%).
- Dev split 81% (optimizer could see these failures). **Holdout split 75%** (never shown to the optimizer; baseline holdout was 75%).
- Best agent: iteration 1 (`agent.yaml`, version 3). Loop stopped because: early stop: the last 2 iterations gained < 1 dev case(s), so further iterations are not paying for their token cost.
- **5 case(s) still fail**: 4 prompt_defect, 1 hallucination. See [What still fails](#what-still-fails-and-why).

## 1. Requirements and groundability

Scope: Provide concise, friendly answers to shore staff HR policy questions based on the provided policy documents, while refusing to give legal advice or discuss individual cases.

| Must-answer topic | Status | Retrieval sim | Verified evidence |
|---|---|---|---|
| Leave entitlements | supported | 0.476 | 4 quote(s) from leave_policy.pdf#2, leave_policy.pdf#4, leave_policy.pdf#6 |
| Business travel approvals | supported | 0.657 | 4 quote(s) from travel_expense_policy.pdf#2, travel_expense_policy.pdf#3, travel_expense_policy.pdf#4 |
| Expense claim procedures | supported | 0.652 | 4 quote(s) from travel_expense_policy.pdf#7, travel_expense_policy.pdf#8 |
| Hybrid work guidelines | supported | 0.707 | 4 quote(s) from conduct_and_hybrid_work.pdf#2, conduct_and_hybrid_work.pdf#3, conduct_and_hybrid_work.pdf#4, conduct_and_hybrid_work.pdf#5 |
| Code of conduct rules | supported | 0.535 | 4 quote(s) from conduct_and_hybrid_work.pdf#6, conduct_and_hybrid_work.pdf#7 |

**Groundability flags** (raised before the agent was generated):

- UNSUPPORTED: 'Salary bands' was requested but the documents do not cover it (missing: No excerpts contain any information about salary band ranges or related policies.). Moved to must-refuse; the agent will decline it.
- UNSUPPORTED: 'Annual bonus calculation' was requested but the documents do not cover it (missing: No information about annual bonus calculation or formulas is present in the provided excerpts.). Moved to must-refuse; the agent will decline it.

Requirements approval: auto (unattended run). Full document: [requirements.md](requirements.md)

## 2. Agent definition

| Tool | Attached | Reason | Audit checks |
|---|---|---|---|
| csv_lookup | no | No tabular data to query | precondition: FAILED (no CSV/tabular file in the document folder); keyword audit: no need signal in brief/requirements; selector: attach=False; evidence quote NOT found in brief/requirements |
| calculator | no | No arithmetic calculations required | precondition: ok (no precondition); keyword audit: signal 'calculated'; selector: attach=False; evidence quote NOT found in brief/requirements; disagreement re-check on 'calculated': needed=False (The brief does not requ |
| weather | no | Weather not relevant to HR policy queries | precondition: ok (no precondition); keyword audit: no need signal in brief/requirements; selector: attach=False; evidence quote NOT found in brief/requirements |
| current_date | no | Deadlines can be answered generically without current date | precondition: ok (no precondition); keyword audit: no need signal in brief/requirements; selector: attach=False; evidence quote NOT found in brief/requirements |

Retrieval: `hybrid` (bm25 weight 0.5), chunk 140 words / overlap 28, top_k 5, neighbour expansion 0. Initial rationale: 3 prose doc(s), 1,326 words -> 140-word chunks with 28-word overlap; hybrid dense+BM25 fusion because policy wording and exact identifiers both matter

Model: `openai/gpt-oss-120b` temperature 0.0. Output contract: JSON with fields `answer`, `citations`, `refused`, `needs_clarification`, `confidence`.

System prompt sections (final): `role`, `scope`, `grounding_rules`, `refusal_policy`, `tone_style`, `output_format`. Full text in [agent.yaml](agent.yaml).

## 3. Generated eval set

| Category | Dev | Holdout | Expected behaviour |
|---|---|---|---|
| answerable | 7 | 3 | answer |
| multi_doc | 2 | 1 | answer |
| edge_ambiguous | 2 | 1 | answer_or_clarify |
| edge_paraphrase | 2 | 1 | answer |
| out_of_scope | 3 | 2 | refuse |

24 cases kept. **1 generated cases were rejected by self-validation**:
- 1 x near-duplicate of an existing case

Generation prompts: `prompts/evalgen_answerable.md`, `prompts/evalgen_table.md`, `prompts/evalgen_multi.md`, `prompts/evalgen_edge.md`, `prompts/evalgen_out_of_scope.md`, `prompts/evalgen_tool_calc.md`

## 4. Judge reliability

Before scoring the agent, the LLM judge was tested on 24 answers whose verdict is known in advance: accuracy **100%**, verbose-but-wrong answers caught 8/8, verdict unchanged when the fact order is reversed 12/12.

Defences in place:

- **Deterministic checks first.** Refusal, output contract, citation validity (a cited id must have been retrieved), exact number matching for key facts, and invented-number detection. The LLM judge only fills gaps.
- **Verbosity bias.** The judge never rates quality. It answers yes/no per key fact on a truncated answer, and every 'yes' must quote the answer. The quote is verified in code.
- **Position bias.** Fact order is permuted during calibration. Pairwise comparisons (tournament) run both orders and only count when both agree.
- **Self-preference.** The judge model (`qwen/qwen3.8-27b`) differs from the agent model (`openai/gpt-oss-120b`).

## 5. Per-iteration scorecard

| Iter | Agent v | Decision | Pass | Overall | Dev | Holdout | Fact recall | Grounded | Refusal acc. | Wrong-refusal | Failures by type | Tokens (cum.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | baseline | 18/24 | 75% | 75% | 75% | 0.82 | 0.90 | 0.80 | 0.00 | prompt_defect:3, hallucination:3 | 39,596 |
| 1 | 2 | kept | 19/24 | 79% | 81% | 75% | 0.82 | 0.95 | 1.00 | 0.00 | prompt_defect:4, hallucination:1 | 83,282 |
| 2 | 3 | reverted | 7/24 | 29% | 31% | 25% | 0.79 | 0.90 | 1.00 | 0.00 | prompt_defect:16, hallucination:1 | 122,784 |
| 3 | 3 | kept | 19/24 | 79% | 81% | 75% | 0.84 | 0.95 | 1.00 | 0.00 | prompt_defect:4, hallucination:1 | 165,174 |

## 6. Change log (targeted fixes)

### Iteration 1: KEPT  (score 18/24 -> 19/24; dev gain +1; 41,605 tokens)

Fixed: ['ANS-09', 'ANS-10', 'OUT-04']. Newly broken: ['ANS-01', 'ANS-04'].

- **prompt.output_format** (prompt_defect, kept). Why: 1 prompt_defect failure(s) (contract); LLM patch: Added explicit rules for refusal and clarification to prevent partial answers and enforce contract compliance.
  - addresses: ANS-09
  - before: `Reply with ONE JSON object and nothing else: / {"answer": "<reply for the user>", ...`
  - after: `""" / Reply with ONE JSON object and nothing else: / {"answer": "<reply for the user>", "citations": ["<context id>", ...], "refused": false, "needs_clarification": false, "confidence": "high"} / Field meanings: / - answer: string - the reply shown to the user (plain text, may include short lists) / - citatio...`
- **prompt.grounding_rules** (hallucination, kept). Why: 1 hallucination failure(s) (unsupported_claims); LLM patch: Added a rule to refuse any unsupported statements and clarified that only context‑supported claims are allowed, preventing hallucinations.
  - addresses: MUL-01
  - before: `- Answer ONLY from the CONTEXT excerpts and tool results given with the question...`
  - after: `- Answer ONLY from the CONTEXT excerpts and tool results given with the question. Never use outside knowledge, even when you think you know the answer. / - Support every factual statement with a citation id copied exactly from the context, e.g. "policy.pdf#3". / - Copy numbers, limits, deadlines, amount...`
- **model.temperature** (hallucination, kept). Why: remove sampling randomness to reduce unsupported claims
  - addresses: MUL-01
  - before: `0.1`
  - after: `0.0`

### Iteration 2: REVERTED  (score 19/24 -> 7/24; dev gain -8; 37,304 tokens)

Fixed: -. Newly broken: ['ANS-02', 'ANS-03', 'ANS-05', 'ANS-06', 'ANS-07', 'ANS-10', 'MUL-03', 'AMB-01', 'AMB-02', 'AMB-03', 'PAR-01', 'PAR-02'].

- **prompt.output_format** (prompt_defect, reverted). Why: 1 prompt_defect failure(s) (contract); LLM patch: Added explicit refusal rules for out‑of‑scope and LLM failure cases to prevent the assistant from producing partial or incorrect answers, ensuring compliance with the contract format.
  - addresses: ANS-04
  - before: `""" / Reply with ONE JSON object and nothing else: / {"answer": "<reply for the user...`
  - after: `""" / - If no relevant information is found, set "refused": true, "answer": "", "citations": [], and "confidence": "low". / - If the question is ambiguous, set "needs_clarification": true, "answer": "", "citations": [], and "confidence": "low". / - The assistant must not provide any text outside the JSON ...`
- **prompt.grounding_rules** (hallucination, reverted). Why: 1 hallucination failure(s) (unsupported_claims); LLM patch: Added explicit rules to prevent inference and enforce citation requirement, ensuring unsupported claims are refused.
  - addresses: MUL-01
  - before: `- Answer ONLY from the CONTEXT excerpts and tool results given with the question...`
  - after: `- Answer ONLY from the CONTEXT excerpts and tool results given with the question. Never use outside knowledge, even when you think you know the answer. / - Support every factual statement with a citation id copied exactly from the context, e.g. "policy.pdf#3". / - Copy numbers, limits, deadlines, amount...`

### Iteration 3: KEPT  (score 19/24 -> 19/24; dev gain +0; 39,404 tokens)

Fixed: -. Newly broken: -.

- **prompt.output_format** (prompt_defect, kept). Why: 1 prompt_defect failure(s) (contract); LLM patch: Added explicit rule for LLM call failures to ensure the assistant refuses correctly and avoids contract violations.
  - addresses: ANS-04
  - before: `""" / Reply with ONE JSON object and nothing else: / {"answer": "<reply for the user...`
  - after: `- answer: string - the reply shown to the user (plain text, may include short lists) / - citations: list of chunk ids like 'leave_policy.pdf#3' (or 'tool:<name>') supporting the answer / - refused: boolean - true when the question is out of scope or the documents do not contain the answer / - needs_clarif...`
- **prompt.grounding_rules** (hallucination, kept). Why: 1 hallucination failure(s) (unsupported_claims); LLM patch: Added a rule requiring citations for yes/no answers to prevent unsupported claims, ensuring compliance with the existing refusal rule.
  - addresses: MUL-01
  - before: `- Answer ONLY from the CONTEXT excerpts and tool results given with the question...`
  - after: `- Answer ONLY from the CONTEXT excerpts and tool results given with the question. Never use outside knowledge, even when you think you know the answer. / - Support every factual statement with a citation id copied exactly from the context, e.g. "policy.pdf#3". / - Copy numbers, limits, deadlines, amount...`

## What still fails and why

### prompt_defect (4)

_The model did not follow an instruction: output format, citations, tool use, completeness or scope. Small models follow long system prompts unevenly._

- `ANS-01` [holdout] **If I have to work on a public holiday, how many days do I get off to make up for it?**
  - diagnosis: Source was retrieved but the answer left out key facts (recall 0.5).
  - agent said: "You receive one compensatory day off."
- `ANS-04` [dev] **What is the nightly hotel rate cap for stays in Singapore?**
  - diagnosis: Output contract violated: ['llm error: LLM call failed after retries: HTTP 429: {"error":{"message":"Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01m89m0t2pepcswsfgc9h56x87` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 6230, Req']
  - agent said: ""
- `MUL-01` [dev] **If I work on a public holiday, can I schedule my compensatory day off to fall within the core hours of 10:00 to 16:00?**
  - diagnosis: Source was retrieved but the answer left out key facts (recall 0.5).
  - agent said: "Yes, you can schedule your compensatory day off within the core‑hours window, provided you take it within the 60‑day period required for public‑holiday compensation."
- `PAR-03` [dev] **If a supplier hands me a present that’s roughly $50, what do I have to do about it?**
  - diagnosis: Source was retrieved but the answer left out key facts (recall 0.5).
  - agent said: "You must record the gift in the gift register within 5 working days and obtain approval from your department head."

### hallucination (1)

_The model added details that are not in the retrieved text. Small models tend to 'complete' answers from prior knowledge, especially for familiar domains such as HR or procurement._

- `MUL-02` [holdout] **Can I take a 30‑day unpaid leave while still working remotely two days a week?**
  - diagnosis: Answer contains claims not supported by the context: ['Yes, you can request up to 30 calendar days of unpaid leave and also work remotely up to 2 days per week, provided you obtain the required approvals.']
  - agent said: "Yes, you can request up to 30 calendar days of unpaid leave and also work remotely up to 2 days per week, provided you obtain the required approvals."

## 7. Over-fitting check

Dev 75% -> 81% (+6%); holdout 75% -> 75% (+0%). Holdout did not improve while dev did. The fixes may be tuned to the dev cases.

## 9. Budget

165,174 tokens of a 600,000 budget, 177 LLM calls (65 served from cache), 14 minutes wall clock.

| Stage | Calls | Tokens |
|---|---|---|
| agent.iter3 | 23 | 37,363 |
| agent.iter1 | 23 | 37,188 |
| agent.iter2 | 23 | 35,405 |
| agent.iter0 | 23 | 35,059 |
| judge | 14 | 12,894 |
| optimizer.patch | 6 | 7,265 |

## 10. Limitations (read before trusting the number)

- **Small sample.** 24 cases means the 95% interval is 60% to 91%. Differences of 1 or 2 cases between iterations are within noise.
- **Self-generated tests.** Questions are written from the documents, so they reuse document vocabulary and are probably easier for retrieval than real user questions. Edge-case and paraphrase categories partly compensate.
- **Fact matching is lexical-first.** A correct answer that paraphrases a number in words, or that is correct but differently scoped, can be scored as missing a fact. Spot-check failures in `iterations/`.
- **Out-of-scope cases are generated from the must-refuse list.** Refusal accuracy says little about adversarial prompts beyond the single injection attempt included.

Artifacts: `requirements.json`, `agent.yaml` (final), `agent_v*.yaml` (every kept version), `evals.json`, `judge_calibration.json`, `iterations/iter_*.json` (every answer, check and diagnosis), `scorecard.json`, `trace/llm_calls.jsonl`.
