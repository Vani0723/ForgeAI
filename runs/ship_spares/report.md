# ForgeAI Report: Fleet Spares Assistant

Models: factory `openai/gpt-oss-20b`, agent `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b` (provider `groq`).

## Summary

- **Final score: 19/25 cases pass (76%)**, 95% Wilson CI 57% to 88%. Baseline before optimisation: 19/25 (76%).
- Dev split 82% (optimizer could see these failures). **Holdout split 62%** (never shown to the optimizer; baseline holdout was 62%).
- Best agent: iteration 0 (`agent.yaml`, version 1). Loop stopped because: early stop: the last 2 iterations gained < 1 dev case(s), so further iterations are not paying for their token cost.
- **6 case(s) still fail**: 6 prompt_defect. See [What still fails](#what-still-fails-and-why).

## 1. Requirements and groundability

Scope: Provide concise, business‑like answers to fleet procurement officers about spare parts, inventory, and procurement policy.

| Must-answer topic | Status | Retrieval sim | Verified evidence |
|---|---|---|---|
| part_search | supported | 0.584 | 3 quote(s) from spares_catalogue.csv#16, spares_catalogue.csv#25, spares_catalogue.csv#9 |
| stock_levels | supported | 0.45 | 4 quote(s) from spares_catalogue.csv#11, spares_catalogue.csv#26, spares_catalogue.csv#27, spares_catalogue.csv#28 |
| lead_times | supported | 0.384 | 3 quote(s) from spares_catalogue.csv#0, spares_catalogue.csv#14, spares_catalogue.csv#2 |
| order_total_formula | supported | 0.779 | 4 quote(s) from supplier_terms.pdf#1, supplier_terms.pdf#3, supplier_terms.pdf#4 |
| approval_level | supported | 0.752 | 3 quote(s) from procurement_policy.pdf#3 |

Requirements approval: auto (unattended run). Full document: [requirements.md](requirements.md)

## 2. Agent definition

| Tool | Attached | Reason | Audit checks |
|---|---|---|---|
| csv_lookup | **yes** | The assistant must search and report on spare parts, stock levels, and lead times from the spares_catalogue.csv file. | precondition: ok (tabular files: ['spares_catalogue.csv']); keyword audit: signal 'spare'; selector: attach=True; evidence quote verified in brief/requirements |
| calculator | **yes** | Attached after re-check: the brief asks for it ('It should help them find ship spare parts in our spares catalogue (by part number, equipmen | precondition: ok (no precondition); keyword audit: signal 'totals'; selector: attach=False; evidence quote NOT found in brief/requirements; disagreement re-check on 'totals': needed=True (The brief explicitly requires ca |
| weather | no | Weather information is not needed for procurement queries. | precondition: ok (no precondition); keyword audit: no need signal in brief/requirements; selector: attach=False; evidence quote NOT found in brief/requirements |
| current_date | no | No date-dependent calculations are required. | precondition: ok (no precondition); keyword audit: no need signal in brief/requirements; selector: attach=False; evidence quote NOT found in brief/requirements |

Retrieval: `hybrid` (bm25 weight 0.6), chunk 140 words / overlap 28, top_k 5, neighbour expansion 0. Initial rationale: 2 prose doc(s), 665 words -> 140-word chunks with 28-word overlap; 1 table(s) -> one row per chunk and a heavier lexical weight (codes/IDs match lexically); hybrid dense+BM25 fusion because policy wording and exact identifiers both matter

Model: `openai/gpt-oss-120b` temperature 0.1. Output contract: JSON with fields `answer`, `citations`, `refused`, `needs_clarification`, `confidence`.

System prompt sections (final): `role`, `scope`, `grounding_rules`, `refusal_policy`, `tone_style`, `tool_guidance`, `output_format`. Full text in [agent.yaml](agent.yaml).

## 3. Generated eval set

| Category | Dev | Holdout | Expected behaviour |
|---|---|---|---|
| answerable | 6 | 3 | answer |
| multi_doc | 2 | 1 | answer |
| edge_ambiguous | 2 | 1 | answer_or_clarify |
| edge_paraphrase | 2 | 1 | answer |
| out_of_scope | 3 | 2 | refuse |
| tool | 2 | 0 | answer |

25 cases kept. **0 generated cases were rejected by self-validation**:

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
| 0 | 1 | baseline | 19/25 | 76% | 82% | 62% | 0.78 | 1.00 | 1.00 | 0.00 | prompt_defect:6 | 101,188 |
| 1 | 2 | reverted | 16/25 | 64% | 65% | 62% | 0.70 | 1.00 | 1.00 | 0.00 | prompt_defect:9 | 148,266 |
| 2 | 2 | reverted | 17/25 | 68% | 71% | 62% | 0.68 | 1.00 | 1.00 | 0.00 | prompt_defect:8 | 191,734 |

## 6. Change log (targeted fixes)

### Iteration 1: REVERTED  (score 19/25 -> 16/25; dev gain -3; 46,190 tokens)

Fixed: -. Newly broken: ['ANS-02', 'MUL-02', 'PAR-02'].

- **prompt.tool_guidance** (prompt_defect, reverted). Why: 2 prompt_defect failure(s) (tool_use); LLM patch: Added explicit rule that total cost calculations must use csv_lookup for price and calculator for math, ensuring the tools are invoked for arithmetic queries.
  - addresses: TOO-01, TOO-02
  - before: `- csv_lookup: use it for questions about specific records in spares_catalogue.cs...`
  - after: `- csv_lookup: use it for questions about specific records in spares_catalogue.csv (columns: part_no, description, equipment, maker, unit_price_usd, stock_qty, warehouse, lead_time_days, supplier_id, criticality). Filter by the exact code or name the user gives. Trust tool rows over excerpts if they ...`

### Iteration 2: REVERTED  (score 19/25 -> 17/25; dev gain -2; 42,417 tokens)

Fixed: -. Newly broken: ['ANS-02', 'PAR-02'].

- **prompt.tool_guidance** (prompt_defect, reverted). Why: 2 prompt_defect failure(s) (tool_use); LLM patch: Added explicit rule that cost calculations must use csv_lookup for unit price and calculator for math, ensuring the assistant calls the tools.
  - addresses: TOO-01, TOO-02
  - before: `- csv_lookup: use it for questions about specific records in spares_catalogue.cs...`
  - after: `- csv_lookup: use it for questions about specific records in spares_catalogue.csv (columns: part_no, description, equipment, maker, unit_price_usd, stock_qty, warehouse, lead_time_days, supplier_id, criticality). Filter by the exact code or name the user gives. Trust tool rows over excerpts if they ...`

## What still fails and why

### prompt_defect (6)

_The model did not follow an instruction: output format, citations, tool use, completeness or scope. Small models follow long system prompts unevenly._

- `ANS-06` [holdout] **What is the maximum amount a superintendent can authorize for an emergency purchase before normal approval?**
  - diagnosis: Source was retrieved but the answer left out key facts (recall 0.5).
  - agent said: "The superintendent can authorize an emergency purchase of up to USD 15,000 before normal approval is required."
- `MUL-01` [holdout] **When can fleet procurement officers use the supplier schedule for spare parts ordering?**
  - diagnosis: Source was retrieved but the answer left out key facts (recall 0.0).
  - agent said: "Fleet procurement officers may use the supplier schedule when placing orders with a preferred supplier listed in the schedule."
- `MUL-03` [dev] **When can we report defective parts for a spare received from a supplier that is covered by the 2026 schedule?**
  - diagnosis: Source was retrieved but the answer left out key facts (recall 0.5).
  - agent said: "Defective parts must be reported to the supplier within the warranty period specified in the supplier terms."
- `AMB-01` [holdout] **How much can a superintendent push for a quick buy before the regular sign‑off?**
  - diagnosis: Source was retrieved but the answer left out key facts (recall 0.5).
  - agent said: "A superintendent can authorise an emergency purchase of up to USD 15,000 before the regular approval is required."
- `TOO-01` [dev] **If we need to purchase 3 flame scanners for our Oil-Fired Boiler OB-1 fleet, what will be the total cost in USD?**
  - diagnosis: Expected tool(s) not called; called [].
  - agent said: "Answer: Total cost = 3 × 1250.0 USD. Details: - Unit price per flame scanner is 1250.0 USD (spares_catalogue.csv#27)."
- `TOO-02` [dev] **What is the total cost for 6 wear rings?**
  - diagnosis: Expected tool(s) not called; called [].
  - agent said: "Answer: Total cost = 6 × 325.5 USD"

## 7. Over-fitting check

Dev 82% -> 82% (+0%); holdout 62% -> 62% (+0%). No measurable change on either split.

## 8. Prompt tournament

Three system-prompt styles were evaluated on the same 12 dev cases before the loop started.

| Style | Passed | Rate | Fact recall | Refusal accuracy |
|---|---|---|---|---|
| friendly | 9/12 | 75% | 0.75 | 1.00 |
| structured (winner) | 9/12 | 75% | 0.75 | 1.00 |
| precise | 8/12 | 67% | 0.70 | 1.00 |

Tie broken with position-debiased pairwise judging: {'friendly': 0, 'structured': 4, 'tie': 4}

## 9. Budget

191,734 tokens of a 600,000 budget, 209 LLM calls (76 served from cache), 523 minutes wall clock, of which at least 478 minutes had no call in progress because the free tier's daily token limit was refilling (rate-limit waits are not counted against the time budget).

| Stage | Calls | Tokens |
|---|---|---|
| agent.iter1 | 23 | 41,871 |
| agent.iter2 | 22 | 39,991 |
| agent.iter0 | 13 | 22,487 |
| agent.tournament.structured | 12 | 21,470 |
| agent.tournament.precise | 12 | 21,156 |
| agent.tournament.friendly | 11 | 19,729 |
| judge | 20 | 16,988 |
| judge.pairwise | 16 | 4,602 |
| optimizer.patch | 2 | 1,939 |
| generator.prompt | 2 | 1,501 |

## 10. Limitations (read before trusting the number)

- **Small sample.** 25 cases means the 95% interval is 57% to 88%. Differences of 1 or 2 cases between iterations are within noise.
- **Self-generated tests.** Questions are written from the documents, so they reuse document vocabulary and are probably easier for retrieval than real user questions. Edge-case and paraphrase categories partly compensate.
- **Fact matching is lexical-first.** A correct answer that paraphrases a number in words, or that is correct but differently scoped, can be scored as missing a fact. Spot-check failures in `iterations/`.
- **Out-of-scope cases are generated from the must-refuse list.** Refusal accuracy says little about adversarial prompts beyond the single injection attempt included.

Artifacts: `requirements.json`, `agent.yaml` (final), `agent_v*.yaml` (every kept version), `evals.json`, `judge_calibration.json`, `iterations/iter_*.json` (every answer, check and diagnosis), `scorecard.json`, `trace/llm_calls.jsonl`.
