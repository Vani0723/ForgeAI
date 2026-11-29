## 5. Per-iteration scorecard

| Iter | Agent v | Decision | Pass | Overall | Dev | Holdout | Fact recall | Grounded | Refusal acc. | Wrong-refusal | Failures by type | Tokens (cum.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | baseline | 18/24 | 75% | 75% | 75% | 0.82 | 0.90 | 0.80 | 0.00 | prompt_defect:3, hallucination:3 | 39,596 |
| 1 | 2 | kept | 19/24 | 79% | 81% | 75% | 0.82 | 0.95 | 1.00 | 0.00 | prompt_defect:4, hallucination:1 | 83,282 |
| 2 | 3 | reverted | 7/24 | 29% | 31% | 25% | 0.79 | 0.90 | 1.00 | 0.00 | prompt_defect:16, hallucination:1 | 122,784 |
| 3 | 3 | kept | 19/24 | 79% | 81% | 75% | 0.84 | 0.95 | 1.00 | 0.00 | prompt_defect:4, hallucination:1 | 165,174 |
