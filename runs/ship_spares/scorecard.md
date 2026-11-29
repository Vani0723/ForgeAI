## 5. Per-iteration scorecard

| Iter | Agent v | Decision | Pass | Overall | Dev | Holdout | Fact recall | Grounded | Refusal acc. | Wrong-refusal | Failures by type | Tokens (cum.) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | baseline | 19/25 | 76% | 82% | 62% | 0.78 | 1.00 | 1.00 | 0.00 | prompt_defect:6 | 101,188 |
| 1 | 2 | reverted | 16/25 | 64% | 65% | 62% | 0.70 | 1.00 | 1.00 | 0.00 | prompt_defect:9 | 148,266 |
| 2 | 2 | reverted | 17/25 | 68% | 71% | 62% | 0.68 | 1.00 | 1.00 | 0.00 | prompt_defect:8 | 191,734 |
