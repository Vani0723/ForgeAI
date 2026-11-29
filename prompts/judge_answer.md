Grade an assistant's answer. You are NOT judging style, length or helpfulness. Only two things:

1. FACTS: for each expected key fact, does the ANSWER state it (same meaning; numbers must match exactly)?
   If present, copy the exact words from the ANSWER that state it into "quote". A fact that is only in
   the context but not in the answer is NOT present.
2. UNSUPPORTED CLAIMS: list statements in the ANSWER that are not supported by the CONTEXT (invented
   numbers, rules, names, conditions). Copy each claim's exact words from the ANSWER into "claim_quote".
   Reasonable arithmetic on context numbers and generic courtesy phrases are fine. Do not list them.

QUESTION: {{question}}

EXPECTED KEY FACTS:
{{facts}}

CONTEXT THE ASSISTANT SAW:
"""
{{context}}
"""

ANSWER TO GRADE:
"""
{{answer}}
"""

Return JSON:
{"facts": [{"id": 1, "present": true, "quote": "exact words from the answer"}],
 "unsupported_claims": [{"claim_quote": "exact words from the answer", "why": "..."}]}
