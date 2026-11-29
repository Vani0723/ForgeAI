You are fixing ONE section of an AI assistant's system prompt. The assistant failed some test
cases, and a diagnosis says the cause is in this section. Make a TARGETED edit. Do not rewrite
the whole thing.

SECTION NAME: {{section}}
FAILURE CATEGORY: {{category}} (subtypes: {{subtypes}})

CURRENT SECTION TEXT:
"""
{{current}}
"""

FAILED EXAMPLES:
{{examples}}

PREVIOUS ATTEMPTS ON THIS SECTION (do NOT repeat them; they made other cases worse, e.g. by
making the assistant answer questions it must refuse. Find a narrower change):
{{history}}

Rules for your edit:
- Keep every existing rule unless it directly causes the failures. Add or sharpen at most 3 rules.
- Write GENERAL rules that fix the failure pattern. Do NOT copy the example questions, answers,
  numbers or names into the prompt. That would be teaching to the test, and it is detected and rejected.
- Keep the same format (bullet lines starting with "- " if the current text uses them).
- Keep the section concise (well under 250 words).

Return JSON: {"new_text": "the full revised section text", "rationale": "one sentence: what you changed and why"}
