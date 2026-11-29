Two assistants answered the same question. Decide which answer states MORE of the expected key
facts correctly while inventing LESS. Ignore style, tone, length and formatting entirely.
If they are equally good or equally bad, answer "tie".

QUESTION: {{question}}

EXPECTED KEY FACTS:
{{facts}}

ANSWER A:
"""
{{answer_a}}
"""

ANSWER B:
"""
{{answer_b}}
"""

Return JSON: {"winner": "A" | "B" | "tie", "reason": "one sentence"}
