Write ONE realistic user question whose complete answer needs information from BOTH sources below.
For example: combine a rule from one with a condition, amount or exception from the other.

ASSISTANT SCOPE: {{scope}}

SOURCE A:
"""
{{source_a}}
"""

SOURCE B:
"""
{{source_b}}
"""

Requirements:
- The question must sound natural and must not mention "source A/B" or document names.
- "key_facts": exactly 2 ESSENTIAL facts, one from A and one from B, that directly answer what the
  question asks. Do not add background details the question did not ask about. Copy wording closely,
  exact numbers. Facts are verified automatically against the sources.
- "supporting_facts": 0-2 optional related details (or empty).
- "answer": a correct 2-4 sentence answer using only the two sources.

Return JSON:
{"question": "...", "answer": "...", "key_facts": ["...", "..."], "supporting_facts": []}
