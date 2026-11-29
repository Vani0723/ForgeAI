Write ONE realistic user question that needs a calculation using numbers stated in the excerpt
(for example a total, a quantity times a price, a pro-rata amount or a percentage).

ASSISTANT SCOPE: {{scope}}

SOURCE EXCERPT:
"""
{{source}}
"""

Requirements:
- The user may supply one extra number themselves (e.g. a quantity or number of days).
- "expression": the exact arithmetic that produces the answer, using only + - * / ( ) and numbers,
  e.g. "12 * 45.50". It is evaluated automatically to produce the expected answer.
- "explanation": a short description of the calculation in words.

Return JSON: {"question": "...", "expression": "...", "explanation": "..."}
