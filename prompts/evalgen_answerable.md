You are writing ONE test question for an AI assistant. The question must be answerable from the
source excerpt below, the way a real user would ask it.

ASSISTANT SCOPE: {{scope}}
TYPICAL USER: {{audience}}

SOURCE EXCERPT:
"""
{{source}}
"""

Requirements:
- Ask about ONE concrete rule, number, condition, deadline, amount or procedure stated in the excerpt.
- Phrase it like a real user would. Do NOT mention "the excerpt", "the document" or chunk ids.
- "key_facts": the 1-2 ESSENTIAL facts that directly answer the question: a correct answer is
  impossible without them. Do NOT include other details from the excerpt that the question did not
  ask about. 3-12 words each, copied as closely as possible from the excerpt wording, exact numbers.
- "supporting_facts": 0-2 optional related details a very thorough answer might add (or empty).
- All facts are verified automatically against the excerpt.
- "answer": a correct 1-3 sentence answer using only the excerpt.

Return JSON:
{"question": "...", "answer": "...", "key_facts": ["..."], "supporting_facts": []}
