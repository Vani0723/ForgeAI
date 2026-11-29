Decide whether the document excerpts below contain enough information for an assistant to answer
questions about this topic WITHOUT using outside knowledge.

TOPIC: {{topic}}
WHAT USERS WILL ASK: {{description}}

EXCERPTS (the best matches found in the documents):
"""
{{excerpts}}
"""

Verdicts:
- "supported": the excerpts state the concrete rules/facts/numbers needed to answer typical questions on this topic.
- "partial": some aspects are covered, others are clearly missing.
- "unsupported": the excerpts do not really address this topic (merely mentioning a related word does not count).

Evidence must be copied VERBATIM from the excerpts (exact words, 5-30 words each). Your quotes will be
checked automatically against the text; quotes that do not appear in the excerpts are discarded.
If nothing relevant exists, return an empty list and verdict "unsupported".

Return JSON:
{"verdict": "supported" | "partial" | "unsupported", "evidence_quotes": ["..."], "missing": "what is not covered, or empty"}
