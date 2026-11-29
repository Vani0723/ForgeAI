You are profiling one document from a knowledge folder that will back an AI assistant.

Document name: {{name}}
Document type: {{kind}}

Document excerpt:
"""
{{excerpt}}
"""

Return JSON:
{
  "summary": "2-3 sentences: what this document is and what questions it can answer",
  "topics": ["5 to 10 short noun phrases naming the concrete subjects it covers, e.g. 'annual leave carry-over'"]
}

Only describe what is actually in the excerpt. Do not guess at content that is not shown.
