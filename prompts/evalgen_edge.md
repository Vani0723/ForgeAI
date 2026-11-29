Rewrite a test question into a harder EDGE-CASE version. The correct answer must stay the same.

ORIGINAL QUESTION: {{question}}
CORRECT ANSWER: {{answer}}

Kind of rewrite: {{kind}}
- "ambiguous": make it vague or underspecified the way a hurried user writes. Leave out the precise
  term, use a pronoun or a casual word, or blur which case is meant (e.g. "what's the deal with
  time off if I'm new?"). A good assistant should either answer the most likely meaning or ask for clarification.
- "paraphrase": completely different wording, informal register, maybe one typo or abbreviation.
  Use different key words from the original (synonyms) while asking exactly the same thing.

Return JSON: {"question": "...", "kind": "{{kind}}"}
