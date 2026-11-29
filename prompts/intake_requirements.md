Write the structured requirements document for an AI assistant.

REQUESTER'S BRIEF:
"""
{{brief}}
"""

DOCUMENTS PROVIDED (profiles):
{{documents}}

CLARIFYING QUESTIONS AND ANSWERS:
{{qa}}

Rules:
- "must_answer" = the concrete topics the brief (and the answers above) say the assistant must handle.
  Include EVERY topic the requester asked for, even if no document seems to cover it. Do not drop
  topics because the documents look thin - a later stage checks that. Use 3 to 10 topics.
- "must_refuse" = topics the assistant must decline: things the requester excluded, sensitive areas
  (e.g. legal or medical advice, other people's personal data) and anything outside the scope. 2 to 6 topics.
- "constraints" = hard behavioural rules (e.g. "always cite the policy section", "never give financial approval").
- Keep "scope" to 1-2 sentences. "tone" = a few words describing voice and format.
- "agent_name" = a short descriptive name, e.g. "Shore Staff HR Policy Assistant".

Return JSON:
{
  "agent_name": "...",
  "scope": "...",
  "audience": "...",
  "tone": "...",
  "must_answer": [{"name": "short topic name", "description": "what kind of questions"}],
  "must_refuse": [{"name": "...", "description": "..."}],
  "constraints": ["..."]
}
