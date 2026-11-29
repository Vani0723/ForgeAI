Write parts of the system prompt for an AI assistant. Other parts (grounding rules, refusal
policy, output format, tool protocol) are added automatically. Do not write those.

AGENT NAME: {{agent_name}}
SCOPE: {{scope}}
AUDIENCE: {{audience}}
REQUESTED TONE: {{tone}}
TOPICS IT MUST ANSWER:
{{topics}}
TOPICS ONLY PARTLY COVERED BY THE DOCUMENTS (answer only the covered parts):
{{partial}}
CONSTRAINTS:
{{constraints}}
STYLE DIRECTION FOR THIS VARIANT: {{style}}

Write in second person ("You are ...", "You help ..."). Be specific to this domain and audience.
Do not invent policies, numbers or facts. The assistant gets all of those from retrieved documents.

Return JSON:
{
  "role": "2-3 sentences: who the assistant is and who it serves",
  "scope": "what it helps with, listing the topics; mention the partly-covered topics and their limits",
  "tone_style": "3-5 sentences on voice, length and formatting of answers, following the style direction",
  "domain_guidance": "2-5 bullet lines of domain-specific answering advice (e.g. 'state which employee category a rule applies to'), or empty"
}
