Choose which tools an AI assistant needs. Attaching an unnecessary tool is a DEFECT
(e.g. a weather tool on an HR policy assistant). Attach a tool only if the brief clearly requires
what it does. When in doubt, do not attach.

BRIEF:
"""
{{brief}}
"""
SCOPE: {{scope}}
MUST-ANSWER TOPICS:
{{topics}}
CONSTRAINTS:
{{constraints}}
TABULAR FILES IN THE KNOWLEDGE FOLDER: {{tabular}}

TOOL REGISTRY:
{{registry}}

For EVERY tool in the registry return a decision. For attached tools, "evidence_quote" must be a
short phrase copied VERBATIM from the brief, topics or constraints above that shows the need
(it is checked automatically). For tools you do not attach, leave "evidence_quote" empty.

Return JSON:
{"tools": [{"name": "<tool name>", "attach": true | false, "reason": "one sentence", "evidence_quote": "..."}]}
