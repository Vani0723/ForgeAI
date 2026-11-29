A tool selector decided NOT to attach a tool, but the requester's brief contains wording that
suggests the tool is needed. Decide carefully.

TOOL: {{tool}}: {{description}}
USE WHEN: {{when}}

REQUESTER'S BRIEF:
"""
{{brief}}
"""

SIGNAL FOUND IN THE BRIEF: "{{signal}}"

TOPICS THE ASSISTANT WILL REFUSE (the documents do not cover them, or they are out of scope):
{{refused}}
A tool that would only be needed for these refused topics must NOT be attached.

Question: to fulfil what the requester explicitly asked for, will the assistant need this tool to answer
some questions correctly (for example, exact arithmetic for totals or discounts, or a lookup over a table)?
Answer "yes" only if the brief itself asks for the capability. A word that merely appears in passing does not count.

Return JSON: {"needed": true | false, "reason": "one sentence"}
