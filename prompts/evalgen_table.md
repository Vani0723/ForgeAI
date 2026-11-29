Write one natural question a user would ask about this record from the table "{{file}}".

RECORD:
{{row}}

The question must:
- identify the record by its {{key_col}} = "{{key_val}}" (include that value exactly), and
- ask for the value of the field "{{target_col}}" (in natural words, not necessarily the column name).
Do not include the answer in the question.

Return JSON: {"question": "..."}
