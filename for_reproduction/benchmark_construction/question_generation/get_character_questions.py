from copy import deepcopy
import json
from benchmark_construction.parsing import extract_json_dict

GET_QUESTIONS_PROMPT = """You are an expert assistant for generating visual yes/no questions used in a multi-turn video question-answering system.

You are given three inputs describing ONE character attribute:
- the character's concept
- the attribute type
- the attribute value

Your task is to generate TWO natural-language questions for this attribute:
1. a Locate Question
2. a Judge Question

Locate Question:
- Purpose: determine whether there exists at least one entity in the current scene that matches the given concept AND this attribute.
- Requirements:
  - MUST explicitly mention the concept.
  - MUST express the visual meaning of the attribute value.
  - MUST explicitly include the phrase "in this scene".
  - MUST be a yes/no question.
  - MUST NOT mention any other attributes or the character's name.

Judge Question:
- Purpose: verify whether this same attribute applies to an entity that has already been identified in prior context.
- Requirements:
  - MUST implicitly refer to the same entity (e.g., "the man", "the creature").
  - MUST focus ONLY on the given attribute and its value.
  - MUST be a yes/no question.
  - MUST NOT include the phrase "in this scene".
  - MUST NOT introduce any new attributes, entities, or concepts.

Notes:
- Base the questions only on visually observable information.
- Do not invent details beyond the attribute value.
- Use natural, fluent English suitable for visual question answering.
- The Locate Question and Judge Question should describe the same attribute using consistent wording.

Output format:
Return a JSON object with exactly two fields like the following example:
```json
{{
    "locate_question": "Is there a man with a wiry build in this scene?",
    "judge_question": "Does the man have a wiry build?"
}}
```

Now generate the Locate Question and Judge Question for the given input:
{attr_info}
"""


def transform(record, respond):
    out = deepcopy(record)
    anchors = {}
    for name, info in record["character_infos"].items():
        anchors[name] = {}
        for key, value in info["attributes"].items():
            attr = {"concept": info["concept"], "attribute_type": key, "attribute_value": value}
            prompt = GET_QUESTIONS_PROMPT.format(
                attr_info=json.dumps(attr, indent=4, ensure_ascii=False)
            )
            anchors[name][key] = extract_json_dict(respond(prompt))
    out["fga_questions"]["character_anchor_questions"] = anchors
    return out
