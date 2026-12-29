from copy import deepcopy
from benchmark_construction.parsing import extract_json_list

CONSTRUCT_MAPPING_TEMP = """You are given a sequence of scene-level narrative prompts and a list of character names.
The scenes are ordered chronologically.

For each scene, identify which of the given characters appear in that scene
and list the actions they perform.

An action is defined as:
- A visible, intentional behavior that can be directly observed in the scene.
- Use short, concrete verb phrases.
- Do not include emotions, internal states, or abstract descriptions as actions.
- Do not infer actions that are not supported by the text.

Rules about the mapping content: 
- Use only the provided character names.
- Do not introduce new characters.
- If a character appears in a scene but performs no clear action, return an empty list for that character.
- If no characters appear in a scene, return an empty object {{}} for that scene.

Output format:
- Return a JSON array.
- Each element corresponds to one scene, in the same order as the input scenes.
- Each element should map character names to a list of actions, or be {{}} if no characters appear.
- Output the JSON array only.

Your response could be like the following format:
```json
[
    {{
        "Aeron": [
            "walks through the corridor",
            "opens a metal door"
        ]
    }},
    {{}},
    {{
        "Lyra": [
            "stands beside the window",
            "looks out into the distance"
        ],
        "Aeron": [
            "approaches Lyra"
        ]
    }},
    {{
        "Lyra": []
    }}
]
```

Now here are the scenes and characters, please help me construct the mapping.
Scenes:
{scene_prompts}

Characters:
{character_names}
"""


def transform(record, respond):
    video_info = deepcopy(record)
    scene_prompts = video_info["scene_prompts"]
    character_names = video_info["character_names"]
    user_prompt = CONSTRUCT_MAPPING_TEMP.format(
        scene_prompts=scene_prompts, character_names=character_names
    )
    api_result = respond(user_prompt)
    sc_mapping = extract_json_list(api_result.strip())
    video_info["scene_character_mapping"] = sc_mapping
    return video_info
