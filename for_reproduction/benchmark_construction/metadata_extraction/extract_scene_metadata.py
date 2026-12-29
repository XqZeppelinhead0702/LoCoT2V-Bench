from copy import deepcopy
from benchmark_construction.parsing import extract_json_list

EXTRACT_METADATA_PROMPT = """You are an expert system for structured video scene understanding.

Given a narrative video description, extract structured information as a JSON array. Follow these rules:

CRITICAL RULES:
- DO NOT use any personal names, character names, or proper nouns referring to people.
- DO NOT assume the viewer knows who a named character is.
- Replace all named characters with visual, descriptive references only like "a woman with short silver hair" or "a black cat wearing a cute scarf".
- Scene descriptions and entities MUST be fully understandable without any names or prior story context.

1. **Scene Segmentation**
- Segment the description into a small number of atomic but meaningful scenes.
- Each scene should represent a continuous visual situation.
- Split scenes only when there is a clear change in location, environment, or main narrative focus.
- Do NOT split scenes for minor actions or brief transitions.
- Aim for clarity with as few scenes as necessary.

2. **Scene Information**
For each scene, extract:
- `scene_description`: A concise, name-free description of what is visually happening in the scene.
- `entities`: All visually present entities in the scene.
- `setting`: The surrounding setting and key environmental elements.
- `interactions`: Interactions between entities and/or between entities and the environment.
- `camera_movement`: a short phrase describing the camera movement in the scene (e.g., "static", "pan", "tracking", "zoom"). If there is no significant movement, use "static".

3. **Entity Information**
For each entity, extract:
- `entity_id`: a global identifier (e.g., "entity_1"). If the same entity appears in multiple scenes, reuse the same ID.
- `concept`: the general type of the entity (e.g., woman, man, pilot, spaceship, planet).
- `appearance`: visual or physical traits only; do NOT include names.
- `clothing`: clothing or wearable elements, if any; otherwise an empty string ("").
- `action`: a list of short verb phrases describing what the entity does in this scene.

4. **Setting**
For the scene setting, provide:
- `description`: concise, visual description of the surroundings.
- `elements`: list of key visual or environmental elements present in the scene.

5. **Interactions**
- Describe how entities interact with each other or with the environment, in short, clear, and visual terms.

6. **Style and Output Rules**
- Use concise, factual, vision-grounded language.
- Avoid metaphorical, emotional, or literary expressions.
- Do NOT include any names or identity-based references.
- Output ONLY a valid JSON array matching the following format:
```json
[
    {{
        "scene_description": "description about the scene",
        "entities": [
            {{
                "entity_id": "global id of an entity such as \"entity_1\"",
                "concept": "a word or phrase that describes what this entity is",
                "appearance": "description text about the appearance, could be empty if not mentioned",
                "clothing": "description text about the wearing, could be empty if not mentioned",
                "action": ["action1", "action2"]
            }}
        ],
        "setting": {{
            "description": "description about the surroundings",
            "elements": ["key elements"]
        }},
        "interactions": [
            "how entities interact with each other or the environment"
        ],
        "camera_movement": "state of the camera such as static, pan, tracking..."
    }}
]
```
Here is the video description:
{prompt_text}
"""


def transform(record, respond):
    video_info = deepcopy(record)
    user_prompt = EXTRACT_METADATA_PROMPT.format(prompt_text=video_info["prompt"])
    api_result = respond(user_prompt)
    scene_metadata = extract_json_list(api_result)
    video_info["scene_metadata"] = scene_metadata
    return video_info
