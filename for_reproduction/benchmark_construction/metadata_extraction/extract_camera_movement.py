from copy import deepcopy
from benchmark_construction.parsing import extract_json_list

EXTRACT_CAMERA_MOVEMENT_TEMP = """You are given a list of scene-level visual prompts, ordered chronologically.

Your task is to extract the dominant camera movement for each scene.

A camera movement is defined as:
- One primary movement type from the allowed set: static, pan, zoom, follow, aerial.
- Optionally, a simple modifier may be added when clearly supported by the text:
    - direction: left, right, up, down, in, out, forward, backward
    - target: a character or entity name (only for follow)

Extraction rules:
1. Each scene must have exactly one primary camera movement.
2. If the scene does not explicitly state or strongly imply camera movement, use "static".
3. Do not include multiple primary movements in a single scene.
4. Do not include stylistic descriptions such as handheld or cinematic.

Output format:
- Return the result as a JSON array of strings.
- The number and order of elements must exactly match the number and order of the input scenes.
- Each element should be a short phrase, such as: "static", "pan left", "zoom in", "follow Aria", or "aerial forward".

Your response could be like the following format:
```json
[
    "static",
    "pan right",
    "zoom in",
    "follow Leo",
    "aerial forward"
]
```

Now here is the list of scene-level prompts where you need to extract camera movements:
{scene_prompts}
"""


def transform(record, respond):
    video_info = deepcopy(record)
    scene_prompts = video_info["scene_prompts"]
    user_prompt = EXTRACT_CAMERA_MOVEMENT_TEMP.format(scene_prompts=scene_prompts)
    api_result = respond(user_prompt)
    camera_movements = extract_json_list(api_result.strip())
    video_info["camera_movements"] = camera_movements
    return video_info
