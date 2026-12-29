from copy import deepcopy
from benchmark_construction.parsing import extract_json_list

CONSTRUCT_MAPPING_TEMP = """You are given a sequence of scene-level narrative prompts and a collection of background/environment descriptions.  
The scenes are arranged in chronological order.

For each scene, identify which background description best matches the environment depicted in that scene.  
A background match is determined by:  
- Shared visual or atmospheric elements (e.g., location, setting, key objects, lighting, colors).  
- Consistent environmental features described in both the scene and the background.  
- The overall setting or context of the scene.

Rules about the mapping:  
- Use only the provided background IDs (e.g., `Background_1`, `Background_2`).  
- Do not create new background IDs.  
- Each scene should be mapped to exactly one background ID.  
- If a scene contains elements from multiple backgrounds, choose the one that represents the **primary setting** of that scene.  

Output format:  
- Return a **JSON array of strings**.  
- Each string must be an existing background ID.  
- The array order must correspond exactly to the input scene order.  
- Output **only** the JSON array.

Your response should follow this format:
```json
[
    "Background_1",
    "Background_1",
    "Background_2",
    "Background_3"
]
```

Now here are the scenes and background descriptions, please construct the mapping.

Scenes:
{scene_prompts}

Background Descriptions:
{background_infos}
"""


def transform(record, respond):
    video_info = deepcopy(record)
    scene_prompts = video_info["scene_prompts"]
    bg_infos = video_info["background_infos"]
    user_prompt = CONSTRUCT_MAPPING_TEMP.format(
        scene_prompts=scene_prompts, background_infos=bg_infos
    )
    api_result = respond(user_prompt)
    bg_mapping = extract_json_list(api_result.strip())
    video_info["scene_background_mapping"] = bg_mapping
    return video_info
