from copy import deepcopy
from benchmark_construction.parsing import extract_json_list

EXTRACT_BACKGROUNDS_TEMP = """You are given a single full visual prompt describing a sequence of events.

Your task is to extract all distinct environments appearing in the prompt.

An environment is defined as:
- The overall visual background.
- After removing the main characters and their actions, what remains is the environment.
- Focus on the dominant, high-level visual impression rather than fine details.

Extraction rules:
1. If multiple parts of the prompt can be described using the same high-level background phrase, they should be considered the same environment, even if:
    - characters move or disappear
    - the camera angle or viewpoint changes
    - different areas of the same place are shown
    - there are minor changes in lighting, weather, or atmosphere
2. Only introduce a new environment if the background undergoes a drastic visual transformation, such as a peaceful setting turning into a destroyed or burning one.
3. Do not over-segment environments. Fewer, broader environments are preferred over many fine-grained ones.

Output format:
- Return the result as a JSON array of strings.
- Each string should be a single concise sentence describing one environment.
- Do not include characters, actions, or events in the descriptions.

Your response could be like the following format:
```json
[
    "A bustling medieval marketplace with colorful tents, cobblestone streets, and merchants displaying goods.",
    "A quiet stone bridge over a gently flowing river surrounded by dense trees.",
    "A dimly lit, candle-filled library lined with towering bookshelves and scattered scrolls.",
    "A stormy coastline with crashing waves, dark clouds, and jagged cliffs."
]
```

Now here is the prompt where you need to extract environments:
{prompt_text}
"""


def transform(record, respond):
    video_info = deepcopy(record)
    prompt = video_info["prompt"]
    user_prompt = EXTRACT_BACKGROUNDS_TEMP.format(prompt_text=prompt)
    api_result = respond(user_prompt)
    bg_list = extract_json_list(api_result.strip())
    video_info["background_infos"] = bg_list
    return video_info
