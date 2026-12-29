from copy import deepcopy
import ast
import re

SPLIT_SCENES_PROMPT = """You are an expert in cinematic scene segmentation and multi-prompt video generation. 
Your task is to split a long descriptive text into a sequence of video-generation-friendly prompts. 
You must strictly follow all rules listed below. Do not violate or reinterpret any rule.

Rules you must follow:
1. Segment the text only when there is a clear physical scene change. Do not split within the same physical space unless absolutely necessary.
2. Each segment should focus on one primary action, while allowing one or two closely related sub-actions. Do not over-atomize the narrative.
3. Keep the total number of segments less than 20. Merge action blocks when needed to meet this limit.
4. Preserve all character, object, and environmental attributes exactly as described. Do not add, remove, or alter any visual detail.
5. Do not paraphrase or replace key terminology. Any important descriptive phrase must remain exactly as written in the original text.
6. Abstract emotions must be converted into visible, external cues such as facial expressions or body language. Do not keep non-visual emotional abstractions.

Your output must:
- Fully adhere to the six rules above.
- Preserve all important visual information from the original text.
- Present the final segmentation only in the required return format.
- Contain no commentary, explanation, or additional text beyond the output list.

Return format (required — do not alter):
<list>["prompt1", "prompt2", ..., "..."]</list>

Split the following text into a list of scene-level prompts based on the rules. Then output the list in the required format:
{prompt_text}
"""


def extract_prompt_list(text):
    match = re.search(r"<list>(.*?)</list>", text, re.DOTALL)
    if not match:
        raise ValueError("No <list>...</list> content found.")

    list_str = match.group(1).strip()

    try:
        result = ast.literal_eval(list_str)
    except Exception as e:
        raise ValueError(f"Failed to parse list content: {e}")

    return result


def transform(record, respond):
    video_info = deepcopy(record)
    prompt = video_info["prompt"]
    user_prompt = SPLIT_SCENES_PROMPT.format(prompt_text=prompt)
    api_result = respond(user_prompt)
    scene_prompts = extract_prompt_list(api_result)
    video_info["scene_prompts"] = scene_prompts
    return video_info
