from copy import deepcopy
from benchmark_construction.parsing import extract_json_list

EXTRACT_NAME_PROMPT = """You are an information extraction assistant.
Your task is to identify **all unique character names** that appear in the provided English narrative text.
A "character name" refers to a person (human or humanoid entity) mentioned in the story.

## Instructions ##
1. A character name refers to a specific person mentioned in the text.
2. If a name includes a title or honorific (e.g., "Commander Aria Lorne", "Dr. Kael Varen"), please extract these title with the real name together like "Dr. West" and "Commander Aston Lee".
3. Include middle or last names **only if explicitly written** in the narrative.
4. If a character is referred to by multiple variations (e.g., "Aria Lorne" and "Aria"), extract **only the most complete version**.
5. Do not invent or infer names that are not clearly given.
6. Include each name once, even if the character appears multiple times.

## Output format ##
Provide the final answer as a list in the following form without any explanation or commentary.:
```json
["Name1", "Name2", "Name3"]
```

## User Prompt ##
Extract all unique character names from the following text and return the result in the required list format:
{prompt_text}
"""


def transform(record, respond):
    video_info = deepcopy(record)
    prompt = video_info["prompt"]
    user_prompt = EXTRACT_NAME_PROMPT.format(prompt_text=prompt)
    api_result = respond(user_prompt)
    char_list = extract_json_list(api_result.strip())
    video_info["character_names"] = char_list
    return video_info
