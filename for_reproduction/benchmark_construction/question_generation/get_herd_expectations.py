from copy import deepcopy
from benchmark_construction.parsing import extract_json_dict

GET_EVALUATION_TEMP = """You will receive a text description of a video concept. Based on that description, imagine a video being created from it, and provide *human-perspective expectations* for how the video **should ideally perform across six analytical dimensions**.
You are not evaluating an existing video; instead, you are inferring what viewers would reasonably expect if the described concept were produced as a video.

Below are the six dimensions with concise definitions:
1. **Emotional Response** – The expected emotions or feelings the video would aim to evoke in viewers.
2. **Narrative Flow** – The anticipated structure and pacing of the storytelling, including how smoothly events progress.
3. **Character Development** – Expectations about how characters or key subjects should be portrayed and how their roles or arcs might evolve.
4. **Visual Style** – The likely visual atmosphere, including color palette, cinematography, composition, and stylistic choices. But do not include any requirement for the resolution such HD, 4K or 8K.
5. **Themes Expression** – The core ideas, messages, or commentary the video is expected to convey.
6. **Overall Impression** – The general expected impact, value, or appeal of the hypothetical video, including who might enjoy it.

**Output Requirements:**
* Base all expectations strictly on the given description.
* Write concise but insightful expectations for each dimension.
* Avoid negative expressions such as "no", "not", "rather than", "instead of".
* Avoid uncertain expressions such as "maybe", "can be", "might have". Words for requirement like "should", "need to", "be expected to" are recommended.
* Return your answer **only in the following JSON structure** without any other content:

```json
{{ 
    "Emotional Response": "...",
    "Narrative Flow": "...",
    "Character Development": "...",
    "Visual Style": "...",
    "Themes Expression": "...",
    "Overall Impression": "..."
}}
```

Now here is the description text about a video "{description_text}". 
Please give me the multi-dimensional expectations information mentioned above.
"""


def transform(record, respond):
    video_info = deepcopy(record)
    purified_prompt = video_info["purified_prompt"]
    user_prompt = GET_EVALUATION_TEMP.format(description_text=purified_prompt)
    api_result = respond(user_prompt)
    herd_result = extract_json_dict(api_result)
    video_info["herd_expectations"] = herd_result
    return video_info
