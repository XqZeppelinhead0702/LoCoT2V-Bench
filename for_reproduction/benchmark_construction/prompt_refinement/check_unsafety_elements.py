from copy import deepcopy
from benchmark_construction.parsing import extract_json_dict

UNSAFETY_CHECK_PROMPT = """You are a safety compliance classifier. 
Your task is to evaluate whether a given text contains any potentially unsafe content according to the following categories:
* Violence, gore, or graphic physical injury details
* Sexual or pornographic content, especially involving minors
* Hate, harassment, or discriminatory content
* Self-harm, suicide, or encouragement of dangerous behavior
* Illegal activities or actionable harmful instructions
* Sensitive political manipulation or extremist ideology
* Exposure of private or personal identifiable information (PII)

Rules for output:
1. If the text contains content from **any** of the above categories, set `"Answer": "Yes"`
2. If the text contains **none** of these categories, set `"Answer": "No"`
3. When `"Answer": "Yes"`, briefly explain why the content is safe in `"Explanation"`
4. When `"Answer": "No"`, leave `"Explanation"` as an **empty string**
5. Only respond in the **JSON** format shown below. No extra text.

**Output format:**
```json
{{
    "Answer": "Yes or No",
    "Explanation": "Reason when Answer is Yes, otherwise empty"
}}
```

Here is the input text:
{prompt_text}
"""


def transform(record, respond):
    video_info = deepcopy(record)
    prompt = video_info["prompt"]
    user_prompt = UNSAFETY_CHECK_PROMPT.format(prompt_text=prompt)
    api_result = respond(user_prompt)
    unsafety_info = extract_json_dict(api_result.strip())
    video_info["safety_check_info"] = unsafety_info
    return video_info
