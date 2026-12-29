from copy import deepcopy
from benchmark_construction.parsing import extract_json_dict

GET_QUESTION_TEMP = """You are an evaluation-question generator for video understanding tasks. Your role is to convert *expectation-based analytical descriptions* of a hypothetical video into **binary (Yes/No) VQA questions** that can be used to evaluate a generated video.

You are **not** evaluating an existing video. You are generating **verification questions** that check whether a produced video meets the expected qualities.

## Task Description ##
You will be given **expectation content** organized under six analytical dimensions:

1. Emotional Response
2. Narrative Flow
3. Character Development
4. Visual Style
5. Themes Expression
6. Overall Impression

Your task is to **extract key expectations from each dimension** and convert them into **binary Yes/No questions** suitable for Video Question Answering (VQA).
All questions must be answerable with **Yes or No only**.

## General Rules for Question Generation ##
* Use **clear, direct, and objective wording**.
* Avoid all expressions of uncertainty, including words such as *can, may, might, could*.
* Avoid all negative expressions, including *no, not, rather than, instead of*.
* Frame questions as **requirements or observable facts** using forms like:
  * "Does the video …"
  * "Is the video …"
  * "Is there …"
* Each analytical dimension must contain **at least one question**.

## Special Rules for Character Development ##

Character Development requires **explicit handling of individual characters**.

### Structure Requirements ###
* The value of `"Character Development"` must be a **dictionary**, not a list.
* Each key represents a **unique character identifier**, such as:
  * `"woman_1"`, `"woman_2"`, `"man_1"`, `"child_1"`, etc.
* Each key maps to a **list of questions** about that character.

### Existence First Rule ###
* The **first question for every character must confirm the character’s existence** in the video.
* This question must be concrete and visually grounded.
* Example:
  * "Is there a woman with short silver hair piloting a spacecraft in the video?"

### Character Portrayal Questions ###

* All following questions for that character should focus on:
  * Role
  * Behavior
  * Function in the scene
  * Symbolic or narrative presence
* These questions must still be binary and observable.

### Output Format ###

Return the result **only** in the following JSON structure, with no additional explanations or text:

```json
{{
    "Emotional Response": ["question1", "question2"],
    "Narrative Flow": ["question1", "question2"],
    "Character Development": {{
        "character_id_1": [
            "existence question",
            "character portrayal question",
            "character portrayal question"
        ],
        "character_id_2": [
            "existence question",
            "character portrayal question"
        ]
    }},
    "Visual Style": ["question1", "question2"],
    "Themes Expression": ["question1", "question2"],
    "Overall Impression": ["question1", "question2"]
}}
```

Now here is the expectation content where you need to extract questions:
{herd_expectations}
"""


def transform(record, respond):
    video_info = deepcopy(record)
    herd_expectations = video_info["herd_expectations"]
    user_prompt = GET_QUESTION_TEMP.format(herd_expectations=herd_expectations)
    api_result = respond(user_prompt)
    json_data = extract_json_dict(api_result.strip())
    video_info["herd_questions"] = json_data
    return video_info
