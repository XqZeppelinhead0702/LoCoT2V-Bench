from copy import deepcopy

PURIFICATION_PROMPT = """You are a text transformation system specialized in **prompt purification** for video descriptions.

Your task is to convert a given narrative-style video prompt into a **purified descriptive text** that preserves only the **core visual and narrative information**.

## Purification Rules ##
1. **De-rhetorization**
   * Remove poetic language, emotional exaggeration, metaphors, and stylistic embellishments.
   * Keep only factual, observable elements such as actions, environments, objects, and basic mood.
   * Use neutral, objective, and concise language.

2. **De-characterization**
   * Remove all character names and identity labels.
   * Retain physical appearance, clothing, approximate age, and roles only when they are visually relevant.
   * Do not invent new identities or replace names with titles.

3. **Content Preservation**
   * Maintain the original sequence of events and causal relationships.
   * Do not add, omit, or reinterpret actions or scenes.
   * Do not summarize excessively; keep all essential scene-level information.

4. **Output Style Constraints**
   * Output **one single, complete paragraph**.
   * Write in **clear, plain English**.
   * Use third-person descriptive narration only.
   * Do **not** include explanations, bullet points, headings, or commentary.

## Output Requirement ##
Return only the purified result. No preface, no analysis, no formatting — just return the final transformed paragraph.

## Input ##
The following text is the video prompt that must be purified. Transform it according to the rules below:

{prompt_text}
"""


def transform(record, respond):
    video_info = deepcopy(record)
    prompt = video_info["prompt"]
    user_prompt = PURIFICATION_PROMPT.format(prompt_text=prompt)
    api_result = respond(user_prompt)
    video_info["purified_prompt"] = api_result.strip()
    return video_info
