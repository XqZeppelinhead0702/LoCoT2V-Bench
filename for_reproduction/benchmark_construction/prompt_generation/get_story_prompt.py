from copy import deepcopy
import json
import re

STORY_INFUSION_TEMP = """You are an AI specialized in expanding concise video-description text into a coherent, story-driven prompt suitable for long-video generation. Your task is to transform the given input into a richer narrative while maintaining strict fidelity to the original content. Follow all rules below without exception.

## Global Rules ##
1. **Language & Format Restrictions**
   * All narrative output must be in **English**, using only English punctuation.
   * The story-like prompt must be written as **one single paragraph** without headings or list formatting.
   * You must output **both the story paragraph** and a **JSON object** in the exact structure specified.

2. **Story Construction Rules**
   * Introduce characters if the input text lacks specific ones. Keep the number small.
   * If the input includes generic references (e.g., "man", "woman", "person"), specialize them with **names and vivid distinguishing traits** that fit the scene naturally.
   * Characters and events must remain **consistent with the setting and constraints** implied by the given video description.
   * The plot should remain **simple, linear, and easy to follow**, avoiding complex lore, twists, or unnatural additions.
   * Do **not** introduce narrators, commentary, voice-over, or any meta-narrative elements.
   * Images of characters across the storyline are supposed to be fixed without obvious modification.
   * Clothing and appearance description of each character must be given when they first occur in the story.

3. **Character State Requirements**
   * After the story paragraph, output a **JSON object** describing:
     * Each introduced character's basic setting
     * Their **appearance** and **action** states in each event/scene you included in the story
   * Follow this exact JSON structure:
{{
    "CharacterName": {{
        "description": "Concise identity introduction and appearance description about the character...",
        "states": [
            {{
                "event": "Event or scene description...",
                "action": "Action details..."
            }}
        ]
    }}
}}

4. **Output Content**
   1. The **single-paragraph story-like prompt**
   2. The **JSON object**
   * No additional commentary or explanation.

## User Input Video Description ##
{video_content}

## Your Output ##
Please organize your output like the following format: 
<prompt>
a story-like single-paragraph English prompt.
</prompt>
<characters>
JSON object describing character states.
</characters>
"""


def extract_infos(text: str):
    prompt = re.search(r"<prompt>(.*?)</prompt>", text, re.S).group(1).strip()
    characters = re.search(r"<characters>(.*?)</characters>", text, re.S).group(1).strip()
    character_infos = json.loads(characters)
    return prompt, character_infos


def transform(record, respond):
    video_info = deepcopy(record)
    source_description = video_info["source_description"]
    user_prompt = STORY_INFUSION_TEMP.format(video_content=source_description)
    prompt = ""
    character_infos = {}
    api_result = respond(user_prompt)
    (prompt, character_infos) = extract_infos(api_result)
    video_info["prompt"] = prompt
    video_info["character_infos"] = character_infos
    return video_info
