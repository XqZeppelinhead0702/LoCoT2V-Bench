from copy import deepcopy

CONTROL_SUFFIX = ""  # Published metadata omits the inference instruction.

SCENE_EXISTENCE_TEMP = "Does the video contain a scene where {scene_summary}?"

CHARACTER_ACTION_TEMP = (
    'Does the {character_concept} perform the action "{character_action}" in this scene?'
)

BACKGROUND_EXISTENCE_TEMP = "Is the background of this scene a/an {background_type}?"

BACKGROUND_CONFORMITY_TEMP = 'Does the background of this scene contain "{visual_anchor}"?'

CAMERA_MOVEMENT_TEMP = "Does the camera movement in this scene {camera_movement}?"


def transform(record):
    video_info = deepcopy(record)
    scene_infos = video_info["scene_infos"]
    character_infos = video_info["character_infos"]
    background_infos = video_info["background_infos"]
    fga_questions = {"character_anchor_questions": {}, "scene_questions": []}
    for scene_info in scene_infos:
        scene_summary = scene_info["summary"]
        sc_mapping = scene_info["character_mapping"]
        bg_mapping = scene_info["background_mapping"]
        camera_movement = scene_info["camera_movement"]
        scene_bg = background_infos[bg_mapping]
        summary_text = scene_summary.lower()
        summary_text = summary_text[:-1] if summary_text.endswith(".") else summary_text
        scene_existence_q = SCENE_EXISTENCE_TEMP.format(scene_summary=summary_text) + CONTROL_SUFFIX
        character_actions_qs = {}
        for (character_name, character_actions) in sc_mapping.items():
            character_concept = character_infos[character_name]["concept"]
            actions_qs = []
            for character_action in character_actions:
                actions_qs.append(
                    CHARACTER_ACTION_TEMP.format(
                        character_concept=character_concept, character_action=character_action
                    )
                    + CONTROL_SUFFIX
                )
            if len(actions_qs) == 0:
                continue
            character_actions_qs[character_name] = actions_qs
        bg_type_q = (
            BACKGROUND_EXISTENCE_TEMP.format(background_type=scene_bg["type"]) + CONTROL_SUFFIX
        )
        vs_anchors = scene_bg["visual_anchors"]
        bg_anchors_qs = []
        for vs_anchor in vs_anchors:
            bg_anchors_qs.append(
                BACKGROUND_CONFORMITY_TEMP.format(visual_anchor=vs_anchor) + CONTROL_SUFFIX
            )
        camera_movement_q = (
            CAMERA_MOVEMENT_TEMP.format(camera_movement=camera_movement) + CONTROL_SUFFIX
        )
        fga_questions["scene_questions"].append(
            {
                "scene_existence": scene_existence_q,
                "character_action": character_actions_qs,
                "background_type": bg_type_q,
                "background_conformity": bg_anchors_qs,
                "camera_movement": camera_movement_q,
            }
        )
    video_info["fga_questions"] = fga_questions
    return video_info
