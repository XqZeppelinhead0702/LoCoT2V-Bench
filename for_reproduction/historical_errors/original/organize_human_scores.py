"""
{
    "model": {
        "sample_id": {
            "perceptual_quality": ...
            "overall alignment": ...,
            "fine_grained_alignment": ...,
            "character_consistency": ...,
            "background_consistency": ...,
            "style_consistency": ...,
            "dynamic_quality": ...,
            "herd": {
                "Emotional Response": ...,
                "Narrative Flow": ...,
                "Character Development": ...,
                "Visual Style": ...,
                "Themes Expression": ...,
                "Overall Impression": ...
                "HERD Score": ...
            }
        }
    }    
}
"""

import os
import json

method_names = [
    "causvid", "ditctrl", "fifo_diffusion", "freelong", "freenoise", "longlive", "longsana",
    "mevg", "skyreels_v2", "storyadapter_wan22", "vgot", "vlogger"
]

# ann_num = 2
ann_num = 3

ann1_path = "results/annotations_1.json"
ann2_path = "results/annotations_2.json"
ann3_path = "results/annotations_3.json"
tgt_path = "human_scores.json"


def get_character_consistency(ann_sample):
    cc_score = 0.0
    cc_num = 0
    for k, v in ann_sample["temporal_quality"].items():
        if k.startswith('character'):
            cc_score += v
            cc_num += 1
    return cc_score / cc_num


def get_fga_score(ann_sample):
    score = 0
    scene_num = len(ann_sample["fine_grained_consistency"])
    for fga_score in ann_sample["fine_grained_consistency"]:
        if fga_score["scene_existence"] == 0:
            continue
        dim = 3
        char_score = 0
        if "characters" in fga_score and len(fga_score["characters"]) > 0:
            char_res = fga_score["characters"]
            for char_scores in char_res.values():
                if char_scores["existence"] != 0:
                    char_actions = list(char_scores["actions"].values())
                    # char_score += (1 + sum(char_actions)) / (1 + len(char_actions))
                    char_score += (1 + sum(char_actions) / len(char_actions)) / 2
            char_score /= len(char_res)
        else:
            dim -= 1
        
        bg_conformity_scores = list(fga_score["background"]["conformity"].values())
        bg_score = (fga_score["background"]["type"] + sum(bg_conformity_scores)) / (len(bg_conformity_scores) + 1)
        
        cm_score = fga_score["camera_movement"]
        score += (char_score + bg_score + cm_score) / dim
    
    score /= scene_num
    return score

human_scores = {}
with open(ann1_path, 'r') as f1, open(ann2_path, 'r') as f2, open(ann2_path, 'r') as f3, open(tgt_path, 'w') as f4:
    ann1 = json.load(f1)
    ann2 = json.load(f2)
    ann3 = json.load(f3)
    
    for a1_sample, a2_sample, a3_sample in zip(ann1, ann2, ann3):
        model = a1_sample["model"]
        if model not in method_names:
            continue
        video_name = a1_sample["sample_id"]
        if model not in human_scores:
            human_scores[model] = {}
        # if video_name not in human_scores[model]:
        #     human_scores[model][video_name] = {}

        pq = (a1_sample["perceptual_quality"] + a2_sample["perceptual_quality"] + a3_sample["perceptual_quality"]) / ann_num
        oa = (a1_sample["overall_alignment"] + a2_sample["overall_alignment"] + a3_sample["overall_alignment"]) / ann_num
        fga = (get_fga_score(a1_sample) + get_fga_score(a2_sample) + get_fga_score(a3_sample) ) / ann_num
        
        cc = (get_character_consistency(a1_sample) + get_character_consistency(a2_sample) + get_character_consistency(a3_sample)) / ann_num
        bc = (a1_sample["temporal_quality"]["background_consistency"] + a2_sample["temporal_quality"]["background_consistency"] + a3_sample["temporal_quality"]["background_consistency"]) / ann_num
        sty_c = (a1_sample["temporal_quality"]["style_consistency"] + a2_sample["temporal_quality"]["style_consistency"] + a3_sample["temporal_quality"]["style_consistency"]) / ann_num
        dq = (a1_sample["dynamic_quality"] + a2_sample["dynamic_quality"] + a3_sample["dynamic_quality"]) / ann_num
        
        herd_er = (a1_sample["herd_scores"]["Emotional Response"] + a2_sample["herd_scores"]["Emotional Response"] + a3_sample["herd_scores"]["Emotional Response"]) / ann_num
        herd_nf = (a1_sample["herd_scores"]["Narrative Flow"] + a2_sample["herd_scores"]["Narrative Flow"] + a3_sample["herd_scores"]["Narrative Flow"]) / ann_num
        herd_cd = (a1_sample["herd_scores"]["Character Development"] + a2_sample["herd_scores"]["Character Development"] + a3_sample["herd_scores"]["Character Development"]) / ann_num
        herd_vs = (a1_sample["herd_scores"]["Visual Style"] + a2_sample["herd_scores"]["Visual Style"] + a3_sample["herd_scores"]["Visual Style"]) / ann_num
        herd_te = (a1_sample["herd_scores"]["Themes Expression"] + a2_sample["herd_scores"]["Themes Expression"] + a3_sample["herd_scores"]["Themes Expression"]) / ann_num
        herd_oi = (a1_sample["herd_scores"]["Overall Impression"] + a2_sample["herd_scores"]["Overall Impression"] + a3_sample["herd_scores"]["Overall Impression"]) / ann_num
        herd = (herd_er + herd_nf + herd_cd + herd_vs + herd_te + herd_oi) / 6
        human_scores[model][video_name] = {
            "perceptual_quality": pq,
            "overall alignment": oa,
            "fine_grained_alignment": fga,
            "character_consistency": cc,
            "background_consistency": bc,
            "style_consistency": sty_c,
            "dynamic_quality": dq,
            "herd": {
                "Emotional Response": herd_er,
                "Narrative Flow": herd_nf,
                "Character Development": herd_cd,
                "Visual Style": herd_vs,
                "Themes Expression": herd_te,
                "Overall Impression": herd_oi,
                "HERD Score": herd
            }
        }
    json.dump(human_scores, f4, indent=4, ensure_ascii=False)