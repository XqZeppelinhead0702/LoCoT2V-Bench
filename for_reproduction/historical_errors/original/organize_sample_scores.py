import os
import json
import joblib
import numpy as np
import pandas as pd

LINEAR_MODEL = "ckpt/dq_linear_model.pkl"
SCALER_MODEL = "ckpt/dq_scaler.pkl"


method_names = [
    "causvid", "ditctrl", "fifo_diffusion", "freelong", "freenoise", "longlive", "longsana",
    "mevg", "skyreels_v2", "storyadapter_wan22", "vgot", "vlogger"
]

select_names = [
    "space_9", "local_culture_13", "marine_14", "technology_14", "game_5", "landscape_10",
    "pets_15", "minivlog_3", "animation_8", "sci_fi_8", "food_13", "sports_3"
]

dims = {
    "perceptual_quality": ["perceptual_quality"],
    "overall alignment": ["overall_alignment"],
    "fine_grained_alignment": ["fine_grained_alignment"],
    # "fine_grained_alignment_dqa": ["human_alignment_subset/eval_fine_grained_alignment_dqa.json"],
    "character_consistency": ["character_consistency"],
    # "background_consistency": ["background_consistency"],
    "background_consistency": ["semantic_consistency"],
    # "style_consistency": ["style_consistency"],
    "dynamic_quality": ["motion_smoothness", "dynamic_degree", "devil_scores"],
    # "herd": ["herd_prev"]
    "herd": ["herd_ds"]
    # "herd": ["herd_w_video"]
    # "herd": ["herd"]
}

# dq_weights = {
#     "motion_smoothness": 0.95,
#     "dynamic_degree": 0.025,
#     "devil_scores": 0.025
# }

num_dict = {
    "perceptual_quality": 1,
    "overall alignment": 1,
    "fine_grained_alignment": 1,
    "character_consistency": 1,
    "background_consistency": 1,
    "style_consistency": 1,
    "dynamic_quality": 6,
    "herd": 1
}
    

def inference_dq_score(input_data):
    """
    input_data: 字典形式，包含 6 个指标
    示例: {
        "motion_smoothness": 0.8,
        "dynamic_degree": 0.5,
        "segment_dino_score": 0.3,
        "segment_viclip_score": 0.4,
        "video_info_variance_score": 0.1,
        "video_temporal_entropy_score": 0.6
    }
    """
    # 1. 加载模型和缩放器
    model = joblib.load(LINEAR_MODEL)
    scaler = joblib.load(SCALER_MODEL)
    
    # 2. 准备数据 (确保列顺序与训练时 X 的顺序完全一致)
    feature_columns = [
        "motion_smoothness", "dynamic_degree", "segment_dino_score", 
        "segment_viclip_score", "video_info_variance_score", "video_temporal_entropy_score"
    ]
    
    # 转换为 DataFrame (保证列名一致)
    df_new = pd.DataFrame([input_data])[feature_columns]
    
    # 3. 数据标准化 (使用训练时的 scaler 进行 transform，不要使用 fit_transform)
    X_new_scaled = scaler.transform(df_new)
    
    # 4. 预测分数
    predicted_score = model.predict(X_new_scaled)
    
    return predicted_score[0]


# def get_sample_score(score_info, dimension, dq_weights=DQ_WEIGHTS):
def get_sample_score(score_info, dimension):
    if dimension.startswith("fine_grained_alignment") or dimension.startswith("herd"):
        return score_info["sample_score"]
    elif dimension == "motion_smoothness":
        return {"motion_smoothness": score_dict}
    elif dimension == "dynamic_degree":
        return {"dynamic_degree": score_dict}
    elif dimension == "devil_scores":
        keys = list(score_dict.keys())[2:]
        res = {k: score_dict[k] for k in keys}
        return res
    # elif dimension == "motion_smoothness":
    #     return dq_weights[0] * score_info
    # elif dimension == "dynamic_degree":
    #     return dq_weights[1] * score_info
    # elif dimension == "devil_scores":
    #     # return (score_info["segment_score"] + score_info["video_score"]) * 2
    #     devil_score = 0.0
    #     scores = list(score_info.values())
    #     for score, dq_weight in zip(scores[2:], dq_weights[2:]):
    #         devil_score += score * dq_weight
        
    #     return devil_score
    else:
        return score_info


result_dir = "inputs"
# tgt_path = "eval_scores.json"
# tgt_path = "eval_scores_orig_bc.json"
# tgt_path = "eval_scores_sc_hbc.json"
# tgt_path = "eval_scores_herd_qa.json"
tgt_path = "eval_scores_herd_ds.json"
# tgt_path = "eval_scores_herd_w_video.json"
# tgt_path = "eval_scores_fga_dqa.json"

eval_scores = {}

for method_name in method_names:
    if method_name not in eval_scores:
        eval_scores[method_name] = {}
    for dim, sub_dims in dims.items():
        if dim == "herd":
            dim_scores = []
            for sub_dim in sub_dims:
                score_path = os.path.join(result_dir, method_name, f"eval_{sub_dim}.json")
                with open(score_path, 'r') as f:
                    scores = json.load(f)
                    sample_scores = scores["sample_scores"]
                    for i, select_name in enumerate(select_names):
                        if select_name not in eval_scores[method_name]:
                            eval_scores[method_name][select_name] = {}
                            
                        score_dict = sample_scores[select_name]
                        dim_scores.append(score_dict)
            
            for i, dim_score in enumerate(dim_scores):
                eval_scores[method_name][select_names[i]]["herd"] = {
                    "Emotional Response": score_dict["Emotional Response"],
                    "Narrative Flow": score_dict["Narrative Flow"],
                    "Character Development": score_dict["Character Development"],
                    "Visual Style": score_dict["Visual Style"],
                    "Themes Expression": score_dict["Themes Expression"],
                    "Overall Impression": score_dict["Overall Impression"],
                    "HERD Score": score_dict["sample_score"]
                }
        # elif dim == "dynamic_quality":
        #     dim_scores = [0.0] * len(select_names)
        #     for sub_dim in sub_dims:
        #         score_path = os.path.join(result_dir, method_name, f"eval_{sub_dim}.json")
        #         with open(score_path, 'r') as f:
        #             scores = json.load(f)
        #             sample_scores = scores["sample_scores"]
        #             for i, select_name in enumerate(select_names):
        #                 if select_name not in eval_scores[method_name]:
        #                     eval_scores[method_name][select_name] = {}
                        
        #                 score_dict = sample_scores[select_name]
        #                 # dim_scores[i] += get_sample_score(score_dict, sub_dim) * dq_weights[sub_dim]
        #                 dim_scores[i] += get_sample_score(score_dict, sub_dim)
        #     for i, dim_score in enumerate(dim_scores):
        #         eval_scores[method_name][select_names[i]][dim] = dim_score
        elif dim == "dynamic_quality":
            dim_scores = [{} for _ in range(len(select_names))]
            for sub_dim in sub_dims:
                score_path = os.path.join(result_dir, method_name, f"eval_{sub_dim}.json")
                with open(score_path, 'r') as f:
                    scores = json.load(f)
                    sample_scores = scores["sample_scores"]
                    for i, select_name in enumerate(select_names):
                        if select_name not in eval_scores[method_name]:
                            eval_scores[method_name][select_name] = {}
                        score_dict = sample_scores[select_name]
                        dim_scores[i].update(get_sample_score(score_dict, sub_dim))
            for i, score_dict in enumerate(dim_scores):
                eval_scores[method_name][select_names[i]][dim] = inference_dq_score(score_dict)
        elif dim == "fine_grained_alignment_dqa":
            dim_scores = [0.0] * len(select_names)
            for sub_dim in sub_dims:
                score_path = os.path.join(result_dir, method_name, sub_dim)
                with open(score_path, 'r') as f:
                    scores = json.load(f)
                    sample_scores = scores["sample_scores"]
                    for i, select_name in enumerate(select_names):
                        if select_name not in eval_scores[method_name]:
                            eval_scores[method_name][select_name] = {}
                        
                        score_dict = sample_scores[select_name]
                        dim_scores[i] += get_sample_score(score_dict, dim)
        
            for i, dim_score in enumerate(dim_scores):
                eval_scores[method_name][select_names[i]]["fine_grained_alignment"] = dim_score / 1 
        else:
            dim_scores = [0.0] * len(select_names)
            for sub_dim in sub_dims:
                score_path = os.path.join(result_dir, method_name, f"eval_{sub_dim}.json")
                with open(score_path, 'r') as f:
                    scores = json.load(f)
                    sample_scores = scores["sample_scores"]
                    for i, select_name in enumerate(select_names):
                        if select_name not in eval_scores[method_name]:
                            eval_scores[method_name][select_name] = {}
                        
                        score_dict = sample_scores[select_name]
                        dim_scores[i] += get_sample_score(score_dict, sub_dim)
        
            for i, dim_score in enumerate(dim_scores):
                eval_scores[method_name][select_names[i]][dim] = dim_score / num_dict[dim]


with open(tgt_path, 'w') as f:
    json.dump(eval_scores, f, indent=4, ensure_ascii=False)
        