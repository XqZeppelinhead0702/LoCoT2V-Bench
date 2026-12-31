import os
import sys
import json
import argparse
import torch
import re
import traceback

from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from tqdm import tqdm
from typing import List

ROOT_ABS_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, ROOT_ABS_PATH)

CONTROL_SUFFIX = " Only answer \"Yes\" or \"No\"."
device = 'cuda' if torch.cuda.is_available() else 'cpu'

class HERDScorer:
    def __init__(self, mllm_path: str):
        self.load_mllm(mllm_path)
    
    def get_herd_score(self, video_path: str, herd_questions: dict):
        sample_score = 0
        score_dict = {"sample_score": 0.0}
        for herd_dim, herd_qs in herd_questions.items():
            dim_score = 0
            if herd_dim != 'Character Development':
                for herd_q in herd_qs:
                    prompt = herd_q + CONTROL_SUFFIX
                    ans = self.get_mllm_response(prompt=prompt, video_path=video_path)
                    if "yes" in ans.lower():
                        dim_score += 1
                dim_score /= len(herd_qs)
            else:
                q_num = 0
                for ch_qs in herd_qs.values():
                    q_num += len(ch_qs)
                    for i, ch_q in enumerate(ch_qs):
                        prompt = ch_q + CONTROL_SUFFIX
                        ans = self.get_mllm_response(prompt=prompt, video_path=video_path)
                        if i == 0 and not "yes" in ans.lower():
                            break
                        else:
                            dim_score += 1
                dim_score /= q_num                        
            
            score_dict[herd_dim] = dim_score
            sample_score += dim_score

        sample_score /= len(herd_questions)
        score_dict["sample_score"] = sample_score
        return score_dict
    
    def get_mllm_response(self, prompt: str, image_path: str | None=None, video_path: str | None=None, max_new_tokens: int=1024):
        messages = [
            {
                "role": "user",
                "content": []
            }
        ]
        if image_path is not None:
            messages[0]["content"].append({"type": "image", "image": image_path})
        if video_path is not None:
            messages[0]["content"].append({"type": "video", "video": video_path})
        messages[0]["content"].append({"type": "text", "text": prompt})
        inputs = self.mllm_processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.mllm.device)
        # Inference: Generation of the output
        generated_ids = self.mllm.generate(**inputs, max_new_tokens=max_new_tokens)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.mllm_processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return output_text

    def load_mllm(self, model_name_or_path: str):
        self.mllm = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name_or_path,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
        )
        self.mllm_processor = AutoProcessor.from_pretrained(model_name_or_path)
        
        
def get_args():
    parser = argparse.ArgumentParser(description="Overall video2text alignment evaluation launched.")
    parser.add_argument("--eval_data", type=str, required=True, help="Path to the list file of videos to be evaluated.")
    parser.add_argument("--mllm_path", type=str, default=f"{ROOT_ABS_PATH}/model/Qwen3-VL-8B-Instruct", help="Path to save the MLLM used for video scoring task.")
    parser.add_argument("--src_path", type=str, default=f"{ROOT_ABS_PATH}/data/metadata_v2/prompt_final_v7_with_herd_questions.json", help="Path to source the prompt metadata.")
    parser.add_argument("--result_path", type=str, required=True, help="Path to save the evaluation results.")
    args = parser.parse_args()
    return args


def main(args):
    assert os.path.exists(args.eval_data), f"Failed to find corresponding file of {args.eval_data}, please carefully check your path again!"
    results = {
        "overall_score": 0.0,
        "overall_er_score": 0.0,
        "overall_nf_score": 0.0,
        "overall_cd_score": 0.0,
        "overall_vs_score": 0.0,
        "overall_te_score": 0.0,
        "overall_oi_score": 0.0,
        "sample_scores": {}
    }
    total_score = 0.0
    total_er_score = 0.0
    total_nf_score = 0.0
    total_cd_score = 0.0
    total_vs_score = 0.0
    total_te_score = 0.0
    total_oi_score = 0.0
    herd_scorer = HERDScorer(mllm_path=args.mllm_path)
    with open(args.eval_data, 'r') as f1, open(args.result_path, 'w') as f2, open(args.src_path, 'r') as f3:
        test_samples = json.load(f1)
        prompt_data = json.load(f3)
        for test_id, video_path in tqdm(test_samples.items()):
            # For test data
            # description_text = prompt_data[test_id]
            theme_name = "_".join(test_id.split('_')[:-1])
            herd_questions = prompt_data[theme_name][test_id]["herd_questions"]
            try:
                score_dict = herd_scorer.get_herd_score(video_path, herd_questions)
                results["sample_scores"][test_id] = score_dict
                total_score += score_dict["sample_score"]
                total_er_score += score_dict["Emotional Response"]
                total_nf_score += score_dict["Narrative Flow"]
                total_cd_score += score_dict["Character Development"]
                total_vs_score += score_dict["Visual Style"]
                total_te_score += score_dict["Themes Expression"]
                total_oi_score += score_dict["Overall Impression"]
            except Exception as e:
                print(f"{str(e)} encountered when processing {video_path}! Ignoring this video...")
                traceback.print_exc()
                results["sample_scores"][test_id] = {}
        total_score = round(total_score / len(test_samples), 4)
        total_er_score = round(total_er_score / len(test_samples), 4)
        total_nf_score = round(total_nf_score / len(test_samples), 4)
        total_cd_score = round(total_cd_score / len(test_samples), 4)
        total_vs_score = round(total_vs_score / len(test_samples), 4)
        total_te_score = round(total_te_score / len(test_samples), 4)
        total_oi_score = round(total_oi_score / len(test_samples), 4)
        
        results["overall_score"] = total_score
        results["overall_er_score"] = total_er_score
        results["overall_nf_score"] = total_nf_score
        results["overall_cd_score"] = total_cd_score
        results["overall_vs_score"] = total_vs_score
        results["overall_te_score"] = total_te_score
        results["overall_oi_score"] = total_oi_score
        
        json.dump(results, f2, indent=4, ensure_ascii=False)   
        print(f"Average HERD score is: {total_score: .4f}")


if __name__ == "__main__":
    args = get_args()
    main(args)