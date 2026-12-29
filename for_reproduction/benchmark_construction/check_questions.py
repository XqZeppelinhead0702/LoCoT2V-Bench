"""Regenerate scene questions and audit the released character attribute keys."""
import json
from pathlib import Path
from benchmark_construction.question_generation import gen_fga_questions


def run():
    p = Path(__file__).resolve().parents[2] / "data/prompt.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    count = 0
    for theme in data.values():
        for key, record in theme.items():
            released = record["fga_questions"]
            stage = gen_fga_questions.transform(record)
            if stage["fga_questions"]["scene_questions"] != released["scene_questions"]:
                raise ValueError(f"Scene question mismatch at {key}")
            for name, info in record["character_infos"].items():
                anchors = released["character_anchor_questions"][name]
                diff = sorted(set(info["attributes"]) ^ set(anchors))
                if diff:
                    print(f"Character attribute keys differ for {key}, {name}, {diff}")
            count += 1
    print(f"Matched scene questions for {count} prompts")


if __name__ == "__main__":
    run()
