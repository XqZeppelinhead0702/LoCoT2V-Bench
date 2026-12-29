"""Export scores without videos. Optionally rebuild the original frame grids."""
from utils.common import MODELS, OUT, export, pd
from utils.scores import samples

CASES = {
    "pets_6": "PQ",
    "sci_fi_9": "TVA",
    "soap_opera_4": "TQ",
    "marine_2": "HERD",
    "minivlog_3": "DQ",
}


def run(video_dir=None):
    scores = samples()
    result = {}
    for n, (prompt, dim) in enumerate(CASES.items(), 13):
        values = scores.xs(prompt, level="Sample")[dim].reindex(list(MODELS)) * 100
        result[f"Fig {n} {prompt} {dim}"] = values
        if video_dir:
            from experiments.case_study.grid import generate_custom_score_grid

            items = [
                (
                    "Seedance 1.5" if m == "seedance1_5_pro" else name,
                    str(video_dir / m / (prompt + ".mp4")),
                    round(values[m], 2),
                )
                for m, name in MODELS.items()
            ]
            folder = OUT / "figures"
            folder.mkdir(exist_ok=True, parents=True)
            generate_custom_score_grid(
                items,
                output_path=str(folder / f"figure_{n}.png"),
                sample_id=prompt,
                num_samples=11,
                target_width=120,
                crop_square=True,
            )
    export("figures_13_17", pd.DataFrame(result).rename(index=MODELS))


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_dir", type=Path)
    run(parser.parse_args().video_dir)
