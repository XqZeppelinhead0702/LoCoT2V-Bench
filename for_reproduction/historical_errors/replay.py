"""Exercise archived aggregation code in a temporary directory, without inference."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from scipy.stats import kendalltau, pearsonr, spearmanr

from original.get_background_consistency_corr import compute_correlations, extract_human_scores

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ORIGINAL = ROOT / "original"
PACKAGE = ROOT.parent / "data"
METHODS = ("herd_w_video", "herd_prev", "herd_ds")
DIMS = ("Emotional Response", "Narrative Flow", "Character Development",
        "Visual Style", "Themes Expression", "Overall Impression")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Historical result mismatch: {label}")


def run_source(work, filename, code):
    script = work / filename
    script.write_text(code, encoding="utf-8")
    subprocess.run([sys.executable, str(script)], cwd=work, check=True)


def annotations(work, folder, archived):
    inputs = work / "results"
    inputs.mkdir()
    for n, rating in enumerate((1, 2, 5), 1):
        target = inputs / f"annotations_{n}.json"
        if folder:
            target.write_bytes((folder / target.name).read_bytes())
            continue
        # Invented values. The original script filters by model name.
        example = dict(model="causvid", sample_id="synthetic", perceptual_quality=rating,
                       overall_alignment=rating, dynamic_quality=rating,
                       fine_grained_consistency=[{"scene_existence": 0}],
                       temporal_quality=dict(character_1=rating, background_consistency=rating,
                                             style_consistency=rating),
                       herd_scores=dict.fromkeys(DIMS, rating))
        target.write_text(json.dumps([example]))
    filename = "organize_human_scores.py"
    code = (ORIGINAL / filename).read_text()
    run_source(work, filename, code)
    old = read(work / "human_scores.json")
    if folder:
        check(old, archived, "original MOS")
        print("Original annotations reproduced the archived means for 144 videos.")
    else:
        check(old["causvid"]["synthetic"]["perceptual_quality"], 5 / 3, "duplicate file")
        print("Synthetic ratings 1, 2, 5: archived code gives 5/3, equal weighting gives 8/3.")


def replay_herd(work, method, pairs):
    inputs = read(DATA / f"{method}_input.json")
    expected = read(DATA / f"{method}_export.json")
    for model, scores in inputs.items():
        directory = work / "inputs" / model
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"eval_{method}.json").write_text(json.dumps({"sample_scores": scores}))
    filename = "organize_sample_scores.py"
    code = (ORIGINAL / filename).read_text()
    # Select one HERD run and skip unrelated dimensions. Leave both loops intact.
    code = code.replace("eval_scores = {}", f'dims = {{"herd": ["{method}"]}}\neval_scores = {{}}')
    run_source(work, filename, code)
    result = read(work / "eval_scores_herd_ds.json")
    scores = {m: {s: row["herd"] for s, row in videos.items()} for m, videos in result.items()}
    check(scores, expected, method)
    check({(m, s) for m in scores for s in scores[m]}, set(pairs), method)
    for model, sample in pairs:
        last = inputs[model]["sports_3"].copy()
        last["HERD Score"] = last.pop("sample_score")
        check(scores[model][sample], last, f"{method}/{model}/{sample}")
    print(f"{method}: all 144 exports match, including repeated sports_3 scores.")
    return scores


def qa_example():
    # Load just the original scoring method without importing torch or transformers.
    source = (ORIGINAL / "eval_herd_prev.py").read_text()
    body = source[source.index("    def get_herd_score"):source.index("    def get_mllm_response")]
    scope = {"CONTROL_SUFFIX": ""}
    exec("class Scorer:\n" + body, scope)
    scorer = scope["Scorer"]()
    answers = iter(["Yes", "No", "No"])
    scorer.get_mllm_response = lambda **kwargs: next(answers)
    result = scorer.get_herd_score("", {"Character Development": {"A": ["q1", "q2", "q3"]}})
    check(result["Character Development"], 1.0, "QA counting")
    print("Synthetic QA answers Yes, No, No: archived code counts 3/3 positives instead of 1/3.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, help="Optional local folder with annotations_1.json through annotations_3.json")
    args = parser.parse_args()
    mos = read(DATA / "human_scores.json")
    pairs = sorted((m, s) for m in mos for s in mos[m])
    check(len(pairs), 144, "video count")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        annotations(work, args.annotations, mos)
        exports = [replay_herd(work, name, pairs) for name in METHODS]
    paper = read(ROOT.parent / "reference/paper_values.json")
    print("Table 3 (PLCC / SRCC / KRCC, x 100)")
    for dim, expected in zip((*DIMS, "HERD Score"), paper["table_03"][6:13], strict=True):
        x = [exports[0][m][s][dim] for m, s in pairs]
        y = [mos[m][s]["herd"][dim] for m, s in pairs]
        values = [round(100 * stat(x, y)[0], 2) for stat in (pearsonr, spearmanr, kendalltau)]
        check(values, expected, f"Table 3 / {dim}")
        print(f"{dim}: " + " / ".join(f"{v:.2f}" for v in values))
    print("Figure 4 (HERD / QA-based / Direct Scoring, PLCC x 100)")
    for dim, expected in zip(DIMS, paper["figure_04"], strict=True):
        y = [mos[m][s]["herd"][dim] for m, s in pairs]
        values = [round(100 * pearsonr([x[m][s][dim] for m, s in pairs], y)[0], 2)
                  for x in exports]
        check(values, expected, dim)
        print(f"{dim}: " + " / ".join(f"{v:.2f}" for v in values))
    vbench = read(PACKAGE / "vbench_results/eval_background_consistency.json")["sample_scores"]
    for metric, target in [("overall alignment", 17.53), ("background_consistency", 24.95)]:
        human = extract_human_scores(mos, metric)
        check(len(human.keys() & vbench.keys()), 144, metric)
        krcc = round(100 * compute_correlations(vbench, human)[2], 2)
        check(krcc, target, metric)
        print(f"VBench-Long BC vs {metric}: KRCC x 100 = {krcc:.2f}")
    qa_example()


if __name__ == "__main__":
    main()
