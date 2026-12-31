# Replaying the historical human alignment errors

From `for_reproduction/`, install the [usual dependencies](../requirements.txt) and run

```bash
python historical_errors/replay.py
```

The script runs on CPU, writes intermediate files in a temporary directory and prints the checks below. It stops on a mismatch. Keep this directory inside the reproduction package. To generate the historical tables and plots as well, run `python reproduce_all.py --only human_alignment` separately.

## Checks using archived data

- **HERD exports.** The [original aggregation script](original/organize_sample_scores.py) reads the scores for 12 prompts per model but writes the last prompt's scores to every row. The replay selects only the HERD branch and runs it once per method. It compares all 432 records (12 models × 12 prompts × 3 methods) with the archived exports, including the overall score.
- **Table 3.** The script checks all 21 published HERD correlations (PLCC, SRCC and KRCC × 100 for six dimensions and the overall score) using the replayed exports and archived means.
- **Figure 4.** Using the reproduced exports and the [archived mean ratings](data/human_scores.json), the script computes all 18 Pearson correlations × 100 and compares them with the [published values](../reference/paper_values.json). Columns are HERD, QA-based and Direct Scoring, in that order.
- **Table 4.** The [archived VBench script](original/get_background_consistency_corr.py) selects background consistency despite its console heading. We call its correlation function with two human fields and the same [automatic scores](../data/vbench_results/eval_background_consistency.json). Overall alignment gives 17.53 and background consistency gives 24.95. This reproduces the numbers without establishing how the published cell was edited.

## Checks using synthetic examples

- **Duplicate annotation file.** With example ratings of 1, 2 and 5, [the original code](original/organize_human_scores.py) reads 1, 2 and 2, producing 5/3 instead of 8/3. Individual annotations are excluded. If you already have the three original files, use `python historical_errors/replay.py --annotations /path/to/folder` to check all 144 archived means. The folder must contain `annotations_1.json`, `annotations_2.json` and `annotations_3.json`.
- **QA counting.** We run the scoring method from [the original evaluator](original/eval_herd_prev.py) with scripted answers of Yes, No and No for one character. The method counts three positives. The example establishes the behavior of the code. Its effect on real predictions remains unknown without the original answers or a new evaluation.

## Files and provenance

The human and HERD scripts come from the original submission. The VBench script comes from the rebuttal. The only edit to the archived scripts replaces the server-specific input directory in `organize_sample_scores.py` with `inputs`. Run the wrapper above to supply paths and select the methods.

The [data directory](data/) contains the original aggregate `human_scores.json` and matched numerical subsets of the following files. Each `*_input.json` contains the per-video scores before aggregation. Each `*_export.json` contains the corresponding historical HERD fields after aggregation, keyed by model and prompt.

| Method | Input per model | Historical export |
|---|---|---|
| HERD | `eval_herd_w_video.json` | `eval_scores_herd_w_video.json` |
| QA-based | `eval_herd_prev.json` | `eval_scores_herd_qa.json` |
| Direct Scoring | `eval_herd_ds.json` | `eval_scores_herd_ds.json` |

See the [recalculated results](../README.md#what-changes-when-we-recompute-the-scores) for comparisons using the corrected aggregation.
