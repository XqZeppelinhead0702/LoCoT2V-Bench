# Reproducing LoCoT2V-Bench

You can use the saved evaluation scores here to recreate all eight tables and the statistical plots in [LoCoT2V-Bench (arXiv v3)](https://arxiv.org/abs/2510.26412v3). The full numerical run works on a CPU, without downloading videos or calling model APIs.

## Quick start

Keep `for_reproduction/` inside the repository so the scripts can find the [prompt metadata](../data/prompt.json) and [dynamic quality checkpoints](../ckpts/dq_linear_regression_models/). We tested the following commands on Linux with Python 3.10. Start at the repository root in a fresh Python environment.

```bash
cd for_reproduction
python -m pip install -r requirements.txt
python reproduce_all.py
```

The full run checks 218 input files, regenerates the tables and plots, and compares them with the paper. Expect `943/949 exact matches`. The [comparison](#validation-against-the-paper) explains the six differences. For Tables 3–4 and Figure 4, see [what changed after we checked the aggregation scripts](#what-changes-when-we-recompute-the-scores).

### Where to find your results

The scripts write to `outputs/` inside this directory. Git ignores these generated files.

| What you want to see | Where to look after the run |
|---|---|
| The main results in Table 2 | `outputs/tables/table_02.csv` |
| Recalculated Figure 4 | `outputs/figures/figure_04_recalculated.pdf` |
| Figure 4 before and after each correction | `outputs/statistics/figure_04_comparison.csv` |
| All eight historical tables in CSV and LaTeX | `outputs/tables/` |
| Plots in PDF and PNG | `outputs/figures/` |
| Values behind the plots and scores for the 85 case videos | `outputs/statistics/` |
| Each difference from the paper, with the row and column | `outputs/differences.csv` |

If you use the LaTeX tables in a manuscript, include the `booktabs` and `multirow` packages.

## Reproduce a specific result

For example, to recreate Table 2 alone, run the following command from `for_reproduction/`.

```bash
python reproduce_all.py --only main_results
```

You can also combine experiments. This example generates Tables 2–4 and the historical Figure 4.

```bash
python reproduce_all.py --only main_results human_alignment
```

To compare the historical and recalculated versions of Figure 4 side by side, run both analyses.

```bash
python reproduce_all.py --only human_alignment figure_04_recalculated
```

The package includes the [six mean ratings per video](data/human_alignment/figure_04/) needed for the recalculated figure. The full recalculation of Tables 3–4 also uses the original annotation files, which are outside this package. The updated numbers for both tables are [reported below](#what-changes-when-we-recompute-the-scores).

Use `python reproduce_all.py --help` to see all options. A partial run skips the full comparison. Once you’ve generated all results, you can rerun the comparison at any time with `python verify_results.py`.

| Paper | Argument after `--only` | Inputs or method |
|---|---|---|
| Table 1, Figure 6 | `benchmark_comparison` | External prompt lists and per-prompt complexity scores |
| Table 2 | `main_results` | Overall scores for each of the 17 models |
| Table 5 | `category_results` | Scores grouped by prompt theme |
| Tables 3 and 4, Figure 4 | `human_alignment` | Historical aggregates and automatic ratings. See the [audit](#human-alignment-audit) before interpreting these results. |
| Figure 4, recalculated | `figure_04_recalculated` | Matched per-video predictions and mean ratings from all three annotation files |
| Figure 3 | `dimension_correlations` | Spearman correlations for all 17 models |
| Figure 5 | `temporal_complexity` | 234 LoCoT2V and 423 StoryEval records |
| Figures 10 and 11 | `prompt_statistics` | Prompt word counts, word cloud and category averages |
| Table 6, Figure 12 | `complexity_analysis` | Per-prompt complexity and scores from the original 13 models |
| Tables 7 and 8 | `sub_dimensions` | DQ and HERD sub-dimensions |
| DQ inference check | `dq_inference` | Predict all 3,955 scores from six features and the released checkpoints |
| Figures 13–17 | `case_study` | Export 85 scores. Archived grids are in [reference/cases](reference/cases/) |

For details on which samples each experiment uses and how we round scores, see the [experiment notes](EXPERIMENTS.md). Figures 1, 2 and 7–9 illustrate the benchmark, workflows and annotation interface. We include [selected prompt construction steps](benchmark_construction/README.md) for readers interested in how we built the benchmark. You can check the scene questions for all 234 prompts with `python -m benchmark_construction.check_questions`.

### Optional video grids

You can [view the five original case grids](reference/cases/) without downloading any videos. The default run also saves all 85 scores in `outputs/statistics/figures_13_17.csv`.

To redraw Figures 13–17, arrange the original videos as `<model_id>/<prompt_id>.mp4` under one directory. For example, the FreeNoise video for Figure 13 belongs at `freenoise/pets_6.mp4`. Use the [model directory names](data/evaluation_results/) and [case IDs](experiments/case_study/results.py) to name the remaining files.

After a full numerical run, replace `/path/to/case_videos` with your video directory and run the following commands.

```bash
python -m pip install -r requirements-cases.txt
python -m experiments.case_study.results /path/to/case_videos
python verify_results.py --cases
```

The final command checks whether every RGB pixel matches the original camera-ready PNGs. Re-encoding a video or using a different decoder can change individual pixels even when the grids look alike. Running the default workflow again leaves these grids intact.

## Validation against the paper

When we began preparing this release, we gathered the evaluation files and scripts from the original submission and rebuttal. We went through the paper one table and figure at a time, tracing each result back to the saved scores. We regenerated all eight tables and the statistical plots. Only after generating the results did we compare them with the [published values](reference/paper_values.json).

**Of 949 printed values, 943 matched exactly.** Five differed by 0.01. For four of these, truncating to two decimal places gives the published value, while our scripts round to the nearest hundredth. For StoryAdapter’s average in Table 2, the difference comes from rounding the five dimensions before averaging them. The sixth difference was larger. We obtained 24.95 for VBench-Long’s background consistency KRCC in Table 4, where the paper reports 17.53.

We then went back to the code that assembled the inputs. This second pass uncovered errors that the numerical comparison alone could not reveal. The original analysis and our first reproduction both read the same aggregated files, so they could agree even when those files contained incorrect values.

## Human alignment audit

To replay the errors, run `python historical_errors/replay.py` from `for_reproduction/`. The [archived scripts and data](historical_errors/) reproduce the repeated HERD scores, all published HERD correlations in Table 3 and Figure 4 and both Table 4 calculations below. The duplicate annotation and QA counting examples use synthetic inputs. This optional check leaves the standard outputs unchanged.

### How we counted one annotation file twice

In `organize_human_scores.py`, we defined three file paths but opened `ann2_path` for both the second and third file handles. The script still read three ratings for every video and divided their sum by three. The file lengths and output shapes looked correct, so counting records did not reveal the mistake.

For a rating from each file, the intended mean was `(A1 + A2 + A3) / 3`. The [archived means](data/human_alignment/mos.json) match `(A1 + A2 + A2) / 3` for all 144 videos. The third file was available throughout. Reading it once in place of the duplicate changes at least one rating for every video. All of the human comparisons in Tables 3–4 and Figure 4 used these means.

### How one video supplied the HERD scores for twelve prompts

In `organize_sample_scores.py`, the first loop collected a score dictionary for each video. When that loop finished, its variable `score_dict` still referred to the last video, `sports_3`. The second loop visited each dictionary under the name `dim_score`, but the lines that wrote the six dimensions and the overall HERD score continued to read from `score_dict`.

As a result, each model had 12 distinct prompt IDs in the export, all carrying the scores for the same video. We found the repeated scores in the [HERD](data/human_alignment/auto.json), [QA-based](data/human_alignment/qa.json) and [Direct Scoring](data/human_alignment/direct.json) exports. The original [per-video HERD files](data/evaluation_results/) used in Tables 2 and 8 remained intact. We recovered the two baseline files as well and matched each prediction by model and prompt ID.

### Why Table 4 reports 17.53

We held the [automatic background consistency scores](data/vbench_results/eval_background_consistency.json) and 144 videos fixed and changed only the human rating field. The published Pearson and Spearman values match the background consistency ratings. The published Kendall value matches the overall alignment ratings.

| Human rating used for comparison | Pearson (PLCC) | Spearman (SRCC) | Kendall (KRCC) |
|---|---:|---:|---:|
| Background consistency (`background_consistency`) | 45.06 | 35.38 | **24.95** |
| Overall alignment (`overall alignment`) | 30.50 | 24.70 | **17.53** |
| Published Table 4, VBench-Long background consistency | 45.06 | 35.38 | **17.53** |

The heading in the original `VBench_Comparison/get_background_consistency_corr.py` refers to overall alignment, while the calculation selects background consistency. We can reproduce both values, but we cannot establish how 17.53 entered the paper. The [reproduction script](experiments/human_alignment/get_correlations.py) uses background consistency and returns 24.95 with the archived means.

<details>
<summary>Check both values using the archived ratings</summary>

Run this example from `for_reproduction/` after installing the dependencies. It prints both rows using the archived means. Computing 31.30 also requires the three original annotation files.

```bash
python - <<'PYTHON'
import json
from pathlib import Path
from scipy.stats import kendalltau, pearsonr, spearmanr

data = Path("data")
automatic = json.loads(
    (data / "vbench_results/eval_background_consistency.json").read_text()
)["sample_scores"]
mos = json.loads((data / "human_alignment/mos.json").read_text())
keys = sorted(automatic.keys() & mos.keys())
assert len(keys) == 144
x = [automatic[key] for key in keys]

print("Human rating             PLCC   SRCC   KRCC")
for field in ("background_consistency", "overall alignment"):
    y = [mos[key][field] for key in keys]
    values = (pearsonr(x, y)[0], spearmanr(x, y)[0], kendalltau(x, y, variant="b")[0])
    print(f"{field:23}", " ".join(f"{100 * v:6.2f}" for v in values))
PYTHON
```

</details>

### Which videos were included?

**Annotation sample.** The 5% figure in the paper refers to the original annotation round. We used the same 12 of 234 prompts (5.13%) for each of the 13 models in that round. Each of the three annotation files contains ratings for the same 156 videos. The archived scripts list the selected prompts but do not record how they were drawn.

**Videos used for analysis.** Our recollection is that we learned only after annotation was complete that some SANA-Video clips had playback problems in the annotation interface. We excluded all 12 SANA-Video entries from the human alignment analysis. The files contain ratings for these clips, but we have no playback logs to verify which ratings were reliable. Both the published and recalculated comparisons use **144 videos (12 prompts × 12 models)**. SANA-Video remains in the main benchmark results.

### What changes when we recompute the scores?

We gave each annotation file equal weight and paired the saved predictions with the ratings for the same video. We kept the same 144 videos and did not rerun model inference. **All 42 correlations in Table 3 and all 24 in Table 4 changed.** The comparison between benchmarks in Table 4 still holds. The conclusion about which method leads in Figure 4 changes.

#### Table 3 · Agreement with human ratings

Each triplet gives PLCC / SRCC / KRCC, multiplied by 100.

| Metric | Published | Recalculated |
|---|---:|---:|
| Perceptual quality (PQ) | 71.39 / 70.20 / 54.67 | 72.12 / 70.38 / 53.83 |
| Overall alignment (OA) | 63.38 / 67.23 / 52.68 | 65.84 / 67.92 / 53.50 |
| Fine-grained alignment (FGA) | 53.55 / 52.70 / 37.96 | 56.72 / 57.81 / 42.72 |
| Character consistency (CC) | 47.17 / 49.90 / 39.19 | 52.24 / 51.78 / 40.89 |
| Background consistency (BC) | 52.80 / 51.11 / 36.57 | 60.61 / 60.56 / 44.26 |
| BC with character removal | 18.63 / 30.98 / 21.59 | 19.05 / 45.53 / 33.39 |
| Emotional Response | 52.23 / 48.58 / 40.08 | 54.32 / 54.00 / 44.45 |
| Narrative Flow | 48.78 / 48.24 / 39.33 | 48.24 / 51.30 / 42.40 |
| Character Development | 42.70 / 41.06 / 32.27 | 55.40 / 55.28 / 43.93 |
| Visual Style | 43.27 / 44.08 / 35.47 | 38.35 / 41.37 / 33.96 |
| Themes Expression | 45.54 / 42.48 / 34.90 | 57.93 / 58.85 / 48.69 |
| Overall Impression | 46.65 / 43.06 / 35.27 | 50.25 / 52.41 / 43.10 |
| HERD score | 54.86 / 58.44 / 44.92 | 57.36 / 58.04 / 42.96 |
| Dynamic quality (DQ) | 53.86 / 54.81 / 41.01 | 60.78 / 59.35 / 44.45 |

For DQ, we updated the human ratings used to calculate correlations and kept the original checkpoint and predictions. The regression was fitted on the same 144 videos using the original ratings. The updated DQ correlations therefore measure agreement on the fitting sample.

The overall HERD correlations change less than several individual dimensions. For example, the Character Development PLCC rises by 12.70 points while the Visual Style PLCC falls by 4.92.

#### Table 4 · Comparison with VBench-Long

Each triplet gives PLCC / SRCC / KRCC, multiplied by 100.

| Metric | Method | Published | Recalculated |
|---|---|---:|---:|
| PQ | VBench-Long | 55.10 / 50.69 / 36.77 | 55.38 / 51.88 / 36.89 |
| PQ | LoCoT2V-Bench | 71.39 / 70.20 / 54.67 | 72.12 / 70.38 / 53.83 |
| OA | VBench-Long | 10.99 / 18.18 / 12.04 | 16.94 / 25.35 / 17.33 |
| OA | LoCoT2V-Bench | 63.38 / 67.23 / 52.68 | 65.84 / 67.92 / 53.50 |
| CC | VBench-Long | 41.09 / 32.65 / 22.26 | 44.95 / 37.06 / 25.69 |
| CC | LoCoT2V-Bench | 47.17 / 49.90 / 39.19 | 52.24 / 51.78 / 40.89 |
| BC | VBench-Long | 45.06 / 35.38 / 17.53 | 54.33 / 43.49 / 31.30 |
| BC | LoCoT2V-Bench | 52.80 / 51.11 / 36.57 | 60.61 / 60.56 / 44.26 |

For VBench-Long BC, the paper reports a KRCC of 17.53. Using the intended rating field with the archived means gives 24.95. Correcting the means as well gives 31.30.

LoCoT2V-Bench still has higher correlations than VBench-Long in all 12 comparisons.

### Recalculated Figure 4

Run `python reproduce_all.py --only figure_04_recalculated` from this directory. The new figure is saved as `outputs/figures/figure_04_recalculated.pdf` and `.png`. The original `figure_04` output and the 949-cell historical comparison are unchanged.

Each bar is Pearson correlation × 100 across the same 144 videos (12 models × 12 prompts). We joined the three annotation files by model and prompt ID, gave each file equal weight and retained only the [six aggregate ratings and matched baseline scores](data/human_alignment/figure_04/). We kept the original SANA-Video exclusion. No model inference was rerun.

Each cell shows published → recalculated PLCC × 100. Bold indicates the highest recalculated value in each row.

| Dimension | HERD | QA-based | Direct Scoring |
|---|---:|---:|---:|
| Emotional Response | 52.23 → **54.32** | 45.78 → 28.33 | 27.84 → 38.43 |
| Narrative Flow | 48.78 → 48.24 | 39.76 → 31.54 | 34.34 → **54.58** |
| Character Development | 42.70 → 55.40 | 25.93 → 14.10 | 41.96 → **57.50** |
| Visual Style | 43.27 → 38.35 | 49.71 → 20.11 | 17.77 → **43.13** |
| Themes Expression | 45.54 → **57.93** | 43.02 → 39.03 | 42.11 → 46.39 |
| Overall Impression | 46.65 → **50.25** | 40.30 → 18.92 | 13.87 → 38.30 |

**The recalculation no longer supports our claim that HERD leads in nearly every dimension.** HERD and Direct Scoring each have the highest observed correlation in three dimensions. Direct Scoring overtook HERD in Narrative Flow and Character Development, and replaced QA-based scoring in first place for Visual Style. For example, in Character Development, HERD improved from 42.70 to 55.40 while Direct Scoring rose from 41.96 to 57.50. HERD exceeded QA-based scoring on all six dimensions using the saved predictions, subject to the QA caveat below. We did not test whether the differences between methods are statistically significant.

#### How we verified the recovered scores

The recovered files are under `original_submission_ICML_2026/part2/results/{model}/` in the experiment archive. Each contains 234 samples per model. For all 12 models, the six scores for `sports_3` match the corresponding historical export for each method.

| Method | Original file | Cross-check |
|---|---|---|
| HERD (Ours) | `eval_herd_w_video.json` | All 2,808 sample records match the packaged per-model `eval_herd.json`. The original submission’s unsuffixed file is a different version. |
| QA-based | `eval_herd_prev.json` | The original `eval_herd_prev.py` reads binary questions. The selected scores are compatible with the question counts. |
| Direct Scoring | `eval_herd_ds.json` | The original `eval_herd_ds.py` divides the predicted ratings by five. |

**QA caveat.** In the recovered QA script, once the first question for a character passes, the loop counts subsequent answers as positive even when the response is negative. The stored character development scores are consistent with this behavior. Checking its effect would require the original answers or a new evaluation. This figure corrects the aggregation of saved scores only.

The [calculation](experiments/human_alignment/figure_04.py) also writes `outputs/statistics/figure_04_comparison.csv`. It separates the historical values, the effect of matching video scores with the old MOS, and the combined effect of matching video scores and correcting the MOS. Changes are calculated before rounding.

## An apology to our readers

We sincerely apologize for the incorrect correlations, for overstating HERD’s advantage in Figure 4, and for failing to document the exclusion of SANA-Video. We know that readers may have relied on these comparisons when choosing an evaluation method or spent time trying to reconcile their results with ours.

We wrote the original submission code by hand and ran the first experiments on one server. During rebuttal, changes in computing resources led us to move to a second server. We did not keep sufficiently clear records of the scripts and intermediate files used at each stage. We cannot establish that the move caused these errors.

We should have checked the source of each rating and matched the exported scores back to individual videos before submission. We missed those checks again during rebuttal and the final camera-ready review. We take responsibility for these mistakes and for the extra work they have caused readers trying to reproduce our results.
