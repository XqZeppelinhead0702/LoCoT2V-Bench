# Reproducing LoCoT2V-Bench

You can use the saved evaluation scores here to recreate all eight tables and the statistical plots in [LoCoT2V-Bench (arXiv v3)](https://arxiv.org/abs/2510.26412v3). The full numerical run works on a CPU, without downloading videos or calling model APIs.

## Correction to the HERD results in Table 3 and Figure 4

**The recalculated results no longer support our claim that HERD leads in nearly every dimension of Figure 4.** We apologize for overstating this result. Across the same 144 videos, HERD and Direct Scoring each have the highest observed Pearson correlation with human ratings in three of the six dimensions.

| Highest observed correlation after recalculation | Dimensions |
|---|---|
| HERD | Emotional Response, Themes Expression, Overall Impression |
| Direct Scoring | Narrative Flow, Character Development, Visual Style |

Two mistakes affected this comparison. For each model, our analysis reused the scores from one video (`sports_3`) for all 12 prompts in each of the three methods. We also counted the second annotation file twice and omitted the third. The human rating error also affects Table 4. The original per-video HERD scores used in Tables 2 and 8 remain intact.

For the **overall HERD score in Table 3**, the recalculated PLCC / SRCC / KRCC (×100) are **57.36 / 58.04 / 42.96**, compared with the published 54.86 / 58.44 / 44.92. These overall correlations do not establish which method leads on individual dimensions.

Please use the [recalculated Figure 4](#recalculated-figure-4) for comparisons based on the saved predictions. We kept the published outputs so readers can trace the changes. The [audit](#human-alignment-audit) explains the sample exclusion, the changes to Tables 3–4 and a remaining issue in the QA-based evaluation.

## Quick start

Keep `for_reproduction/` inside the repository so the scripts can find the [prompt metadata](../data/prompt.json) and [dynamic quality checkpoints](../ckpts/dq_linear_regression_models/). We tested the following commands on Linux with Python 3.10. Start at the repository root in a fresh Python environment.

```bash
cd for_reproduction
python -m pip install -r requirements.txt
python reproduce_all.py
```

The full run checks the 218 input files and compares the results with the paper. **You should see `943/949 exact matches` at the end.** This count measures agreement with the printed numbers. Errors shared by the paper and the saved inputs can produce exact matches. The [six numerical differences](#validation-against-the-paper) are separate from the input issues described below.

### Where to find your results

The scripts write to `outputs/` inside this directory. Git ignores these generated files.

| What you want to see | Where to look after the run |
|---|---|
| The main results in Table 2 | `outputs/tables/table_02.csv` |
| All eight tables in CSV and LaTeX | `outputs/tables/` |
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

## Human alignment audit

We found the following issues while tracing the published results back to the original experiment files. **We sincerely apologize for these errors, for omitting the sample exclusion from the paper, and for the confusion this has caused readers trying to reproduce our work.**

### Which videos were included?

Each of the three annotation files contains 156 records covering the same 12 prompts for 13 models. The original aggregation script excluded the 12 SANA-Video entries from each file, leaving **144 matched model–prompt pairs across 12 models**. This exclusion applies to the human alignment analysis. SANA-Video remains in the main benchmark results.

Our recollection is that some SANA-Video videos did not play reliably in the annotation interface, so we excluded that batch from the comparison. The files contain rating fields for these entries. We have no playback log confirming which videos could be viewed or whether those ratings were usable. We should have documented this exclusion and the final sample count. The paper’s description of a random 5% sample does not adequately describe the 144 pairs used in the analysis.

### What went wrong in aggregation?

1. **Human ratings in Tables 3 and 4 and Figure 4.** In the original `organize_human_scores.py`, the third file handle opened the second annotation file again. The [archived mean opinion scores](data/human_alignment/mos.json) match `(A1 + A2 + A2) / 3` on all 144 pairs, where each A denotes a file’s rating. Using each file once changes at least one field in every pair. The third file was available but was omitted from the calculation.
2. **Automatic HERD scores in Table 3 and Figure 4.** In `organize_sample_scores.py`, a loop used the previous loop’s last score dictionary instead of the current sample’s dictionary. For each model, the [primary method](data/human_alignment/auto.json) repeats the scores for `sports_3` across all 12 prompts. The [QA-based](data/human_alignment/qa.json) and [direct-scoring](data/human_alignment/direct.json) exports also repeat one vector per model. The primary method’s [per-video scores](data/evaluation_results/) remain available. We subsequently recovered the per-video files for both alternatives and included their matched records separately.

### What changes when we recompute the scores?

For this preliminary check, we retained the same 144 pairs, averaged each of the three annotation files once, and matched the primary HERD scores by model and prompt ID. We kept the automatic evaluation outputs fixed. The original annotation files stay outside this package. The default command produces the historical tables and plots, plus a separate recalculation of Figure 4 using the corrected six-dimension means. The table below reports correlations multiplied by 100.

| Table 3 metric | Published PLCC / SRCC / KRCC | Preliminary recalculation |
|---|---|---|
| Emotional response | 52.23 / 48.58 / 40.08 | 54.32 / 54.00 / 44.45 |
| Narrative flow | 48.78 / 48.24 / 39.33 | 48.24 / 51.30 / 42.40 |
| Character development | 42.70 / 41.06 / 32.27 | 55.40 / 55.28 / 43.93 |
| Visual style | 43.27 / 44.08 / 35.47 | 38.35 / 41.37 / 33.96 |
| Themes expression | 45.54 / 42.48 / 34.90 | 57.93 / 58.85 / 48.69 |
| Overall impression | 46.65 / 43.06 / 35.27 | 50.25 / 52.41 / 43.10 |
| **HERD score** | **54.86 / 58.44 / 44.92** | **57.36 / 58.04 / 42.96** |

The overall HERD correlations change less than several individual dimensions. For example, the character development PLCC rises by 12.70 points while the visual style PLCC falls by 4.92. The human rating error also affects the other rows in Table 3.

| Table 4 metric | VBench-Long recalculated PLCC / SRCC / KRCC | LoCoT2V-Bench recalculated PLCC / SRCC / KRCC |
|---|---|---|
| Perceptual quality | 55.38 / 51.88 / 36.89 | 72.12 / 70.38 / 53.83 |
| Overall alignment | 16.94 / 25.35 / 17.33 | 65.84 / 67.92 / 53.50 |
| Character consistency | 44.95 / 37.06 / 25.69 | 52.24 / 51.78 / 40.89 |
| Background consistency | 54.33 / 43.49 / 31.30 | 60.61 / 60.56 / 44.26 |

**What we can conclude.** With the saved automatic scores, LoCoT2V-Bench still has higher correlations in all 12 comparisons in Table 4. The two aggregation errors do not overwrite the per-video HERD files used in the main benchmark tables.

### Recalculated Figure 4

Run `python reproduce_all.py --only figure_04_recalculated` from this directory. The new figure is saved as `outputs/figures/figure_04_recalculated.pdf` and `.png`. The original `figure_04` output and the 949-cell historical comparison are unchanged.

Each bar is Pearson correlation × 100 across the same 144 videos (12 models × 12 prompts). We joined the three annotation files by model and prompt ID, gave each file equal weight and retained only the [six aggregate ratings and matched baseline scores](data/human_alignment/figure_04/). We kept the original SANA-Video exclusion. No model inference was rerun.

| Dimension | HERD (Ours) | QA-based | Direct Scoring |
|---|---:|---:|---:|
| Emotional Response | **54.32** | 28.33 | 38.43 |
| Narrative Flow | 48.24 | 31.54 | **54.58** |
| Character Development | 55.40 | 14.10 | **57.50** |
| Visual Style | 38.35 | 20.11 | **43.13** |
| Themes Expression | **57.93** | 39.03 | 46.39 |
| Overall Impression | **50.25** | 18.92 | 38.30 |

The highest observed correlation changed in three dimensions. Direct Scoring overtook HERD in Narrative Flow and Character Development, and replaced QA-based scoring in first place for Visual Style. For example, in Character Development, HERD improved from 42.70 to 55.40 while Direct Scoring rose from 41.96 to 57.50. HERD exceeded QA-based scoring on all six dimensions using the saved predictions, subject to the QA caveat below. We did not test whether the differences between methods are statistically significant.

The recovered files are under `original_submission_ICML_2026/part2/results/{model}/` in the experiment archive. Each contains 234 samples per model. For all 12 models, the six scores for `sports_3` match the corresponding historical export for each method.

| Method | Original file | Cross-check |
|---|---|---|
| HERD (Ours) | `eval_herd_w_video.json` | All 2,808 sample records match the packaged per-model `eval_herd.json`. The original submission’s unsuffixed file is a different version. |
| QA-based | `eval_herd_prev.json` | The original `eval_herd_prev.py` reads binary questions. The selected scores are compatible with the question counts. |
| Direct Scoring | `eval_herd_ds.json` | The original `eval_herd_ds.py` divides the predicted ratings by five. |

**QA caveat.** In the recovered QA script, once the first question for a character passes, the loop counts subsequent answers as positive even when the response is negative. The stored character development scores are consistent with this behavior. Checking its effect would require the original answers or a new evaluation. This figure corrects the aggregation of saved scores only.

The [calculation](experiments/human_alignment/figure_04.py) also writes `outputs/statistics/figure_04_comparison.csv`. It separates the historical values, the effect of matching video scores with the old MOS, and the combined effect of matching video scores and correcting the MOS. Changes are calculated before rounding.

### How these errors escaped review

We wrote the original submission code by hand and ran the first experiments on one server. During rebuttal, changes in available computing resources led us to move work to a second server. We did not keep a sufficiently clear record of which scripts and intermediate files were used at each stage. Under deadline pressure, we missed checks on the aggregation and plotting scripts during submission, rebuttal and the final camera-ready review. We cannot establish that the migration caused either error. These were unintended mistakes, and we take responsibility for failing to catch them before publication.

## Validation against the paper

We compared 949 values at the precision shown in the paper. **943 matched exactly.** Five differed by 0.01. The sixth difference concerns the human rating field used in Table 4. This comparison uses the archived inputs described above. The verifier reads the [published values](reference/paper_values.json) only after the experiments have produced their results. It records differences without changing the computed values.

The comparison covers all eight tables and Figures 3–6, 11 and 12. For Figure 10, the offline word cloud uses WordCloud’s built-in stopwords, so its appearance may differ from the [original word cloud](reference/word_cloud.png). We provide a [separate check for Figures 13–17](#optional-video-grids).

| Cell | Paper | Computed |
|---|---:|---:|
| Table 1, VBench 2.0 mean length | 125.46 | 125.47 |
| Table 2, StoryAdapter average | 64.17 | 64.18 |
| Table 2, LongCat-Video background consistency | 98.31 | 98.32 |
| Table 4, VBench-Long background consistency KRCC | 17.53 | 24.95 |
| Figure 6, VBench 2.0 structural complexity | 8.46 | 8.47 |
| Figure 6, VBench 2.0 control complexity | 7.46 | 7.47 |

### Why five values differ by 0.01

We can reproduce both displayed values for each of these five entries from the same saved inputs. Four entries depend on **how we keep two decimal places**. The StoryAdapter average depends on **when we round**. The examples below show which calculations give the published values. We cannot confirm the exact formatting steps used when the paper was prepared.

#### VBench 2.0 and LongCat-Video

For these four positive numbers, dropping all digits after the second decimal place gives the paper value. Rounding to the nearest hundredth gives the value in the reproduction tables and plots.

| Entry | Calculation from the saved data | Before rounding | Truncated (paper) | Rounded (reproduction) |
|---|---|---:|---:|---:|
| Table 1 · VBench 2.0 mean prompt length | 11,292 words / 90 prompts | 125.466666… | 125.46 | 125.47 |
| Figure 6 · VBench 2.0 structural complexity | (498 + 264) / 90 | 8.466666… | 8.46 | 8.47 |
| Figure 6 · VBench 2.0 control complexity | (417 + 255) / 90 | 7.466666… | 7.46 | 7.47 |
| Table 2 · LongCat-Video background consistency | 0.9831829654893884 × 100 | 98.31829654893884 | 98.31 | 98.32 |

For Table 1, we counted words by splitting each [VBench 2.0 prompt](data/prompt_complexity/prompts/vbench2.txt) on whitespace. For Figure 6, the first term in each sum is the total score across the 60 [complex plot prompts](data/prompt_complexity/vbench_complex_plot_scores.json), and the second is the total across the 30 [complex landscape prompts](data/prompt_complexity/vbench_complex_landscape_scores.json). Each prompt has equal weight.

For LongCat-Video, the [background consistency file](data/evaluation_results/longcat_video/eval_background_consistency.json) contains 234 sample scores. Their mean agrees with the stored `overall_score` shown above to floating-point precision.

#### StoryAdapter in Table 2

The [StoryAdapter scores](data/evaluation_results/storyadapter/) give a perceptual quality score of 79.62 and a HERD score of 68.76 on the paper’s percentage scale. Three intermediate values carry extra decimal places.

| Dimension | Calculation | Before rounding | Displayed |
|---|---|---:|---:|
| Text-video alignment (TVA) | (52.89 + 36.00) / 2 | 44.445 | 44.45 |
| Temporal quality (TQ) | (39.05 + 98.90 + 95.11) / 3 | 77.686666… | 77.69 |
| Dynamic quality (DQ) | [Checkpoint prediction](utils/scores.py) from the six Table 7 components, multiplied by 100 | 50.36211555012755 | 50.36 |

* **Round only the final average.** (79.62 + 44.445 + 77.686666… + 68.76 + 50.36211555…) / 5 = 64.17475644…, which rounds to **64.17**, as published.
* **Round each dimension first.** (79.62 + 44.45 + 77.69 + 68.76 + 50.36) / 5 = 64.176, which rounds to **64.18**. The [Table 2 script](experiments/main_results/get_main_results.py) applies this convention to every model.

Both calculations use the same five dimensions with equal weights. The intermediate rounding moves the average across the 64.175 threshold. The larger Table 4 difference has a separate explanation below.

### Table 4 correction for VBench-Long background consistency

The VBench-Long background consistency Kendall rank correlation coefficient (KRCC) has three relevant values. The paper reports **17.53**. Selecting the intended human rating field with the archived means gives **24.95**. Using that field and averaging each annotation file once gives **31.30** in our preliminary recalculation. The corresponding LoCoT2V-Bench value is **44.26**.

#### How the archived inputs explain the published value

To trace the discrepancy, we kept the [automatic scores](data/vbench_results/eval_background_consistency.json) and all 144 model–prompt pairs fixed. We then ran the same calculation twice, changing only which [human ratings](data/human_alignment/mos.json) we used. As in the paper, we multiplied each coefficient by 100.

| Human rating used for comparison | Pearson (PLCC) | Spearman (SRCC) | Kendall (KRCC) |
|---|---:|---:|---:|
| Background consistency (`background_consistency`) | 45.06 | 35.38 | **24.95** |
| Overall alignment (`overall alignment`) | 30.50 | 24.70 | **17.53** |
| Published Table 4, VBench-Long background consistency | 45.06 | 35.38 | **17.53** |

The published Pearson and Spearman values both match the calculation using human **background consistency** ratings. The published Kendall value matches the calculation using human **overall alignment** ratings. Before rounding, the two scaled Kendall values are 24.95118 and 17.52650, respectively.

We found a clue in the original experiment script, `VBench_Comparison/get_background_consistency_corr.py`. Its description and console heading refer to overall alignment, while the calculation selects `metric='background_consistency'`. One possible explanation is that the Kendall value remained from an earlier calculation when the other two cells were updated. We can reproduce both values, but we cannot confirm how the table was edited.

The [reproduction script](experiments/human_alignment/get_correlations.py) uses background consistency ratings and returns **24.95**. We kept **17.53** in the [paper reference](reference/paper_values.json) so readers can see exactly where the results differ.

#### Check 17.53 and 24.95 with the archived ratings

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

## Optional video grids

You can [view the five original case grids](reference/cases/) without downloading any videos. The default run also saves all 85 scores in `outputs/statistics/figures_13_17.csv`.

To redraw Figures 13–17, arrange the original videos as `<model_id>/<prompt_id>.mp4` under one directory. For example, the FreeNoise video for Figure 13 belongs at `freenoise/pets_6.mp4`. Use the [model directory names](data/evaluation_results/) and [case IDs](experiments/case_study/results.py) to name the remaining files.

After a full numerical run, replace `/path/to/case_videos` with your video directory and run the following commands.

```bash
python -m pip install -r requirements-cases.txt
python -m experiments.case_study.results /path/to/case_videos
python verify_results.py --cases
```

The final command checks whether every RGB pixel matches the original camera-ready PNGs. Re-encoding a video or using a different decoder can change individual pixels even when the grids look alike. Running the default workflow again leaves these grids intact.
