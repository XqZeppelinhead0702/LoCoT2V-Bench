# Experiment notes

[The input manifest](reference/manifest.json) maps each packaged data file to its original path relative to the experiment archive. SHA-256 hashes refer to the packaged files. The paths document provenance and are never opened by the offline pipeline.

## Model scores

The 187 JSON files under `data/evaluation_results/` come from the rebuttal archive's consolidated `results_organized` directory. Each model has eleven files. Fourteen models have 234 samples each, Sora2 has 213 and Kling 3.0 and Seedance 1.5-Pro have 233 each. Use each model's available IDs. The loader checks that its metrics have identical IDs. The video evaluation commands themselves remain in the parent repository's [scripts](../scripts/).

* Table 2 uses saved aggregates. To report percentages, round to two decimals with decimal half-up at each level. TVA averages OA and FGA. TQ averages CC, BC and WE. The final average gives equal weight to PQ, TVA, TQ, HERD and DQ. This convention follows the precision of the displayed components. See the two remaining differences in the README.
* For Tables 2 and 7 the original 13 methods pass the six displayed sub-dimension scores, rescaled to 0–1, to the DQ checkpoints. For the four subsequently evaluated models the stored mean DQ is used. Per-video analyses always use saved per-video DQ. The inference check enforces an absolute tolerance of 1e-10.
* Table 5 groups by the 18 themes specified in [common.py](utils/common.py). Daily Life, Nature and Virtual contain 99, 72 and 63 prompts respectively. Each dimension is averaged over the available group samples before averaging the five displayed percentages.
* Figure 3 uses all 3,955 examples. Figure 12 follows the original submission's 3,042 examples, excluding LongCat-Video, Sora2, Seedance 1.5-Pro and Kling 3.0. Both figures use Spearman correlation. Figure 12 also includes the mean of all five dimensions.

## Human alignment

The 144 keys encode model and prompt IDs. The `storyadapter_wan22` alias maps to `storyadapter` when joining final DQ scores. The MOS export drops unused style scores. The other files hold automatic scores for the primary HERD implementation, the QA and direct-scoring variants and the character removal experiment. No individual annotator records are included. The VBench perceptual score is checked against the four-decimal mean of aesthetic and imaging scores. Table 4 aligns its subject and overall consistency scores with the corresponding character and overall alignment MOS. All three correlation coefficients are multiplied by 100.

## Prompt analysis

* The keyed 234-prompt LoCoT2V file supersedes an earlier 240-prompt version. VBench-Long uses the original VBench prompts. Pool 60 complex plot and 30 complex landscape samples for VBench 2.0. EvalCrafter entries 476 and 553 (one-based) store only a zero average. They contribute zero to each sum and remain in the denominator of 700, matching the original aggregation.
* Decode the JSON-escaped AniMaker lines before counting whitespace-delimited words. Figure 5 uses the mean event chain strength divided by five for overall temporal complexity.
* Table 6 reports the population coefficient of variation, 100 times population standard deviation divided by mean. The paper labels it Variance (%).
* The Figure 10 redraw uses a fixed seed and WordCloud's built-in English stopwords for offline use. The original NLTK-based [word cloud](reference/word_cloud.png) is archived for visual comparison. Plot layouts may differ from the paper.
* The cases in paper order use pets_6, sci_fi_9, soap_opera_4, marine_2 and minivlog_3. The optional renderer samples eleven evenly spaced interval midpoints per video, center-crops the frames and appends model labels and metric scores.
