"""Match the archived automatic ratings to mean opinion scores by model and prompt."""
from scipy.stats import pearsonr, spearmanr, kendalltau
from utils.common import read, pd, export, bars


def run():
    mos, auto, removal, qa, direct = [
        read(f"human_alignment/{k}.json") for k in ("mos", "auto", "removal", "qa", "direct")
    ]
    keys = sorted(mos)
    # Use final per-sample DQ from the 17-model evaluation.
    from utils.scores import samples

    dq = samples()["DQ"]
    auto = {
        i: dict(
            r, dynamic_quality=dq.loc[(i.split("/")[0].removesuffix("_wan22"), i.split("/")[1])]
        )
        for i, r in auto.items()
    }
    if len(keys) != 144 or any(d.keys() != mos.keys() for d in (auto, removal, qa, direct)):
        raise ValueError("Expected 144 aligned ratings per method")

    def corr(metric, source, flat=False):
        x = [source[i] if flat else source[i][metric] for i in keys]
        y = [mos[i][metric] for i in keys]
        return [100 * f(x, y)[0] for f in (pearsonr, spearmanr, kendalltau)]

    labels = [
        "perceptual_quality",
        "overall alignment",
        "fine_grained_alignment",
        "character_consistency",
        "background_consistency",
    ]
    herd = [
        "Emotional Response",
        "Narrative Flow",
        "Character Development",
        "Visual Style",
        "Themes Expression",
        "Overall Impression",
    ]
    rows = {k: corr(k, auto) for k in labels}
    rows["BC with character removal"] = corr(labels[-1], removal)
    for k in herd + ["HERD Score", "dynamic_quality"]:
        rows[k] = corr(k, auto)
    export("table_03", pd.DataFrame(rows, index=["PLCC", "SRCC", "KRCC"]).T)
    other, ours, columns = [], [], []
    for k, m, short in zip(
        [labels[i] for i in (0, 1, 3, 4)],
        [
            "perceptual_quality",
            "overall_consistency",
            "subject_consistency",
            "background_consistency",
        ],
        ["PQ", "OA", "CC", "BC"],
    ):
        v = read(f"vbench_results/eval_{m}.json")["sample_scores"]
        if short == "PQ":
            aesthetic, imaging = [
                read(f"vbench_results/eval_{key}_quality.json")["sample_scores"]
                for key in ("aesthetic", "imaging")
            ]
            if any(round((aesthetic[i] + imaging[i]) / 2, 4) != v[i] for i in keys):
                raise ValueError("Inconsistent VBench PQ component scores")
        other.extend(corr(k, v, True))
        ours.extend(rows[k])
        columns.extend(f"{short} {stat}" for stat in ("PLCC", "SRCC", "KRCC"))
    export(
        "table_04",
        pd.DataFrame([other, ours], index=["VBench-Long", "LoCoT2V-Bench"], columns=columns),
    )
    chart = pd.DataFrame(
        {
            label: [corr(k, src)[0] for k in herd]
            for label, src in [("HERD", auto), ("QA-based", qa), ("Direct Scoring", direct)]
        },
        index=[v.replace(" ", "\n") for v in herd],
    )
    bars("figure_04", chart, "PLCC (%)")
