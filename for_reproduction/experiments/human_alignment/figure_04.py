"""Recalculate Figure 4 with video-level HERD scores and three-file MOS."""
from scipy.stats import pearsonr
from utils.common import read, pd, plt, export, save

DIMS = [
    "Emotional Response",
    "Narrative Flow",
    "Character Development",
    "Visual Style",
    "Themes Expression",
    "Overall Impression",
]
METHODS = ["HERD (Ours)", "QA-based", "Direct Scoring"]


def load_scores():
    folder = "human_alignment/figure_04"
    human, qa, direct = [read(f"{folder}/{name}.json") for name in ("mos", "qa", "direct")]
    ours = {}
    keys = sorted(human)
    groups = {}
    for key in keys:
        model, sample = key.split("/")
        groups.setdefault(model, set()).add(sample)
        alias = "storyadapter" if model == "storyadapter_wan22" else model
        data = read(f"evaluation_results/{alias}/eval_herd.json")
        ours[key] = data["sample_scores"][sample]
    if len(groups) != 12 or len(keys) != 144 or len({frozenset(v) for v in groups.values()}) != 1:
        raise ValueError("Expected the same 12 prompts for each of 12 models")
    for label, scores, archived in zip(METHODS, (ours, qa, direct), ("auto", "qa", "direct")):
        previous = read(f"human_alignment/{archived}.json")
        if not scores.keys() == human.keys() == previous.keys():
            raise ValueError(f"{label} model/prompt keys differ")
        for model, samples in groups.items():
            # Independent fingerprints from the last prompt in the historical export.
            last = model + "/sports_3"
            if any(previous[last][d] != scores[last][d] for d in DIMS):
                raise ValueError(f"Unexpected method mapping for {model} / {label}")
            if len({tuple(scores[model + "/" + s][d] for d in DIMS) for s in samples}) < 2:
                raise ValueError(f"Repeated automatic ratings for {model} / {label}")
    return keys, human, [ours, qa, direct]


def calculate(keys, human, methods):
    return pd.DataFrame(
        {
            label: [
                100 * pearsonr([human[k][d] for k in keys], [scores[k][d] for k in keys])[0]
                for d in DIMS
            ]
            for label, scores in zip(METHODS, methods, strict=True)
        },
        index=DIMS,
    )


def run():
    keys, human, scores = load_scores()
    result = calculate(keys, human, scores)
    old_mos = read("human_alignment/mos.json")
    old_auto = [read(f"human_alignment/{name}.json") for name in ("auto", "qa", "direct")]
    historical = calculate(keys, old_mos, old_auto)
    matched = calculate(keys, old_mos, scores)
    export("figure_04_recalculated", result)
    comparison = pd.concat(
        [
            pd.DataFrame(
                {
                    "Method": method,
                    "Historical": historical[method],
                    "Video scores only corrected": matched[method],
                    "Both corrected": result[method],
                    "Change": result[method] - historical[method],
                }
            )
            for method in METHODS
        ]
    )
    comparison.index.name = "Dimension"
    export("figure_04_comparison", comparison)
    fig, ax = plt.subplots(figsize=(12, 4.7))
    result.plot.bar(
        ax=ax,
        width=0.82,
        color=["#2c7bb6", "#fdae61", "#abd9e9"],
        edgecolor="white",
        linewidth=0.7,
        rot=0,
    )
    ax.set_xticklabels([name.replace(" ", "\n") for name in DIMS], fontsize=12)
    ax.set_ylabel("Human alignment (PLCC × 100)", fontsize=12)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.set_ylim(0, 65)
    ax.tick_params(length=0, pad=7)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False, fontsize=12)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=10)
    save(fig, "figure_04_recalculated")
