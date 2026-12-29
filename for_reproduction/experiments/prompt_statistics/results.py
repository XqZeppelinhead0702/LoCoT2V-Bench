from scipy.stats import gaussian_kde
from wordcloud import WordCloud, STOPWORDS
from utils.common import COMP, GROUPS, np, plt, export, save, COLORS
from utils.prompts import prompt_frame


def run():
    p = prompt_frame()
    export("figure_10_lengths", p[["Length"]])
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4))
    x = p.Length.to_numpy()
    _, edges, _ = left.hist(x, bins=10, color="#66A9D9", alpha=0.72, edgecolor="white")
    line = np.linspace(x.min(), x.max(), 300)
    left.plot(line, gaussian_kde(x)(line) * len(x) * np.diff(edges)[0], color="#326f99")
    left.set(xlabel="Prompt length (words)", ylabel="Count")
    cloud = WordCloud(
        width=800,
        height=600,
        background_color="white",
        collocations=False,
        stopwords=STOPWORDS,
        random_state=42,
    ).generate(" ".join(p.Prompt))
    right.imshow(cloud, interpolation="bilinear")
    right.axis("off")
    save(fig, "figure_10")
    df = p.groupby("Category")[["Length"] + COMP].mean().loc[list(GROUPS)]
    export("figure_11", df)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 2]})
    df.Length.plot.bar(ax=left, color=COLORS[:3], rot=0)
    df[COMP].T.plot.bar(ax=right, color=COLORS[:3], rot=0, width=0.78)
    for ax, label in [(left, "Mean length (words)"), (right, "Complexity")]:
        ax.set_ylabel(label)
        ax.set_xlabel("")
        for group in ax.containers:
            ax.bar_label(group, fmt="%.1f" if ax is left else "%.2f", fontsize=8)
        ax.margins(y=0.15)
    right.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    save(fig, "figure_11")
