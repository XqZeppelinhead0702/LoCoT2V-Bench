from utils.common import np, pd, plt, read, save, export, COLORS


def run():
    labels = ["Multi-stage", "State transition", "Temporal dependency", "Overall", "Events"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    right = ax.twinx()
    rows = {}
    for i, key in enumerate(["locot2v_bench", "storyeval"]):
        items = read(f"temporal_complexity/{key}_temporal_complexity.json")
        df = pd.DataFrame(list(items.values()) if isinstance(items, dict) else items)
        v = [
            100 * df["has_" + k].mean()
            for k in ("multi_stage", "state_transition", "temporal_dependency")
        ]
        v.extend([20 * df.event_chain_strength.mean(), df.num_events.mean()])
        name = ["LoCoT2V-Bench", "StoryEval-Bench"][i]
        rows[name] = v
        for axis, indices in [(ax, range(4)), (right, [4])]:
            rects = axis.bar(
                np.array(indices) + (i - 0.5) * 0.35,
                [v[j] for j in indices],
                0.35,
                color=COLORS[i],
                label=name,
            )
            axis.bar_label(rects, fmt="%.2f", padding=3)
    ax.set_xticks(range(5), labels)
    ax.set_ylabel("Score (%)")
    right.set_ylabel("Number of events")
    ax.set_ylim(0, 116)
    right.set_ylim(0, 7)
    ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1), frameon=False)
    export("figure_05", pd.DataFrame(rows, index=labels))
    save(fig, "figure_05")
