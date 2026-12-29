from utils.common import COMP, GROUPS, read, pd


def scores(row):
    # EvalCrafter has two zero entries without dimension keys.
    if row == {"average_complexity": 0.0}:
        return [0.0] * 4
    values = [row[k.lower() + "_complexity"]["score"] for k in COMP[:3]]
    return values + [sum(values) / 3]


def prompt_frame():
    raw = read("prompt_complexity/locot2v_bench_scores.json")["sample_scores"]
    data = read("../../data/prompt.json")
    rows = {}
    for category, themes in GROUPS.items():
        for theme in themes:
            for i, record in data[theme].items():
                text = record["prompt"]
                rows[i] = scores(raw[i]) + [len(text.split()), category, text]
    if rows.keys() != raw.keys() or len(rows) != 234:
        raise ValueError("Prompt metadata does not match the 234 complexity scores")
    return pd.DataFrame.from_dict(
        rows, orient="index", columns=COMP + ["Length", "Category", "Prompt"]
    )
