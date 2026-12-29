from utils.common import DIMS, MODELS, GROUPS, export, pd
from utils.scores import samples


def run():
    df = samples()
    groups = {}
    for group in GROUPS:
        part = df.loc[df.Category == group, DIMS].groupby(level=0).mean().loc[list(MODELS)]
        part = (100 * part).round(2).rename(index=MODELS)
        part["Avg."] = part.mean(axis=1)
        groups[group] = part
    export("table_05", pd.concat(groups, names=["Category", "Model"]))
