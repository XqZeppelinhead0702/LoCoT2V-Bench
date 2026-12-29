from utils.common import MODELS, COMP, export, heatmap
from utils.prompts import prompt_frame
from utils.scores import samples


def run():
    cols = COMP + ["Length"]
    p = prompt_frame()[cols]
    export("table_06", (100 * p.std(ddof=0) / p.mean()).to_frame("Coefficient of variation (%)"))
    # Figure 12 uses the original 13 models. Figure 3 includes the four later additions.
    df = samples().loc[list(MODELS)[:13], ["PQ", "TVA", "DQ", "TQ", "HERD"]].copy()
    df["Average"] = df.mean(axis=1)
    joined = df.join(p, on="Sample", validate="many_to_one")
    if len(joined) != 3042 or joined.isna().any().any():
        raise ValueError("Incomplete Figure 12 inputs")
    heatmap("figure_12", joined.corr(method="spearman").loc[cols, df.columns])
