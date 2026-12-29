from utils.common import MODELS, export, pd
from utils.scores import raw, table_dq, FEATURES, HERD


def run():
    dq, herd = {}, {}
    for model, name in MODELS.items():
        d = raw(model)
        dq[name] = (
            [d[k]["overall_score"] for k in ("MS", "DD")]
            + [d["DEVIL"]["overall_" + k + "_score"] for k in FEATURES]
            + [table_dq(model)]
        )
        herd[name] = [d["HERD"]["overall_" + k + "_score"] for k in HERD] + [
            d["HERD"]["overall_score"]
        ]
    export(
        "table_07",
        pd.DataFrame.from_dict(
            dq, orient="index", columns=["MS", "DD", "Patch", "Global", "Variance", "Entropy", "DQ"]
        )
        * 100,
    )
    export(
        "table_08",
        pd.DataFrame.from_dict(herd, orient="index", columns=[k.upper() for k in HERD] + ["HERD"])
        * 100,
    )
