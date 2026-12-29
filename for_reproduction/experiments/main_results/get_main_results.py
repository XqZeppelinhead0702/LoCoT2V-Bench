"""Average displayed percentage scores at each level of Table 2."""
from decimal import Decimal, ROUND_HALF_UP
from utils.common import MODELS, DIMS, export, pd
from utils.scores import raw, table_dq


def rounded(x):
    return Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def run():
    rows = {}
    for model, name in MODELS.items():
        d = raw(model)
        v = {
            k: rounded(100 * r["overall_score"])
            for k, r in d.items()
            if k not in ("DEVIL", "MS", "DD", "DQ")
        }
        v["DQ"] = rounded(table_dq(model) * 100)
        v["TVA"] = rounded((v["OA"] + v["FGA"]) / 2)
        v["TQ"] = rounded((v["CC"] + v["BC"] + v["WE"]) / 3)
        v["Avg."] = rounded(sum(v[k] for k in DIMS) / 5)
        rows[name] = {k: float(value) for k, value in v.items()}
    export("table_02", pd.DataFrame(rows).T["PQ OA FGA TVA CC BC WE TQ HERD DQ Avg.".split()])
