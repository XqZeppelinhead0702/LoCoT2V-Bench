"""Load by sample ID. Keep the original aggregate precision for the model tables."""
from functools import lru_cache
import pandas as pd
from utils.common import MODELS, GROUPS, read

METRICS = dict(
    PQ="perceptual_quality",
    OA="overall_alignment",
    FGA="fine_grained_alignment",
    CC="character_consistency",
    BC="background_consistency",
    WE="warping_error",
    HERD="herd",
    DQ="dq_scores",
    MS="motion_smoothness",
    DD="dynamic_degree",
    DEVIL="devil_scores",
)
FEATURES = ["segment_dino", "segment_viclip", "video_info_variance", "video_temporal_entropy"]
HERD = "er nf cd vs te oi".split()


def raw(model):
    return {k: read(f"evaluation_results/{model}/eval_{s}.json") for k, s in METRICS.items()}


@lru_cache(None)
def samples():
    groups = {t: g for g, themes in GROUPS.items() for t in themes}
    frames = {}
    for model in MODELS:
        data = {
            k: v["sample_dq_scores" if k == "DQ" else "sample_scores"]
            for k, v in raw(model).items()
        }
        if any(values.keys() != data["PQ"].keys() for values in data.values()):
            raise ValueError(f"Unmatched sample IDs for {model}")
        frame = pd.DataFrame(
            {
                k: {i: r["sample_score"] if isinstance(r, dict) else r for i, r in v.items()}
                for k, v in data.items()
                if k != "DEVIL"
            }
        )
        frame["TVA"] = (frame.OA + frame.FGA) / 2
        frame["TQ"] = (frame.CC + frame.BC + frame.WE) / 3
        frame["Category"] = [groups[i.rsplit("_", 1)[0]] for i in frame.index]
        frames[model] = frame
    return pd.concat(frames, names=["Model", "Sample"])


@lru_cache(None)
def checkpoints():
    import joblib
    from utils.common import ROOT

    folder = ROOT.parent / "ckpts/dq_linear_regression_models"
    return joblib.load(folder / "dq_scaler.pkl"), joblib.load(folder / "dq_linear_model.pkl")


def table_dq(model):
    """Original 13 methods used Table 7 precision before regression."""
    d = raw(model)
    if model not in list(MODELS)[:13]:
        return d["DQ"]["overall_dq_score"]
    scaler, reg = checkpoints()
    values = [d[k]["overall_score"] for k in ("MS", "DD")] + [
        d["DEVIL"]["overall_" + k + "_score"] for k in FEATURES
    ]
    x = pd.DataFrame([[round(v, 4) for v in values]], columns=scaler.feature_names_in_)
    return reg.predict(scaler.transform(x))[0]
