"""Check inference using the repository's released checkpoints."""
from utils.common import MODELS, np, pd, export
from utils.scores import raw, FEATURES, checkpoints


def run():
    scaler, model = checkpoints()
    reports = []
    for m in MODELS:
        d = raw(m)
        y = d["DQ"]["sample_dq_scores"]
        features = pd.DataFrame(
            {
                "motion_smoothness": d["MS"]["sample_scores"],
                "dynamic_degree": d["DD"]["sample_scores"],
                **{
                    k
                    + "_score": {i: r[k + "_score"] for i, r in d["DEVIL"]["sample_scores"].items()}
                    for k in FEATURES
                },
            }
        ).loc[list(y)]
        pred = model.predict(scaler.transform(features))
        np.testing.assert_allclose(pred, list(y.values()), atol=1e-10, rtol=0)
        reports.append([m, len(y)])
    export("dq_inference", pd.DataFrame(reports, columns=["Model", "Samples"]).set_index("Model"))
