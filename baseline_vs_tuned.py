"""Baseline vs tuned, same validation set, one table per task.   python baseline_vs_tuned.py
Reads the saved artifacts only (no refitting, test set untouched)."""
import glob, warnings
import joblib, pandas as pd
from src.common import load_config, ROOT
from src.context import build_context
from src.evaluation.metrics import classification_metrics, regression_metrics
warnings.filterwarnings("ignore")

# model family -> (baseline artifact glob, tuned artifact glob)
PAIRS = {
    "classification": {
        "logistic_regression": ("classification_logistic_regression_baseline", "classification_logistic_regression_tuned"),
        "xgboost":             ("classification_xgboost_baseline", "models/xgboost_classification_best"),
        "decision_tree":       ("classification_decision_tree_baseline", "classification_decision_tree_tuned"),
        "svm":                 ("classification_svm*_baseline", "classification_svm*_tuned"),
        # the MLP tuner saves a bundle (pipeline + threshold + params), not a bare pipeline; load() unwraps it
        "mlp":                 ("classification_mlp_baseline", "classification_mlp_tuned_bundle"),
    },
    "regression": {
        # the three best by validation MAE: mlp 13.342, elastic_net 14.021, huber 14.088
        # plus random_forest (val 14.770), the model the project's CV rule picks in chosen.json
        "mlp":           ("regression_mlp_baseline", "regression_mlp_tuned"),
        "elastic_net":   ("regression_elastic_net_baseline", "regression_elastic_net_tuned"),
        "huber":         ("regression_huber_baseline", "regression_huber_tuned"),
        "random_forest": ("regression_random_forest_baseline", "regression_random_forest_tuned"),
        "xgboost_regressor": ("regression_xgboost_regressor_baseline", "regression_xgboost_regressor_tuned"),
        "catboost":          ("regression_catboost_baseline", "models/catboost_regression_best"),
        "decision_tree":     ("regression_decision_tree_baseline", "regression_decision_tree_tuned"),
        "svr":               ("regression_svr*_baseline", "regression_svr*_tuned"),
    },
}

def load(pattern):
    hits = glob.glob(str(ROOT / "artifacts" / (pattern + ".joblib")))
    if not hits:
        return None
    obj = joblib.load(hits[0])
    if isinstance(obj, dict) and "pipeline" in obj:     # the MLP tuner saves a bundle, not a bare pipeline
        return obj["pipeline"]
    return obj

def score(task, model, df, y):
    names = getattr(model, "feature_names_in_", None)
    if names is None: names = getattr(model, "feature_names_", None)
    X = df.reindex(columns=list(names)) if names is not None else df
    if task == "classification":
        return classification_metrics(y, model.predict_proba(X)[:, 1])
    return regression_metrics(y, model.predict(X))

cfg = load_config(); ctx = build_context(cfg)
for task, fams in PAIRS.items():
    val = ctx.splits[task].val; y = val[cfg["tasks"][task]["target"]]
    rows = []
    for fam, (b, t) in fams.items():
        for label, pat in (("baseline", b), ("tuned", t)):
            m = load(pat)
            if m is None:
                rows.append({"model": fam, "config": label, "status": "MISSING - run the tuner"}); continue
            rows.append({"model": fam, "config": label, "status": "ok", **{f"val_{k}": v for k, v in score(task, m, val, y).items()}})
    out = pd.DataFrame(rows); print(f"\n{task}"); print(out.round(3).to_string(index=False))
    out.to_csv(ROOT / "outputs/tables" / f"baseline_vs_tuned_{task}.csv", index=False)
