"""Offline report collector for the City Hotel project. Python 3.9+, no dependencies.
Run: python collect_model_results.py   (beside main.py)
Optional: --root PATH --output PATH --classification-metric F1 --regression-metric RMSE
Only writes outputs/dashboard/model_results.json by default. Never loads joblib or raw data.
Final results contract: outputs/tables/**/final_test_classification.csv or
final_test_regression.csv (also final_<task>_results.csv or final_test_results.csv).
Columns: task,model,config,test_Accuracy,test_F1,... or task,model,config,test_MAE,...
Use exact task and model keys. config is baseline or tuned. Never use test scores to select.
"""

import argparse
import ast
import csv
import json
import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

C, R, G = "classification", "regression", "clustering"
catalog = {
    C: [
        "dummy_prior",
        "gaussian_nb",
        "hist_gradient_boosting",
        "logistic_regression",
        "xgboost",
        "decision_tree",
        "svm_rbf",
    ],
    R: [
        "dummy_mean",
        "linear_regression",
        "hist_gradient_boosting",
        "catboost",
        "xgboost_regressor",
        "decision_tree",
        "svr_rbf",
    ],
    G: ["kmeans", "gmm", "birch", "agglomerative"],
}
metrics = {
    C: ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"],
    R: ["MAE", "MSE", "RMSE", "R2"],
    G: [
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "inertia",
        "stability_ari_mean",
        "stability_ari_min",
    ],
}
aliases = {"svm": "svm_rbf", "svr": "svr_rbf"}


def num(x):
    try:
        f = float(x)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def parse(x):
    if isinstance(x, dict):
        return x
    try:
        v = ast.literal_eval(x)
        return v if isinstance(v, dict) else {}
    except (TypeError, ValueError, SyntaxError):
        return {}


def phase(x):
    x = str(x).strip().lower()
    if x.startswith(("baseline", "untuned")):
        return "baseline"
    if x.startswith("tuned"):
        return "tuned"
    return ""


def collect(root, cm="ROC_AUC", rm="MAE"):
    folder = root / "outputs/tables"
    if not folder.is_dir():
        raise SystemExit("Missing outputs/tables. Put this file beside main.py or specify --root.")
    files = sorted(folder.rglob("*"))
    alerts = set()
    selection = {}
    # baseline_vs_tuned.py writes directly into outputs/tables. Never merge
    # competing copies of its comparison tables, even if Git changed mtimes.
    for t in (C, R):
        name = f"baseline_vs_tuned_{t}.csv"
        primary = folder / name
        fallback = folder / "models" / t / name
        copies = [p for p in files if p.name.lower() == name and p.is_file()]
        chosen = next((p for p in (primary, fallback) if p in copies), None)
        if chosen is None and len(copies) == 1:
            chosen = copies[0]
        if copies and chosen is None:
            alerts.add("Ambiguous comparison files for " + t + ". Check paths.")
        selection[t] = {
            "selected": chosen.relative_to(root).as_posix() if chosen else None,
            "ignored": [p.relative_to(root).as_posix() for p in copies if p != chosen],
        }
        files = [p for p in files if p not in copies or p == chosen]
    data = {}

    def read(stem, ext="csv"):
        for f in files:
            if f.name.lower() != stem.lower() + "." + ext or not f.is_file():
                continue
            path = f.relative_to(root).as_posix()
            try:
                with f.open(encoding="utf-8-sig", newline="") as stream:
                    rows = [json.load(stream)] if ext == "json" else list(csv.DictReader(stream))
                for r in rows:
                    if isinstance(r, dict):
                        yield r, path
            except (ValueError, OSError, csv.Error) as e:
                alerts.add(path + ": " + str(e))

    for task, models in catalog.items():
        for i, m in enumerate(models):
            for v in (["baseline", "tuned"] if task == G or i >= 3 else ["baseline"]):
                data[task, m, v] = {
                    "task": task,
                    "model": m,
                    "config": v,
                    "cv": {},
                    "cv_std": {},
                    "search_cv": {},
                    "validation": {},
                    "test": {},
                    "internal": {},
                    "params": {},
                    "sources": [],
                    "warnings": [],
                }

    def warn(d, msg):
        if msg not in d["warnings"]:
            d["warnings"].append(msg)

    def src(d, path):
        if path not in d["sources"]:
            d["sources"].append(path)

    def put(d, k, metric, val, path):
        val = num(val)
        if val is None:
            return
        src(d, path)
        target = d[k]
        if metric in target and (
            target[metric] is None
            or not math.isclose(target[metric], val, abs_tol=1e-7, rel_tol=1e-6)
        ):
            warn(d, "Conflicting " + k + " " + metric + " values. Check source versions.")
            target[metric] = None
        else:
            target[metric] = val

    def params(d, values, path):
        if not values:
            return
        src(d, path)
        for k, v in values.items():
            k = k.removeprefix("model__")
            if k in d["params"] and d["params"][k] != v:
                warn(d, "Conflicting parameter " + k)
                d["params"][k] = None
            else:
                d["params"][k] = v

    def cvrow(d, r, path):
        for field in metrics[d["task"]]:
            put(d, "cv", field, r.get("cv_" + field + "_mean"), path)
            put(d, "cv_std", field, r.get("cv_" + field + "_std"), path)
        params(d, parse(r.get("best_params")), path)
        if r.get("preprocessing"):
            d["preprocessing"] = r["preprocessing"]
        if r.get("n_features_in"):
            d["input_count"] = num(r["n_features_in"])

    for t in (C, R):
        for stem in [
            "baseline_" + t + "_results",
            "tuned_" + t + "_results",
            "baseline_vs_tuned_" + t,
            "tuned_decision_tree_" + t,
            "logistic_regression_tuned_results" if t == C else "xgboost_tuned_results",
            "final_test_" + t,
            "final_" + t + "_results",
            "final_test_results",
            "final_" + t,
        ]:
            for r, path in read(stem):
                if stem == "final_test_results" and not r.get("task"):
                    continue
                if r.get("task", t) != t:
                    continue
                name = str(r.get("model") or "").strip()
                m = aliases.get(name, name)
                v = phase(
                    r.get("config")
                    or r.get("version")
                    or (
                        "baseline"
                        if stem.startswith("baseline_" + t)
                        else "" if stem.startswith(("final", "baseline_vs")) else "tuned"
                    )
                )
                d = data.get((t, m, v))
                if not d:
                    alerts.add("Unmapped model or version in " + path + " : " + str(r.get("model")))
                    continue
                if str(r.get("status", "ok")).lower() != "ok":
                    alerts.add("Skipped non-ok rows in " + path)
                    continue
                if stem.startswith("final"):
                    for k in metrics[t]:
                        put(d, "test", k, r.get("test_" + k), path)
                    if not any(num(r.get("test_" + k)) is not None for k in metrics[t]):
                        alerts.add("Check test column names in " + path)
                    continue
                if "quick" in r.get("config", "").lower():
                    continue
                for k in metrics[t]:
                    put(d, "validation", k, r.get("val_" + k), path)
                cvrow(d, r, path)
                if m == "decision_tree" and v == "tuned":
                    score = {"roc_auc": "ROC_AUC", "mean_absolute_error": "MAE", "f1": "F1"}.get(
                        str(r.get("cv_scoring") or "")
                    )
                    if score:
                        put(d, "search_cv", score, r.get("cv_score"), path)
                if m == "logistic_regression" and "best_C" in r:
                    params(
                        d,
                        {
                            "C": num(r["best_C"]),
                            "class_weight": r.get("best_class_weight") or "None",
                        },
                        path,
                    )
                    put(d, "search_cv", "ROC_AUC", r.get("cv_ROC_AUC"), path)
                if m == "xgboost_regressor" and "max_depth" in r:
                    params(d, {k: num(r.get(k)) for k in ["max_depth", "n_estimators"]}, path)
                    put(d, "search_cv", "MAE", r.get("mean_cv_MAE"), path)
        d = data[t, "svm_rbf" if t == C else "svr_rbf", "tuned"]
        for r, path in read("tuning_svm_" + t + "_best", "json"):
            params(d, r.get("best_params"), path)
            sc = num(r.get("best_cv_score_on_search_rows"))
            if sc is not None:
                put(d, "search_cv", "ROC_AUC" if t == C else "MAE", sc if t == C else -sc, path)
            d["search_rows"] = num(r.get("search_rows"))
    for t, m, stem in [
        (C, "xgboost", "xgboost_classification_best_full"),
        (R, "catboost", "catboost_regression_best_full"),
    ]:
        d = data[t, m, "tuned"]
        for r, path in read(stem, "json"):
            if r.get("mode", "full") != "full":
                continue
            params(d, r.get("best_params"), path)
            for k in metrics[t]:
                put(d, "search_cv", k, r.get("best_cv_" + k.lower()), path)
            tuner = root / "src/tuning/XGBoostClassifier_tuning.py"
            if "best_cv_f1" in r and tuner.is_file():
                code = "".join(tuner.read_text(encoding="utf8").split()).replace("'", '"')
                if 'scoring="roc_auc"' in code:
                    warn(d, "Saved F1 but tuner contains ROC_AUC. Verify this run.")

    def cluster(m, v, r, path, scope):
        d = data[G, m, v]
        d["scope"] = scope
        for k in metrics[G]:
            put(d, "internal", k, r.get(k), path)
        params(
            d,
            {
                k: (num(r[k]) if num(r[k]) is not None else r[k])
                for k in (
                    "n_clusters",
                    "n_components",
                    "covariance_type",
                    "threshold",
                    "branching_factor",
                    "linkage",
                    "metric",
                    "init",
                    "n_init",
                    "solver",
                    "max_iter",
                )
                if r.get(k)
            },
            path,
        )

    for v in ["baseline", "tuned"]:
        for r, path in read(v + "_clustering_results"):
            if r.get("algorithm", "").lower() in ("kmeans", "lloyd", "elkan"):
                cluster("kmeans", v, r, path, "Full data; sampled silhouette, full DB")
        for r, path in read("agglomerative_" + v + "_results"):
            cluster("agglomerative", v, r, path, r.get("scored_on", "Check evaluation sample"))
    for r, path in read("gmm_tuning_results"):
        if r.get("converged", "").lower() != "true":
            continue
        if r.get("n_components") == "2" and r.get("covariance_type") == "diag":
            cluster(
                "gmm", "baseline", r, path, "Baseline-equivalent trial; sampled silhouette, full DB"
            )
        if r.get("selected", "").lower() == "true":
            cluster("gmm", "tuned", r, path, "Sampled silhouette, full DB")
    for r, path in read("birch_baseline_results"):
        cluster("birch", "baseline", r, path, "Sampled silhouette and DB")
    birch = {}
    for r, path in read("birch_tuning_results"):
        if all(num(r.get(k)) is not None for k in ["silhouette", "davies_bouldin"]):
            birch.setdefault(path, []).append(r)
    for path, rows in birch.items():

        def key(r):
            return (float(r["silhouette"]), -float(r["davies_bouldin"]))

        top = max(map(key, rows))
        tied = [r for r in rows if key(r) == top]
        common = {k: v for k, v in tied[0].items() if all(r[k] == v for r in tied)}
        cluster("birch", "tuned", common, path, "Sampled silhouette and DB")
        warn(
            data[G, "birch", "tuned"],
            f"Inferred from trials. {len(tied)} top rows. Confirm selected parameters.",
        )
    for t, m, stem in [
        (C, "logistic_regression", "logistic_regression_tuning_trials"),
        (R, "xgboost_regressor", "xgboost_tuning_trials"),
        (C, "decision_tree", "tuning_decision_tree_classification_trials"),
        (R, "decision_tree", "tuning_decision_tree_regression_trials"),
        (C, "svm_rbf", "tuning_svm_classification_trials"),
        (R, "svr_rbf", "tuning_svm_regression_trials"),
        (C, "xgboost", "xgboost_classification_trials_full"),
        (R, "catboost", "catboost_regression_trials_full"),
        (G, "kmeans", "kmeans_tuning_trials"),
        (G, "gmm", "gmm_tuning_results"),
        (G, "birch", "birch_tuning_results"),
        (G, "agglomerative", "agglomerative_tuning_trials"),
    ]:
        d = data[t, m, "tuned"]
        for r, path in read(stem):
            count = d.setdefault("trial_files", {})
            count[path] = count.get(path, 0) + 1
            if m == "logistic_regression" and r.get("rank_test_score") == "1":
                put(d, "search_cv", "ROC_AUC", r.get("mean_test_score"), path)
                put(d, "search_cv", "ROC_AUC_std", r.get("std_test_score"), path)
            if m == "xgboost_regressor" and r.get("rank") == "1":
                put(d, "search_cv", "MAE", r.get("mean_cv_MAE"), path)
                put(d, "search_cv", "MAE_std", r.get("std_cv_MAE"), path)
        if len(d.get("trial_files", {})) > 1:
            warn(d, "Multiple trial files. Verify which run to use.")
    leaders = {}
    for t, k in [(C, cm), (R, rm)]:
        rows = [d for d in data.values() if d["task"] == t]
        usable = [d for d in rows if d["validation"].get(k) is not None]
        high = t == C or k == "R2"
        top = (max if high else min)((d["validation"][k] for d in usable), default=None)
        winners = [d for d in usable if d["validation"][k] == top]
        leaders[t] = {
            "metric": k,
            "direction": "max" if high else "min",
            "split": "validation",
            "score": top,
            "coverage": f"{len(usable)}/{len(rows)}",
            "candidates": [{"model": d["model"], "config": d["config"]} for d in winners],
            "status": (
                "incomplete"
                if len(usable) < len(rows)
                else (
                    "review"
                    if any(d["warnings"] for d in rows)
                    else "tie" if len(winners) > 1 else "validation leader"
                )
            ),
        }
    leaders[G] = {
        "status": "not ranked",
        "reason": "Different evaluation samples. Compare on identical rows and preprocessing before ranking.",
    }
    for d in data.values():
        unsup = d["task"] == G
        d["status"] = (
            "review"
            if d["warnings"]
            else (
                "available"
                if any(x is not None for x in d["internal" if unsup else "validation"].values())
                else "missing"
            )
        )
        d["test_status"] = (
            "not applicable"
            if unsup
            else "recorded" if any(x is not None for x in d["test"].values()) else "not available"
        )
    return {
        "generated_utc": datetime.now(UTC).isoformat(),
        "catalog": catalog,
        "comparison_sources": selection,
        "notes": [
            "18 primary entries. Separate regression comparison experiments excluded.",
            "cv = reported evaluation CV. search_cv = tuning search score. Empty means unavailable.",
            "Validation leaders are for review only. Check matching splits, features, versions and artifacts before deployment.",
        ],
        "warnings": sorted(alerts),
        "leaders": leaders,
        "rows": list(data.values()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--classification-metric", choices=metrics[C], default="ROC_AUC")
    ap.add_argument("--regression-metric", choices=metrics[R], default="MAE")
    opt = ap.parse_args()
    result = collect(opt.root, opt.classification_metric, opt.regression_metric)
    out = opt.output or opt.root / "outputs/dashboard/model_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=out.parent, delete=False, encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    os.replace(f.name, out)
    print(out)
    print(json.dumps(result["comparison_sources"], indent=2))
    print(json.dumps(result["leaders"], indent=2))
    for r in result["rows"]:
        if r["status"] != "available":
            print(r["task"], r["model"], r["config"], r["status"], r["warnings"])
    for msg in result["warnings"]:
        print(msg)
