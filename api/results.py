"""Read-only dashboard catalog. Results are discovered on every request; no training or test access."""
import json
import re
from pathlib import Path

import pandas as pd


def records(path):
    # JSON-safe numbers and nulls, including NaN / infinity.
    return json.loads(pd.read_csv(path).to_json(orient="records"))


def locate(root, name):
    """Support both freshly written flat outputs and organized output paths."""
    root = root.resolve()
    candidate = (root / name).resolve()
    if root not in candidate.parents:
        return None
    # Flat copy is newest while a command is running; otherwise exact path.
    flat = root / candidate.name
    if flat.is_file():
        return flat
    if candidate.is_file():
        return candidate
    found = sorted(root.rglob(candidate.name))
    return found[0] if len(found) == 1 else None


def model_key(name, task):
    name = str(name).lower().strip().replace("-", "_").replace(" ", "_")
    name = re.sub(r"^(classification|regression|clustering|cls|reg)_", "", name)
    name = re.sub(r"_(baseline|tuned|untuned|best|full|quick)$", "", name)
    # Some tuning scripts save task suffixes instead of task prefixes.
    if name == "catboost_regression" and task == "regression":
        name = "catboost"
    if name == "xgboost_classification" and task == "classification":
        name = "xgboost"
    if name in ("svm", "svm_rbf", "svc", "svc_rbf") and task == "classification":
        return "svm_rbf"
    if name in ("svm", "svr", "svr_rbf", "svm_rbf") and task == "regression":
        return "svr_rbf"
    if name in ("xgboost", "xgb", "xgboost_regressor") and task == "regression":
        return "xgboost_regressor"
    return name



def task_for(path):
    n = path.stem.lower()
    parts = [p.lower() for p in path.parts]

    # Identify XGBoost regression outputs explicitly
    if n.startswith((
        "xgboost_regressor",
        "xgboost_tuned_results",
        "xgboost_tuning_trials"
    )):
        return "regression"

    # Logistic Regression is a classifier
    if n.startswith("logistic_regression"):
        return "classification"

    # Identify task from filename first
    if "classification" in n:
        return "classification"

    if "regression" in n:
        return "regression"

    if "clustering" in n:
        return "clustering"

    if n.startswith(("agglomerative", "birch", "gmm", "kmeans")):
        return "clustering"

    # Use folder name only as a fallback
    for task in ("classification", "regression", "clustering"):
        if task in parts:
            return task

    return None


def file_model(n, task):
    for prefix, model in (("logistic_regression", "logistic_regression"), ("decision_tree", "decision_tree"),
                          ("tuning_decision_tree", "decision_tree"), ("tuned_decision_tree", "decision_tree"),
                          ("tuning_svm", "svm"), ("svm_kernel", "svm"), ("xgboost", "xgboost"),
                          ("catboost", "catboost"), ("kmeans", "kmeans"), ("birch", "birch"),
                          ("gmm", "gmm"), ("agglomerative", "agglomerative")):
        if n.startswith(prefix):
            return model_key(model, task)
    return None


def catalog(tab, artifacts):
    entries = {}
    searches = []
    errors = []

    def entry(task, model):
        key = model_key(model, task)
        return entries.setdefault((task, key), dict(task=task, key=key, baseline=[], tuned=[], best=[], train=[], artifacts=[]))

    # Restrict to model outputs. Ignore data analysis, leakage and reduction experiments.
    paths = sorted(tab.rglob("*.csv")) + sorted(tab.rglob("*.json"))
    flat_names = {p.name for p in paths if p.parent == tab}
    for path in paths:
        if path.parent != tab and path.name in flat_names:
            continue
        n = path.stem.lower()
        task = task_for(path.relative_to(tab))
        if not task or any(x in path.parts for x in ("leakage", "data_analysis", "dimensionality_reduction", "seasonal_analysis")):
            continue
        source = path.relative_to(tab).as_posix()
        if n.startswith(("confusion_matrix", "final_test_results", "svm_kernel")):
            continue
        try:
            if path.suffix == ".json":
                if "best" not in n and "chosen" not in n:
                    continue
                data = json.loads(path.read_text(encoding="utf-8"))
                key = data.get("model") or data.get("chosen_model") or file_model(n, task)
                if key:
                    entry(task, key)["best"].append(dict(source=source, data=data))
                continue
            is_train = n.startswith("train_scores_")
            is_trial = ("trial" in n or "k_sweep" in n or n.endswith(("gmm_tuning_results", "birch_tuning_results")))
            is_result = (n.startswith(("baseline_", "tuned_", "baseline_vs_tuned_")) or
                         n.endswith(("_baseline_results", "_tuned_results", "_comparison")))
            if not (is_train or is_trial or is_result):
                continue
            rows = records(path)
            if is_trial:
                if not rows:
                    continue
                # A shared search file can contain several model families.
                keys = sorted({model_key(r["model"], task) for r in rows if r.get("model")}) or [file_model(n, task)]
                for key in keys:
                    if not key:
                        continue
                    entry(task, key)
                    subset = [r for r in rows if not r.get("model") or model_key(r["model"], task) == key]
                    searches.append(dict(task=task, model=key, source=source, rows=subset))
                continue
            for row in rows:
                if str(row.get("status", "ok")).lower() != "ok":
                    continue
                key = row.get("algorithm") or row.get("model") or file_model(n, task)
                if not key:
                    continue
                e = entry(task, key)
                if is_train:
                    e["train"].append(dict(source=source, data=row))
                    continue
                if not any(k.startswith(("val_", "cv_", "mean_cv_")) or k in ("silhouette", "davies_bouldin") for k in row):
                    continue
                kind = str(row.get("kind") or row.get("config") or n).lower()
                variant = "baseline" if ("untuned" in kind or "baseline" in kind and "tuned" not in kind.replace("untuned","")) else "tuned" if "tuned" in kind else "baseline"
                # Direct comparison tables identify each variant in their rows.
                if row.get("model") in ("baseline", "tuned") and row.get("algorithm"):
                    variant = row["model"]
                e[variant].append(dict(source=source, data=row))
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            errors.append(f"{source}: {exc}")
        # Display GMM baseline and tuned results
    for search in searches:
        if search["task"] != "clustering" or search["model"] != "gmm":
            continue

        if Path(search["source"]).stem != "gmm_tuning_results":
            continue

        e = entry("clustering", "gmm")

        for row in search["rows"]:
            result = {
                "source": search["source"],
                "data": row
            }

            if (
                not e["baseline"]
                and row.get("n_components") == 2
                and row.get("covariance_type") == "diag"
            ):
                e["baseline"].append(result)

            if (
                not e["tuned"]
                and str(row.get("selected")).lower() == "true"
            ):
                e["tuned"].append(result)
                
    for a in artifacts:
        if a.get("task"):
            entry(a["task"], a["id"])["artifacts"].append(a)
    # Prefer explicit paired experiments, then ordinary baseline / tuned summaries.
    for e in entries.values():
        for variant in ("baseline", "tuned"):
            e[variant].sort(key=lambda x: (not Path(x["source"]).name.startswith("baseline_vs_tuned_"),
                                           "comparison" in x["source"], x["source"]))
    return dict(models=sorted(entries.values(), key=lambda x:(x["task"], x["key"])),
                searches=searches, warnings=errors)
