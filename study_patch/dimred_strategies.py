"""Four-way PCA / LDA study. Run:  python main.py dimred-study [--task ...] [--quick]   (`python main.py dimred` first gives the cross-validated k; otherwise the variance rule is used)

For every model the SAME train / validation protocol (time-ordered CV inside train, score on validation, never the test set) is applied to:

  baseline            default hyper-parameters, original features
  tuned_original      hyper-parameters tuned on the original features (reference: the "tune" step of strategies 2 and 4)
  tune_then_reduce    (2) tuned parameters from the line above, then PCA / LDA added WITHOUT searching again
  reduce_then_tune    (3) PCA / LDA first, then a full hyper-parameter search on the reduced features
  tune_reduce_tune    (4) tuned parameters -> PCA / LDA -> a second, local search around the first optimum, because reducing the
                          features moves the best settings

Leakage: every reducer lives inside a Pipeline, so it is re-fitted on each training fold. Searches use only the training set.
Output: dimred_strategies_<task>.csv (moved to outputs/tables/dimensionality_reduction by organize_outputs.py)
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, ParameterGrid

from src.common import ROOT, save_table
from src.data.splitting import cv_splitter
from src.evaluation.dimred_experiments import _data, explained_variance_report, min_fold_width
from src.evaluation.runner import build_pipeline
from src.features.builders import feature_lists
from src.features.dimred import build_dimred_pipeline
from src.tuning.svm_tuning import evaluate

HGB = {"model__learning_rate": [0.05, 0.1], "model__max_depth": [None, 6], "model__max_leaf_nodes": [15, 31]}
GRIDS = {"classification": {"logistic_regression": {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},
                            "hist_gradient_boosting": HGB},
         "regression": {"hist_gradient_boosting": HGB}}           # models without a grid (linear regression) have nothing to tune
SCORING = {"classification": "roc_auc", "regression": "neg_mean_absolute_error"}
HEADLINE = {"classification": ["val_ROC_AUC", "val_PR_AUC", "val_F1"], "regression": ["val_MAE", "val_R2"]}


def _k(task, cfg, Xtr, ytr):
    """Number of PCA components: the cross-validated choice from `main.py dimred` if it exists, else the variance rule from config."""
    f = next((ROOT / "outputs").rglob(f"pca_k_selection_{task}.json"), None)
    if f is not None:
        return int(json.loads(f.read_text())["final_k"])
    print(f"  [study] no pca_k_selection_{task}.json yet: using the {cfg['dimred']['k_variance_level']:.0%} variance rule "
          f"(run `python main.py dimred --task {task}` for the cross-validated choice)", flush=True)
    cum, _ = explained_variance_report(task, cfg, Xtr, ytr, "_study")
    return int(min(np.searchsorted(np.asarray(cum), cfg["dimred"]["k_variance_level"]) + 1, min_fold_width(task, cfg, Xtr, ytr)))


def _refine(best, grid):
    """Local grid around the first optimum: numeric values x0.5, x1, x2; non-numeric parameters keep their full option list."""
    out = {}
    for name, v in best.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            c = {v * 0.5, v, v * 2}
            out[name] = sorted({max(1, int(round(x))) for x in c}) if isinstance(v, int) else sorted(c)
        else:
            out[name] = list(grid[name])
    return out


def _search(pipe, grid, task, Xtr, ytr, cv):
    if not grid:
        return {}, 0.0, 0
    t0 = time.perf_counter()
    gs = GridSearchCV(pipe, grid, scoring=SCORING[task], cv=cv, refit=False, n_jobs=1).fit(Xtr, ytr)
    return gs.best_params_, time.perf_counter() - t0, len(ParameterGrid(grid))


def run_strategies(task, ctx, cfg, quick=False):
    suffix = "_quick" if quick else ""
    Xtr, ytr, Xva, yva = _data(task, ctx, cfg, 4000 if quick else None)
    cv, cols, k = cv_splitter(cfg), feature_lists(cfg, task), _k(task, cfg, Xtr, ytr)
    reducers = [("pca", k)] + ([("lda", 1)] if task == "classification" else [])
    rows = []

    def add(model, pipe, reducer, n_comp, strategy, params, secs, n_cand):
        row, _ = evaluate(task, pipe, Xtr, ytr, Xva, yva, cv, f"{strategy} | {reducer}",
                          {"model": model, "reducer": reducer, "n_components": n_comp, "strategy": strategy,
                           "best_params": json.dumps(params, default=str), "search_time_s": secs, "n_candidates": n_cand})
        rows.append(row)
        print(f"  [study] {task}: {model:24s} {reducer:4s} {strategy:18s} {HEADLINE[task][0]}={row[HEADLINE[task][0]]:.4f}", flush=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for model in cfg["dimred"]["models"][task]:
            grid = {p: v[:2] for p, v in GRIDS[task].get(model, {}).items()} if quick else dict(GRIDS[task].get(model, {}))
            orig = lambda: build_pipeline(task, model, cfg, columns=cols)
            add(model, orig(), "-", "-", "baseline", {}, 0.0, 0)
            p0, s0, n0 = _search(orig(), grid, task, Xtr, ytr, cv)
            add(model, orig().set_params(**p0), "-", "-", "tuned_original", p0, s0, n0)
            for r, kk in reducers:
                red = lambda: build_dimred_pipeline(task, model, r, kk, cfg)
                add(model, red().set_params(**p0), r, kk, "tune_then_reduce", p0, s0, 0)
                p3, s3, n3 = _search(red(), grid, task, Xtr, ytr, cv)
                add(model, red().set_params(**p3), r, kk, "reduce_then_tune", p3, s3, n3)
                p4, s4, n4 = _search(red(), _refine(p0, grid) if grid else {}, task, Xtr, ytr, cv)
                add(model, red().set_params(**p4), r, kk, "tune_reduce_tune", p4, s0 + s4, n4)
    df = pd.DataFrame(rows)
    for h in HEADLINE[task]:                                              # change versus the model's own baseline
        df[f"delta_{h}"] = df[h] - df.model.map(df[df.strategy == "baseline"].set_index("model")[h])
    lead = ["task", "model", "reducer", "n_components", "strategy", "best_params", "search_time_s", "n_candidates"]
    save_table(df[lead + [c for c in df.columns if c not in lead]].round(4), cfg, f"dimred_strategies_{task}{suffix}", index=False)
    return df
