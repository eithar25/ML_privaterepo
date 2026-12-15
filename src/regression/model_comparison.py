"""ADR regression: one comparison table for the eligible models, untuned vs Optuna-tuned, plus the
Random Forest regressor that is the assigned model.

Run it from the project folder (this is the only entry point; nothing is run from a loose script):

    python main.py compare                       # full run, ranked on MAE (default)
    python main.py compare --metric r2           # the same run, ranked on R2
    python main.py compare --models random_forest
    python main.py compare --fast                # smoke test: 1 trial per model, written as *_fast files
    python main.py compare --no-year             # the same comparison on the 18 shared inputs
    python main.py compare --cleanup-old         # list what the OLD nonlinear script left behind

WHAT THIS COMPARISON ANSWERS
  1. For each eligible model: how much does Optuna tuning change it? Every model gets TWO rows on
     the same folds - an untuned row (library defaults for the settings that get tuned) and a
     tuned row (best Optuna trial) - so "what tuning bought" is visible instead of assumed. The
     assigned Random Forest is one of those eligible models: it gets a before row and an after row
     like every other candidate, not a side diagnostic.
  2. Which eligible model is the best on the training folds, and does it actually beat the current
     LinearRegression (OLS) benchmark? Those are two separate questions and are reported separately.

WHO OWNS WHAT (the team split, so this work adds a model instead of repeating one)
  Mariam  random_forest            her assigned regression model - ELIGIBLE, untuned row + tuned row
          mlp classifier           her classification model (cancellation) - a different task
  Farida  decision_tree            taken
  Rana    xgboost_regressor        taken
  Gannah  catboost                 taken - NOT eligible here: it is never run and never enters the pick
  Eithar  svr_rbf                  taken
  benchmarks here
          linear_regression        Mariam's current ADR model (OLS, with the arrival year)
          hist_gradient_boosting   the team's boosting baseline, unmodified settings
  other eligible candidates
          ridge, elastic_net, huber   regularised linear fits (different from OLS)
          knn                         distance based, no global function at all
          mlp                         neural network; the team has no neural regressor
  opt-in only
          extra_trees              bagged trees - the SAME FAMILY as the assigned Random Forest, so
                                   it adds no family to the deliverable. Run it with
                                   `--models extra_trees` only if a second bagged-tree row is wanted.

THE RANDOM FOREST: WHAT IS SEARCHED, AND WHY
  Fixed for BOTH rows, so the two rows differ only in what Optuna is allowed to move:
  200 trees, bootstrap=True, n_jobs=-1, random_state=seed, and the project's own tree preprocessing
  (median impute + one-hot; no scaling and no winsorising, because a split does not care about scale).
  200 is a cost/stability choice, not a tuning gain: past a few hundred trees the forest's prediction
  barely moves, so the tree count is held fixed and --rf-trees only exists to make a quick check faster.
  Searched by Optuna (10 trials by default, each scored on the project's 4 chronological folds):
    max_features       sqrt | 0.3 | 0.5   the dominant knob. With 19 inputs the library default 1.0
                                          uses every feature at every split, so the trees come out
                                          almost identical and averaging them buys little.
    min_samples_leaf   1..16 (log)        ADR is noisy; a leaf holding one or two bookings memorises
                                          the expensive tail instead of averaging it
    min_samples_split  2..20              how much a node must hold before it may split again
    max_depth          None | 20 | 30     None grows each tree until its leaves are pure
    max_samples        None | 0.7         bootstrap fraction; below 1 decorrelates the trees further
  The untuned row is the same 200-tree forest with those five settings at their library defaults
  (max_features=1.0, min_samples_leaf=1, min_samples_split=2, max_depth=None, max_samples=None).
  The tuned row is used as the model's result only if it actually beat the untuned row on the same
  folds; otherwise the untuned row carries forward. The Random Forest is also checked fold by fold
  against OLS, and that paired table is printed.

THE PROTOCOL (identical for every row of the table)
  - The project's own data pipeline and split: train = arrivals before val_start, validation = the
    val_start..test_start window, and the FINAL TEST SET STAYS LOCKED (it is never read here).
  - Hyper-parameter search runs only inside the training period, on the project's own 4-fold
    chronological expanding-window CV. The whole preprocessing pipeline is refitted inside every
    fold, so no imputation value, winsorising limit, scaler mean or one-hot level is learned from
    the block being scored.
  - Every row gets the same 19 booking-time inputs: the project's 18 regression inputs plus
    ArrivalDateYear. Validation is REPORTING ONLY: it never chooses a model or a trial.
  - The selection metric is one flag: --metric mae (default) or --metric r2. It sets the Optuna
    objective AND the ranking, and both metrics plus RMSE are printed for every row either way.

THE ARRIVAL YEAR - THE ONE INPUT THE PROJECT DOES NOT SHARE
  The arrival-year add-on gives ArrivalDateYear to the project's LinearRegression model only
  (`tasks.regression.model_additions` in config.yaml); every other model in the project still gets
  the 18 regression inputs. This comparison runs EVERY row on the same 19 inputs, so a candidate is
  measured on exactly what OLS is measured on. --no-year re-runs the identical comparison on the 18
  inputs the project gives its non-linear models; it writes its own *_no_year tables and its own
  Optuna studies, so the two input sets never mix in one table and the 19-input tables are never
  overwritten by an 18-input run.

WHERE THE RESULTS GO (the project's own output layout)
  outputs/tables/baseline_regression_<metric>_comparison.csv     one row per model and row (untuned/tuned/benchmark)
  outputs/tables/baseline_regression_<metric>_trials.csv         every Optuna trial
  outputs/tables/baseline_regression_<metric>_chosen.json        the pick, the benchmark gap, the protocol
  outputs/tables/validation_by_month_regression_<metric>.csv     validation MAE/RMSE/R2 per month
  outputs/optuna_adr_<metric>.db                                 resumable Optuna storage (one file per metric)
  `python organize_outputs.py` then files the tables under outputs/tables/models/regression and
  outputs/tables/seasonal_analysis, exactly like every other command's output.

WHAT IT DOES NOT CHANGE
  No project file is edited, no default model is replaced, no existing table is overwritten: rows
  from an earlier run of the same metric and the same inputs are kept in the table, and the
  `objective` and `inputs_n` columns say which protocol a row belongs to. The test set is untouched.

HOW LONG IT TAKES (measured on the project data: 32,806 training rows, 19 inputs, 4 folds)
  Per-trial cost differs a lot by family: ridge ~1 s, elastic_net ~3 s, huber ~5 s, random_forest
  ~10-25 s, knn ~17 s, mlp ~35 s per trial (4 folds each, timed on one CPU core). The Random Forest
  alone with the default 10 trials takes about 3 minutes there; --fast takes about 5 minutes for the
  whole list, and a full run with all the default budgets is about 13-15 minutes. n_jobs=-1 makes the
  forest rows faster on a multi-core laptop. Raise --trials for a deeper search.
"""
from __future__ import annotations

import json
import shutil
import time
import warnings

import numpy as np
import pandas as pd

import optuna
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import ElasticNet, HuberRegressor, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.common import ROOT, save_table, set_seed
from src.data.splitting import cv_splitter
from src.evaluation.metrics import regression_metrics
from src.features.builders import assert_no_forbidden, feature_lists
from src.output_layout import table_path
from src.preprocessing.pipelines import make_preprocessor

TASK = "regression"
YEAR_COLUMN = "ArrivalDateYear"
DEFAULT_JOBS = -1
DEFAULT_RF_TREES = 200          # fixed tree count for both Random Forest rows (before and after)

# metric id -> (direction, label, how the score is read)
METRICS = {
    "mae": ("minimize", "mean CV MAE", "average euros off per night, lower is better"),
    "r2": ("maximize", "mean CV R2", "share of the price variation explained, higher is better"),
}


# ------------------------------------------------------------------------------------------- inputs
def feature_columns(cfg, with_year):
    """The project's regression inputs, plus the arrival year when requested.

    Uses the project's own feature builder. When the arrival-year add-on is applied it returns that
    model's list (18 + ArrivalDateYear); otherwise the shared 18 and the year is appended here. The
    project's leakage guard runs on the result either way, so a forbidden column cannot get in.
    """
    note = "feature_lists (arrival-year add-on not applied)"
    try:
        from src.features.builders import model_feature_lists      # present after the add-on
        num, cat = model_feature_lists(cfg, TASK, "linear_regression")
        note = "model_feature_lists (arrival-year add-on applied)"
    except Exception:
        num, cat = feature_lists(cfg, TASK)
        if with_year and YEAR_COLUMN not in num:
            num = list(num) + [YEAR_COLUMN]
    if not with_year:
        num = [c for c in num if c != YEAR_COLUMN]
    try:
        assert_no_forbidden(cfg, TASK, list(num) + list(cat))
    except ValueError as exc:
        print(f"  WARNING: the project's leakage guard refused the input list ({exc}); dropping the year")
        num = [c for c in num if c != YEAR_COLUMN]
    return list(num), list(cat), note


# ------------------------------------------------------------------------------------ model builders
# Every builder takes one parameter dict and returns a fresh estimator. `scale` says which
# preprocessing branch the project uses for that family (src/preprocessing/pipelines.py): scaled
# inputs for linear / distance / neural, plain impute + one-hot for trees.
def build_ridge(p, seed):
    return Ridge(alpha=p["alpha"], random_state=seed)


def build_elastic_net(p, seed):
    return ElasticNet(alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=5000, random_state=seed)


def build_huber(p, seed):
    # Robust linear fit: squares the error inside epsilon, takes absolute values outside it, so a
    # handful of very expensive bookings cannot drag the whole line the way they drag OLS.
    return HuberRegressor(epsilon=p["epsilon"], alpha=p["alpha"], max_iter=300)


def build_knn(p, seed):
    return KNeighborsRegressor(n_neighbors=p["n_neighbors"], weights=p["weights"], p=p["p"],
                               n_jobs=p.get("jobs", DEFAULT_JOBS))


def build_mlp(p, seed):
    net = MLPRegressor(
        hidden_layer_sizes=tuple(p["hidden_layer_sizes"]), alpha=p["alpha"],
        learning_rate_init=p["learning_rate_init"], batch_size=p["batch_size"],
        activation="relu", solver="adam", max_iter=400, early_stopping=True,
        n_iter_no_change=12, validation_fraction=0.1, random_state=seed)
    # ADR has a mean near 100 and a spread near 40; a network needs a unit-scale target. The same
    # wrapper the project's SVR module uses, so predictions are converted back to euros.
    return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())


def build_random_forest(p, seed):
    # The assigned regressor. The tree count is FIXED for both rows (untuned and tuned), so the
    # before/after difference comes only from the five settings Optuna is allowed to move.
    return RandomForestRegressor(
        n_estimators=p.get("trees", DEFAULT_RF_TREES), max_features=p["max_features"],
        min_samples_leaf=p["min_samples_leaf"], min_samples_split=p["min_samples_split"],
        max_depth=p["max_depth"], max_samples=p["max_samples"],
        bootstrap=True, n_jobs=p.get("jobs", DEFAULT_JOBS), random_state=seed)


def build_extra_trees(p, seed):
    return ExtraTreesRegressor(
        n_estimators=p["n_estimators"], max_features=p["max_features"],
        min_samples_leaf=p["min_samples_leaf"], min_samples_split=p["min_samples_split"],
        max_depth=p["max_depth"], bootstrap=False, n_jobs=p.get("jobs", DEFAULT_JOBS), random_state=seed)


# --------------------------------------------------------------------------------------- search space
# The literal space is printed before each search starts, so nothing about the search is hidden.
def space_ridge(t):
    return {"alpha": t.suggest_float("alpha", 1e-3, 1e3, log=True)}


def space_elastic_net(t):
    return {"alpha": t.suggest_float("alpha", 1e-4, 1e1, log=True),
            "l1_ratio": t.suggest_float("l1_ratio", 0.05, 1.0)}


def space_huber(t):
    return {"epsilon": t.suggest_float("epsilon", 1.05, 2.0),
            "alpha": t.suggest_float("alpha", 1e-6, 1e0, log=True)}


def space_knn(t):
    return {"n_neighbors": t.suggest_int("n_neighbors", 10, 200, log=True),
            "weights": t.suggest_categorical("weights", ["uniform", "distance"]),
            "p": t.suggest_categorical("p", [1, 2])}


def space_mlp(t):
    return {"hidden_layer_sizes": t.suggest_categorical(
                "hidden_layer_sizes", [(64,), (128,), (64, 32), (128, 64), (256, 128)]),
            "alpha": t.suggest_float("alpha", 1e-6, 1e-1, log=True),
            "learning_rate_init": t.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
            "batch_size": t.suggest_categorical("batch_size", [128, 256, 512])}


def space_random_forest(t):
    # The five settings that actually change a random forest's fit on one-hot-heavy inputs. The tree
    # count is deliberately NOT searched: more trees only lowers the averaging noise, it does not
    # change what the forest can represent, so it would spend trials on a knob that cannot overfit.
    return {"max_features": t.suggest_categorical("max_features", ["sqrt", 0.3, 0.5]),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 16, log=True),
            "min_samples_split": t.suggest_int("min_samples_split", 2, 20),
            "max_depth": t.suggest_categorical("max_depth", [None, 20, 30]),
            "max_samples": t.suggest_categorical("max_samples", [None, 0.7])}


def space_extra_trees(t):
    return {"n_estimators": t.suggest_categorical("n_estimators", [200, 400]),
            "max_features": t.suggest_categorical("max_features", ["sqrt", 0.5]),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 16, log=True),
            "min_samples_split": t.suggest_int("min_samples_split", 2, 20),
            "max_depth": t.suggest_categorical("max_depth", [None, 20, 30])}


# -------------------------------------------------------------------------------------- model registry
# "untuned" is the same estimator with the TUNED SETTINGS AT THEIR LIBRARY DEFAULTS and the same fixed
# training settings the tuned row uses (max_iter, early stopping, target scaling, random_state). So the
# untuned and tuned rows differ in exactly the settings Optuna is allowed to move - nothing else.
CANDIDATES = {
    "random_forest": {
        "family": "bagged decision trees (random feature subsets per split)",
        "owner": "Mariam - the assigned regression model",
        "why": "averages many deep trees grown on bootstrap samples, so it can bend to nonlinear price "
               "patterns without any global functional form",
        "scale": False, "trials": 10, "build": build_random_forest, "space": space_random_forest,
        "untuned": {"max_features": 1.0, "min_samples_leaf": 1, "min_samples_split": 2,
                    "max_depth": None, "max_samples": None},
        "untuned_note": "sklearn defaults for the tuned settings: max_features=1.0 (every feature at every "
                        "split), min_samples_leaf=1, min_samples_split=2, max_depth=None, max_samples=None; "
                        "200 trees fixed for both rows",
    },
    "ridge": {
        "family": "regularised linear (L2)",
        "why": "same linear form as OLS but the coefficients are shrunk, so many one-hot country/agent levels cannot overfit",
        "scale": True, "trials": 15, "build": build_ridge, "space": space_ridge,
        "untuned": {"alpha": 1.0},
        "untuned_note": "sklearn default alpha=1.0",
    },
    "elastic_net": {
        "family": "regularised linear (L1+L2)",
        "why": "can drop useless one-hot levels entirely (L1 part) while still shrinking the rest",
        "scale": True, "trials": 15, "build": build_elastic_net, "space": space_elastic_net,
        "untuned": {"alpha": 1.0, "l1_ratio": 0.5},
        "untuned_note": "sklearn defaults alpha=1.0, l1_ratio=0.5",
    },
    "huber": {
        "family": "robust linear",
        "why": "penalises large residuals linearly, so a few very expensive bookings cannot tilt the fit",
        "scale": True, "trials": 12, "build": build_huber, "space": space_huber,
        "untuned": {"epsilon": 1.35, "alpha": 0.0001},
        "untuned_note": "sklearn defaults epsilon=1.35, alpha=0.0001",
    },
    "knn": {
        "family": "distance based",
        "why": "no global function at all: the price of a booking is the local average of similar bookings",
        "scale": True, "trials": 10, "build": build_knn, "space": space_knn,
        "untuned": {"n_neighbors": 5, "weights": "uniform", "p": 2},
        "untuned_note": "sklearn defaults n_neighbors=5, weights=uniform, p=2",
    },
    "mlp": {
        "family": "neural network",
        "why": "learns smooth nonlinear interactions; the team has no neural regressor (its MLP is the cancellation classifier)",
        "scale": True, "trials": 8, "build": build_mlp, "space": space_mlp,
        "untuned": {"hidden_layer_sizes": (100,), "alpha": 0.0001,
                    "learning_rate_init": 0.001, "batch_size": 200},
        "untuned_note": "sklearn defaults one hidden layer of 100, alpha=1e-4, learning rate 1e-3, batch 200",
    },
}

# Opt-in: a real model, but it belongs to a family a teammate already covers, so it is NOT in the
# default eligible list and it is labelled as such wherever it appears.
OPTIONAL = {
    "extra_trees": {
        "family": "bagged trees, random split points",
        "why": "randomised split points lower variance against a random forest, but it is the same bagged-tree family",
        "conflict": "same bagged-tree family as the assigned Random Forest - opt-in only (--models extra_trees), never in the default list",
        "scale": False, "trials": 10, "build": build_extra_trees, "space": space_extra_trees,
        "untuned": {"n_estimators": 100, "max_features": 1.0, "min_samples_leaf": 1,
                    "min_samples_split": 2, "max_depth": None},
        "untuned_note": "sklearn defaults n_estimators=100, max_features=1.0, fully grown",
    },
}

# Benchmarks: not eligible to be chosen, present so the table shows what the candidates are measured
# against on the same folds and the same validation window.
BENCHMARKS = {
    "linear_regression": {
        "family": "plain OLS (the current ADR model)",
        "scale": True, "build": lambda p, s: LinearRegression(),
        "note": "the current ADR model: OLS on the 19 inputs including the arrival year",
    },
    "hist_gradient_boosting": {
        "family": "boosted trees (the team's baseline)",
        "scale": False,
        "build": lambda p, s: HistGradientBoostingRegressor(early_stopping=False, random_state=s),
        "note": "the team's boosting model at its project settings",
    },
}

# Printed at the start so the eligibility rule is on the record, not just in this file's comments.
TEAM_TAKEN = [
    ("decision_tree", "Farida"),
    ("xgboost_regressor", "Rana"),
    ("catboost", "Gannah - not eligible here, never run and never in the pick"),
    ("svr_rbf", "Eithar"),
    ("hist_gradient_boosting", "the team baseline (kept here as a benchmark only)"),
    ("mlp classifier (cancellation)", "Mariam - her classification task, not a price regressor"),
]


# ---------------------------------------------------------------------------------------- evaluation
def _make_pipe(num, cat, cfg, scale, estimator):
    """Preprocessing is a pipeline step, so every fold refits it on that fold's training rows only."""
    return Pipeline([("pre", make_preprocessor(num, cat, cfg, scale, task=TASK)), ("model", estimator)])


def _cv_metrics(num, cat, cfg, scale, estimator, X, y, cv):
    """One model, chronological CV inside the training period. Returns per-fold MAE / RMSE / R2."""
    maes, rmses, r2s = [], [], []
    for tr, te in cv.split(X):
        pipe = _make_pipe(num, cat, cfg, scale, estimator)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        m = regression_metrics(y.iloc[te].to_numpy(), pipe.predict(X.iloc[te]))
        maes.append(m["MAE"])
        rmses.append(m["RMSE"])
        r2s.append(m["R2"])
    return maes, rmses, r2s


def _val_report(num, cat, cfg, scale, estimator, Xtr, ytr, Xva, yva):
    """Refit on the whole training period, then score the validation window. Reporting only."""
    t0 = time.perf_counter()
    pipe = _make_pipe(num, cat, cfg, scale, estimator)
    pipe.fit(Xtr, ytr)
    fit_time = time.perf_counter() - t0
    pred = pipe.predict(Xva)
    return regression_metrics(yva.to_numpy(), pred), pred, fit_time


def _row(name, kind, maes, rmses, r2s, metric, params=None, family="", why="", note="", tuned_on=""):
    row = {
        "model": name, "kind": kind, "family": family, "notes": note, "tuned_on": tuned_on,
        "cv_MAE_mean": float(np.mean(maes)), "cv_MAE_std": float(np.std(maes)),
        "cv_RMSE_mean": float(np.mean(rmses)),
        "cv_R2_mean": float(np.mean(r2s)), "cv_R2_std": float(np.std(r2s)),
        "best_params": json.dumps(params, sort_keys=True, default=str) if params else "",
        "why_it_is_distinct": why,
        "objective": metric, "inputs_n": 0,
    }
    for i, (a, b, c) in enumerate(zip(maes, rmses, r2s), start=1):
        row[f"cv_MAE_fold{i}"] = float(a)
        row[f"cv_RMSE_fold{i}"] = float(b)
        row[f"cv_R2_fold{i}"] = float(c)
    return row


def _score(row, metric):
    """The one number the ranking and the Optuna objective use, per metric."""
    return row["cv_MAE_mean"] if metric == "mae" else row["cv_R2_mean"]


def _better(a, b, metric):
    """True when score a beats score b under the chosen metric."""
    return a < b if metric == "mae" else a > b


def _gap(a, b, metric):
    """a - b in the metric's own units, signed so that POSITIVE always means 'a is better'."""
    return (b - a) if metric == "mae" else (a - b)


def _monthly_table(yva, dates, predictions, metric):
    """Validation MAE / RMSE / R2 per calendar month for every model in this run."""
    month = pd.Series(dates).dt.to_period("M").astype(str).to_numpy()
    rows = []
    for name, pred in predictions.items():
        for label in ["ALL validation"] + sorted(set(month)):
            mask = np.ones(len(month), bool) if label == "ALL validation" else (month == label)
            m = regression_metrics(yva.to_numpy()[mask], pred[mask])
            rows.append({"period": label, "model": name, "bookings": int(mask.sum()),
                         "MAE": round(m["MAE"], 3), "RMSE": round(m["RMSE"], 3), "R2": round(m["R2"], 4),
                         "objective": metric})
    return pd.DataFrame(rows)


def _tables_dir(cfg):
    path = ROOT / cfg["paths"]["outputs"] / "tables"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _merge_table(df, cfg, name, keys, tag):
    """Write a table, keeping rows from earlier runs of the SAME metric and SAME inputs only.

    Rows whose `objective` or `inputs_n` tag differs (an earlier MAE run, or an 18-input run) are
    dropped, so a table can never show a ranking that mixes two different protocols. The previous
    copy is read through the project's output layout, so rows survive `python organize_outputs.py`.
    """
    path = table_path(name, cfg)
    if path is not None:
        try:
            old = pd.read_csv(path)
            same = pd.Series(True, index=old.index)
            for k, v in tag.items():
                same &= (old[k].astype(str) == str(v)) if k in old else False
            old = old[same]
            if len(old):
                keep = old[~old.set_index(keys).index.isin(df.set_index(keys).index)]
                df = pd.concat([keep, df], ignore_index=True)
        except Exception as exc:
            print(f"    (existing {name}.csv could not be read: {type(exc).__name__}; it is rewritten)")
    save_table(df, cfg, name, index=False)
    return df


def _optuna_storage(cfg, metric):
    path = ROOT / cfg["paths"]["outputs"] / f"optuna_adr_{metric}.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + path.as_posix()


def _make_study(name, cfg, metric, direction, seed, fresh):
    """One Optuna study per model per metric, stored in outputs/optuna_adr_<metric>.db.

    The storage file is per metric, so MAE trials can never be reused under the R2 objective. As a
    second guard the study carries the metric and the direction it was built for: a study that
    disagrees with the current run is deleted and rebuilt instead of being silently continued.
    """
    storage = _optuna_storage(cfg, metric)
    try:
        if fresh:
            try:
                optuna.delete_study(study_name=name, storage=storage)
            except Exception:
                pass
        study = optuna.create_study(study_name=name, storage=storage, direction=direction,
                                    sampler=optuna.samplers.TPESampler(seed=seed),
                                    load_if_exists=not fresh)
        ok_direction = str(study.direction).upper().endswith(direction.upper())
        ok_metric = study.user_attrs.get("objective", metric) == metric
        if not (ok_direction and ok_metric):
            print(f"    (stored study '{name}' was built for a different objective -> discarded)")
            optuna.delete_study(study_name=name, storage=storage)
            study = optuna.create_study(study_name=name, storage=storage, direction=direction,
                                        sampler=optuna.samplers.TPESampler(seed=seed))
        study.set_user_attr("objective", metric)
        return study
    except Exception as exc:                                   # no sqlalchemy / read-only folder
        print(f"    (study storage unavailable: {type(exc).__name__}; the search is kept in memory)")
        return optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=seed))


def _probe_space(space_fn):
    """The literal search space, printed before a search starts (fixed dummy trial)."""
    class _Dummy:
        def suggest_categorical(self, name, choices):
            return list(choices)

        def suggest_int(self, name, low, high, log=False):
            return f"int[{low}..{high}{', log' if log else ''}]"

        def suggest_float(self, name, low, high, log=False):
            return f"float[{low}..{high}{', log' if log else ''}]"

    return space_fn(_Dummy())


def _fmt_row(r, score_label):
    return (f"cv {score_label} {_score(r, r['objective']):8.4f}   cv MAE {r['cv_MAE_mean']:7.3f}   "
            f"cv RMSE {r['cv_RMSE_mean']:7.3f}   cv R2 {r['cv_R2_mean']:7.4f}   |   "
            f"val MAE {r['val_MAE']:7.3f}   val RMSE {r['val_RMSE']:7.3f}   val R2 {r['val_R2']:7.4f}")


# ------------------------------------------------------------------------------- the old comparison
# Exact names only: no globbing, no prefix rules, nothing inferred. A file is moved only when its full
# relative path is on one of these lists AND it exists in the project.
LEGACY_SCRIPTS = ["adr_nonlinear_comparison.py", "adr_nonlinear_comparison.txt"]
LEGACY_TABLES = [
    "baseline_regression_nonlinear_comparison.csv",
    "baseline_regression_nonlinear_trials.csv",
    "baseline_regression_nonlinear_chosen.json",
    "validation_by_month_regression_nonlinear.csv",
]
# the flat tables folder, plus the group folders the project's own organize_outputs.py moves tables into
LEGACY_TABLE_DIRS = ["", "models/regression", "seasonal_analysis", "_other", "data_analysis"]
LEGACY_STUDIES = ["outputs/optuna_adr_nonlinear.db"]


def legacy_files(root):
    """Every file of the old nonlinear comparison that is still in the project, as exact paths."""
    found = []
    for rel in LEGACY_SCRIPTS:
        path = root / rel
        if path.is_file():
            found.append(path)
    for name in LEGACY_TABLES:
        for group in LEGACY_TABLE_DIRS:
            path = root / "outputs" / "tables" / group / name if group else root / "outputs" / "tables" / name
            if path.is_file():
                found.append(path)
    for rel in LEGACY_STUDIES:
        path = root / rel
        if path.is_file():
            found.append(path)
    return found


def cleanup_legacy(root, apply):
    """List, or move out of the project, exactly the files the previous nonlinear comparison wrote."""
    for must in ("main.py", "config.yaml", "src/features/builders.py"):
        if not (root / must).is_file():
            raise SystemExit(f"STOPPED: {root} does not look like the project folder (missing {must}). "
                             "Run this from the folder that contains main.py and config.yaml.")
    found = legacy_files(root)
    print("=" * 108)
    print("CLEANUP OF THE OLD NONLINEAR COMPARISON" + ("" if apply else "   (dry run: nothing is moved)"))
    print("=" * 108)
    if not found:
        print("  nothing from the old script is left in this project.")
        return 0
    for path in found:
        print(f"  {path.relative_to(root).as_posix()}")
    print()
    if not apply:
        print("  nothing above was touched. To move these files out of the project, run again with --apply.")
        return 0
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = root.parent / f"adr_old_comparison_backup_{stamp}"
    n = 1
    while backup.exists():
        n += 1
        backup = root.parent / f"adr_old_comparison_backup_{stamp}_{n}"
    for path in found:
        rel = path.relative_to(root)
        dest = backup / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(dest))
        print(f"  moved  {rel.as_posix()}")
    print()
    print(f"  {len(found)} file(s) moved to (nothing was deleted): {backup}")
    print("  to undo, copy them back into the project folder.")
    print("  the new outputs (baseline_regression_mae_* / baseline_regression_r2_*) were not touched.")
    return 0


# -------------------------------------------------------------------------------------------- main
def run_comparison(cfg, ctx, metric="mae", models=None, trials=-1, fast=False, with_year=True,
                   seed=None, jobs=DEFAULT_JOBS, rf_trees=DEFAULT_RF_TREES, fresh=False):
    """Run the comparison and write its four tables. Returns the summary dict that is also written as JSON.

    cfg and ctx come from main.py (load_config + build_context), so this command uses exactly the same
    data objects, split dates and preprocessing as every other command in the project.
    """
    if metric not in METRICS:
        raise SystemExit(f"unknown metric '{metric}'. Choose from: {', '.join(sorted(METRICS))}")
    direction, score_label, score_meaning = METRICS[metric]
    val_label = score_label.replace("mean CV ", "mean validation ")
    seed = cfg["project"]["seed"] if seed is None else seed
    set_seed(seed)

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    print("=" * 108)
    print("ADR REGRESSION - eligible models, untuned vs Optuna-tuned, ranked on the training folds only")
    print("=" * 108)
    print(f"selection metric : {score_label}  ({score_meaning})")
    print(f"optuna objective : {direction} the {score_label} of a "
          f"{cfg['split']['cv_folds']}-fold chronological CV inside the training period")
    print(f"optuna storage   : outputs/optuna_adr_{metric}.db  (one file per metric: no trial is reused "
          "under another objective)")
    print()
    print("ELIGIBILITY")
    for name, who in TEAM_TAKEN:
        print(f"  taken     {name:34s} {who}")
    for name, spec in CANDIDATES.items():
        print(f"  eligible  {name:34s} {spec['family']}")
        if spec.get("owner"):
            print(f"            {'':34s} {spec['owner']}")
    for name, spec in OPTIONAL.items():
        print(f"  opt-in    {name:34s} {spec['family']}")
        print(f"            {'':34s} {spec['conflict']}")
    for name, spec in BENCHMARKS.items():
        print(f"  benchmark {name:34s} {spec['family']}")
    print()

    sp = ctx.splits[TASK]
    num, cat, src_note = feature_columns(cfg, with_year=with_year)
    cols = num + cat
    target = cfg["tasks"][TASK]["target"]
    Xtr, ytr = sp.train[cols], sp.train[target]
    Xva, yva = sp.val[cols], sp.val[target]
    cv = cv_splitter(cfg)
    inputs_tag = f"{len(cols)} ({'with' if YEAR_COLUMN in num else 'no'} arrival year)"
    year_key = "year" if YEAR_COLUMN in num else "noyear"
    suffix = "" if YEAR_COLUMN in num else "_no_year"     # a --no-year run never overwrites the 19-input tables
    out = f"baseline_regression_{metric}{suffix}"
    if fast:
        # a smoke test must never replace a real row: every file it writes carries a _fast suffix
        out = f"{out}_fast"
        suffix = f"{suffix}_fast"

    print(f"project root      : {ROOT}")
    print(f"input columns     : {len(cols)}  (numeric {len(num)}, categorical {len(cat)})  from {src_note}")
    print(f"arrival year      : {'INCLUDED (' + YEAR_COLUMN + ')' if YEAR_COLUMN in num else 'not used (--no-year)'}"
          "   (every row here uses the same input list; the add-on gives the year to OLS only)")
    print(f"train rows        : {len(Xtr):,}  (arrivals before {cfg['split']['val_start']})")
    print(f"validation rows   : {len(Xva):,}  (REPORTING ONLY - never used to choose a model or a trial)")
    print(f"test rows         : {len(sp._test):,}  LOCKED - this command never reads them")
    print(f"CV                : {cv.get_n_splits()}-fold chronological expanding window inside train")
    print(f"optuna seed       : {seed}")
    print(f"old script files  : {len(legacy_files(ROOT))} still in the project (--cleanup-old lists them)")
    if fast:
        print("MODE              : --fast (1 trial per model) - a smoke test, NOT a result to quote")
        print("                    every file it writes carries a _fast suffix, so no result table is touched")
    print()

    results, trials_log, predictions = [], [], {}
    tag = {"objective": metric, "inputs_n": inputs_tag}
    common = dict(jobs=jobs, trees=rf_trees)

    # ---- benchmarks first: the yardstick every candidate is measured against
    print("-" * 108)
    print("BENCHMARKS (not eligible to be chosen)")
    print("-" * 108)
    for name, spec in BENCHMARKS.items():
        t0 = time.perf_counter()
        maes, rmses, r2s = _cv_metrics(num, cat, cfg, spec["scale"], spec["build"](dict(common), seed),
                                       Xtr, ytr, cv)
        m, pred, fit_time = _val_report(num, cat, cfg, spec["scale"], spec["build"](dict(common), seed),
                                        Xtr, ytr, Xva, yva)
        row = _row(name, "benchmark", maes, rmses, r2s, metric, family=spec["family"], note=spec["note"])
        row.update({f"val_{k}": v for k, v in m.items()})
        row["fit_time_s"] = fit_time
        results.append(row)
        predictions[name] = pred
        print(f"  {name:24s} {_fmt_row(row, score_label)}   ({time.perf_counter() - t0:.0f}s)")
    print()

    # ---- candidates: untuned row, then the Optuna search, on the identical folds
    registry = dict(CANDIDATES)
    registry.update(OPTIONAL)
    wanted = [n.strip() for n in (models or ",".join(CANDIDATES)).split(",") if n.strip()]
    unknown = [n for n in wanted if n not in registry]
    if unknown:
        raise SystemExit(f"unknown model(s) {unknown}. Choose from: {', '.join(registry)}")

    for name in wanted:
        spec = registry[name]
        kind = "eligible" if name in CANDIDATES else "opt-in (family already covered by a teammate)"
        n_trials = spec["trials"] if trials < 0 else trials
        if fast:
            n_trials = 1
        print("-" * 108)
        print(f"CANDIDATE {name}   ({spec['family']})   [{kind}]")
        if spec.get("owner"):
            print(f"  owner       : {spec['owner']}")
        print(f"  distinct from the team's models because it {spec['why']}")
        if spec.get("conflict"):
            print(f"  FAMILY NOTE : {spec['conflict']}")
        print(f"  untuned row : {spec['untuned_note']}")
        print(f"  search space: {json.dumps(_probe_space(spec['space']), default=str)}")
        if name == "random_forest":
            print(f"  trees       : {rf_trees} per forest, fixed for the untuned and the tuned row")
        print(f"  trial budget: {n_trials} Optuna trial{'s' if n_trials != 1 else ''}"
              f" x {cv.get_n_splits()} chronological folds inside train")
        print("-" * 108)

        # untuned row: the same estimator, the tuned settings left at their defaults
        untuned_params = dict(spec["untuned"])
        maes, rmses, r2s = _cv_metrics(num, cat, cfg, spec["scale"],
                                       spec["build"]({**common, **untuned_params}, seed), Xtr, ytr, cv)
        m, pred, fit_time = _val_report(num, cat, cfg, spec["scale"],
                                        spec["build"]({**common, **untuned_params}, seed), Xtr, ytr, Xva, yva)
        row_u = _row(name, "untuned", maes, rmses, r2s, metric, params=untuned_params,
                     family=spec["family"], why=spec["why"],
                     note=spec["untuned_note"] + (f"; {rf_trees} trees" if name == "random_forest" else ""))
        row_u.update({f"val_{k}": v for k, v in m.items()})
        row_u["fit_time_s"] = fit_time
        results.append(row_u)
        predictions[f"{name} [untuned]"] = pred
        print(f"  untuned  ->  {_fmt_row(row_u, score_label)}")

        def objective(trial, _spec=spec):
            params = _spec["space"](trial)
            t_maes, t_rmses, t_r2s = _cv_metrics(num, cat, cfg, _spec["scale"],
                                                 _spec["build"]({**common, **params}, seed), Xtr, ytr, cv)
            trial.set_user_attr("cv_MAE_mean", float(np.mean(t_maes)))
            trial.set_user_attr("cv_RMSE_mean", float(np.mean(t_rmses)))
            trial.set_user_attr("cv_R2_mean", float(np.mean(t_r2s)))
            trial.set_user_attr("cv_MAE_fold", [round(float(x), 4) for x in t_maes])
            trial.set_user_attr("cv_RMSE_fold", [round(float(x), 4) for x in t_rmses])
            trial.set_user_attr("cv_R2_fold", [round(float(x), 4) for x in t_r2s])
            print(f"    trial {trial.number:2d}  cv R2 {np.mean(t_r2s):7.4f}  cv MAE {np.mean(t_maes):7.3f}  "
                  f"cv RMSE {np.mean(t_rmses):7.3f}  {params}", flush=True)
            return float(np.mean(t_maes)) if metric == "mae" else float(np.mean(t_r2s))

        study_key = f"{metric}::{name}::{year_key}" + (f"::trees{rf_trees}" if name == "random_forest" else "")
        if fast:
            study_key += "::fast"        # a smoke test never adds a trial to the real study
        study = _make_study(study_key, cfg, metric, direction, seed, fresh)
        stored = len(study.trials)
        if stored:
            print(f"  resuming a stored study: {stored} trial(s) already in "
                  f"outputs/optuna_adr_{metric}.db")
        to_run = n_trials if fresh else max(0, n_trials - stored)
        if to_run != n_trials:
            print(f"  trial budget {n_trials} per model: {to_run} new trial(s) to run, "
                  f"{stored} stored trial(s) reused (--fresh starts from zero)")
        t0 = time.perf_counter()
        if to_run:
            study.optimize(objective, n_trials=to_run)
        search_time = time.perf_counter() - t0

        for tr in study.trials:
            trials_log.append({
                "model": name, "trial": tr.number, "state": str(tr.state),
                "score": tr.value, "objective": metric,
                "cv_MAE_mean": tr.user_attrs.get("cv_MAE_mean"),
                "cv_RMSE_mean": tr.user_attrs.get("cv_RMSE_mean"),
                "cv_R2_mean": tr.user_attrs.get("cv_R2_mean"),
                "params": json.dumps(tr.params, sort_keys=True, default=str),
            })

        best = study.best_trial
        params = dict(best.params)
        m, pred, fit_time = _val_report(num, cat, cfg, spec["scale"],
                                        spec["build"]({**common, **params}, seed), Xtr, ytr, Xva, yva)
        row_t = _row(name, "tuned", best.user_attrs["cv_MAE_fold"],
                     best.user_attrs["cv_RMSE_fold"], best.user_attrs["cv_R2_fold"], metric,
                     params=params, family=spec["family"], why=spec["why"],
                     note=f"Optuna best of {len(study.trials)} trial(s)"
                          + (f"; {rf_trees} trees" if name == "random_forest" else ""),
                     tuned_on=score_label)
        row_t.update({f"val_{k}": v for k, v in m.items()})
        row_t["fit_time_s"] = fit_time
        row_t["search_time_s"] = search_time
        results.append(row_t)
        predictions[f"{name} [tuned]"] = pred
        print(f"  tuned    ->  {_fmt_row(row_t, score_label)}   (best trial {best.number}, {search_time:.0f}s search)")
        winner = row_t if _better(_score(row_t, metric), _score(row_u, metric), metric) else row_u
        print(f"  this model's best row: {winner['kind']}  "
              f"({score_label} {_score(winner, metric):.4f} vs "
              f"{_score(row_u if winner is row_t else row_t, metric):.4f}; "
              f"tuning {'helped' if winner is row_t else 'did NOT help'})")
        print()

    # ---- the comparison table
    df = pd.DataFrame(results)
    lead = ["model", "kind", "family", "cv_MAE_mean", "cv_MAE_std", "cv_RMSE_mean", "cv_R2_mean", "cv_R2_std",
            "val_MAE", "val_RMSE", "val_R2", "tuned_on", "best_params", "notes",
            "why_it_is_distinct", "objective", "inputs_n", "fit_time_s", "search_time_s"]
    for c in lead:
        if c not in df:
            df[c] = np.nan
    fold_cols = sorted(c for c in df.columns if "_fold" in c)
    cols_out = lead + fold_cols
    df["inputs_n"] = inputs_tag
    records = [r for _, r in df.iterrows()]
    desc = metric == "r2"
    df = df.sort_values("cv_R2_mean" if desc else "cv_MAE_mean", ascending=not desc).reset_index(drop=True)

    print("=" * 108)
    print(f"COMPARISON - sorted by {score_label} (the selection metric); validation is reported, not used")
    print("=" * 108)
    show = ["model", "kind", "cv_MAE_mean", "cv_RMSE_mean", "cv_R2_mean", "val_MAE", "val_RMSE", "val_R2"]
    print(df[show].round(4).to_string(index=False))
    print()

    # ---- what tuning bought, model by model
    print("UNTUNED vs TUNED - same folds, same inputs, only the tuned settings differ")
    for name in wanted:
        u = df[(df.model == name) & (df.kind == "untuned")].iloc[0]
        t = df[(df.model == name) & (df.kind == "tuned")].iloc[0]
        change = _score(t, metric) - _score(u, metric)
        verdict = ("better" if _gap(_score(t, metric), _score(u, metric), metric) > 0
                   else ("worse" if _gap(_score(t, metric), _score(u, metric), metric) < 0 else "same"))
        print(f"  {name:14s} {score_label}: untuned {_score(u, metric):8.4f} -> tuned {_score(t, metric):8.4f}  "
              f"(change {change:+8.4f}, {verdict})   |   cv MAE {u['cv_MAE_mean']:.3f} -> {t['cv_MAE_mean']:.3f}"
              f"   cv R2 {u['cv_R2_mean']:.4f} -> {t['cv_R2_mean']:.4f}")
    print()

    # ---- the assigned model: Random Forest before/after tuning, and fold by fold against OLS
    if "random_forest" in wanted:
        rf_u = df[(df.model == "random_forest") & (df.kind == "untuned")].iloc[0]
        rf_t = df[(df.model == "random_forest") & (df.kind == "tuned")].iloc[0]
        rf_best = rf_t if _better(_score(rf_t, metric), _score(rf_u, metric), metric) else rf_u
        ols_row = df[df.model == "linear_regression"].iloc[0]
        rf_gain = _gap(_score(rf_t, metric), _score(rf_u, metric), metric)
        print("=" * 108)
        print("THE ASSIGNED RANDOM FOREST - before and after Optuna, same folds")
        print("=" * 108)
        print(f"  before (library defaults) : {score_label} {_score(rf_u, metric):8.4f}   cv MAE {rf_u['cv_MAE_mean']:.3f}"
              f"   cv RMSE {rf_u['cv_RMSE_mean']:.3f}   cv R2 {rf_u['cv_R2_mean']:.4f}"
              f"   | val MAE {rf_u['val_MAE']:.3f}")
        print(f"  after  (Optuna best)      : {score_label} {_score(rf_t, metric):8.4f}   cv MAE {rf_t['cv_MAE_mean']:.3f}"
              f"   cv RMSE {rf_t['cv_RMSE_mean']:.3f}   cv R2 {rf_t['cv_R2_mean']:.4f}"
              f"   | val MAE {rf_t['val_MAE']:.3f}")
        print(f"  tuning gain               : {rf_gain:+8.4f} {score_label} "
              f"({'tuning helped, the tuned row is the result' if rf_gain > 0 else 'tuning did not help, the untuned row is the result'})")
        print(f"  settings reported         : {json.dumps(json.loads(rf_best['best_params']), sort_keys=True)}")
        print(f"  this row vs OLS           : {score_label} {_score(rf_best, metric):.4f} vs {_score(ols_row, metric):.4f} "
              f"({'better' if _better(_score(rf_best, metric), _score(ols_row, metric), metric) else 'worse'} on the training folds)")
        print("  paired fold check (this row minus OLS; MAE negative = closer, R2 positive = explains more):")
        for i in range(1, cv.get_n_splits() + 1):
            print(f"    fold {i}:  MAE {rf_best.get(f'cv_MAE_fold{i}') - ols_row.get(f'cv_MAE_fold{i}'):+7.3f}"
                  f"   R2 {rf_best.get(f'cv_R2_fold{i}') - ols_row.get(f'cv_R2_fold{i}'):+7.4f}")
        print("  note: CatBoost is Gannah's model and is not eligible in this run, so it never competes "
              "with the forest.")
        print()

    # ---- per-model pick: the tuned row only wins if it actually beat its own untuned row
    picks = {}
    for name in wanted:
        u = df[(df.model == name) & (df.kind == "untuned")].iloc[0]
        t = df[(df.model == name) & (df.kind == "tuned")].iloc[0]
        picks[name] = t if _better(_score(t, metric), _score(u, metric), metric) else u
    eligible_picks = {k: v for k, v in picks.items() if k in CANDIDATES}
    pool = eligible_picks or picks
    chosen = sorted(pool.values(), key=lambda r: _score(r, metric), reverse=desc)[0]
    base = df[df.model == "linear_regression"].iloc[0]
    bench_rows = [r for r in records if r["kind"] == "benchmark"]
    best_bench = sorted(bench_rows, key=lambda r: _score(r, metric), reverse=desc)[0]
    strongest = sorted(records, key=lambda r: _score(r, metric), reverse=desc)[0]

    print("=" * 108)
    print("CHOSEN MODEL (chosen on the training folds only)")
    print("=" * 108)
    if not eligible_picks:
        print("  NOTE: only opt-in models were run, so the pick below is not from the default eligible list.")
    print(f"  model / row        : {chosen['model']}  [{chosen['kind']}]")
    print(f"  selection criterion: {'highest' if desc else 'lowest'} {score_label} of the "
          f"{cv.get_n_splits()}-fold chronological CV inside the training period")
    print("                       (validation was not used to choose; the test set is still locked)")
    if chosen["kind"] == "tuned":
        print(f"  chosen settings    : {json.dumps(json.loads(chosen['best_params']), sort_keys=True)}")
    else:
        print(f"  chosen settings    : {json.dumps(json.loads(chosen['best_params']), sort_keys=True)}"
              "   (untuned row: Optuna did not improve on these)")
    print(f"  training folds     : MAE {chosen['cv_MAE_mean']:.3f} +- {chosen['cv_MAE_std']:.3f}"
          f"   RMSE {chosen['cv_RMSE_mean']:.3f}   R2 {chosen['cv_R2_mean']:.4f} +- {chosen['cv_R2_std']:.4f}")
    print(f"  validation (report): MAE {chosen['val_MAE']:.3f}   RMSE {chosen['val_RMSE']:.3f}"
          f"   R2 {chosen['val_R2']:.4f}")
    print(f"  OLS benchmark      : training folds MAE {base['cv_MAE_mean']:.3f} / R2 {base['cv_R2_mean']:.4f}"
          f"   |   validation MAE {base['val_MAE']:.3f} / R2 {base['val_R2']:.4f}")
    print()
    print("  DOES IT ACTUALLY BEAT THE CURRENT MODEL?")
    if _better(_score(chosen, metric), _score(base, metric), metric):
        print(f"    training folds : YES - {score_label} {_score(chosen, metric):.4f} vs {_score(base, metric):.4f} for OLS")
    else:
        print(f"    training folds : NO - {score_label} {_score(chosen, metric):.4f} vs {_score(base, metric):.4f} for OLS."
              " Keep the linear model.")
    val_score = lambda r: r["val_MAE"] if metric == "mae" else r["val_R2"]   # noqa: E731
    if _better(val_score(chosen), val_score(base), metric):
        print(f"    validation     : agrees - {val_label} {val_score(chosen):.4f} vs {val_score(base):.4f} for OLS")
    else:
        print("    validation     : DISAGREES - worse than OLS on the validation window.")
        print("                     Do not claim a win from the training folds alone; check the per-month table.")
    if strongest["model"] != chosen["model"] or strongest["kind"] != chosen["kind"]:
        if strongest["kind"] == "benchmark":
            tag_line = "a benchmark, not an eligible candidate"
        elif strongest["model"] in OPTIONAL:
            tag_line = "opt-in family (a teammate already covers it), so it is not in the eligible list"
        else:
            tag_line = "not the pick above"
        print(f"    strongest row in the whole table: {strongest['model']} [{strongest['kind']}] "
              f"{score_label} {_score(strongest, metric):.4f} ({tag_line})")
    print(f"    best benchmark : {best_bench['model']} {score_label} {_score(best_bench, metric):.4f}")
    print()

    # ---- paired fold-by-fold check, the same rows in every fold
    print("PAIRED CHECK ON THE IDENTICAL FOLDS: the chosen model against OLS")
    print("  MAE: negative = the chosen model is closer.  R2: positive = the chosen model explains more.")
    for i in range(1, cv.get_n_splits() + 1):
        dmae = chosen.get(f"cv_MAE_fold{i}") - base.get(f"cv_MAE_fold{i}")
        dr2 = chosen.get(f"cv_R2_fold{i}") - base.get(f"cv_R2_fold{i}")
        print(f"  fold {i}:  MAE {dmae:+7.3f}   R2 {dr2:+7.4f}")
    print()

    # ---- per-month validation: does the ranking survive the season change?
    month_df = _monthly_table(yva, sp.val["ArrivalDate"], predictions, metric)
    month_df["inputs_n"] = inputs_tag
    month_name = f"validation_by_month_regression_{metric}{suffix}"
    month_df = _merge_table(month_df, cfg, month_name, ["model", "period"], tag)
    order = ["ALL validation"] + sorted(p for p in set(month_df.period) if p != "ALL validation")
    print("PER-MONTH VALIDATION MAE (reporting only: the ranking above was fixed on the training folds)")
    print(month_df.pivot(index="period", columns="model", values="MAE").reindex(order).round(2).to_string())
    print()

    # ---- write everything
    _merge_table(df[cols_out].round(6), cfg, f"{out}_comparison", ["model", "kind"], tag)
    _merge_table(pd.DataFrame(trials_log).round(6), cfg, f"{out}_trials", ["model", "trial"], tag)
    summary = {
        "metric": metric,
        "selection_criterion": f"{'highest' if desc else 'lowest'} {score_label} of the "
                               f"{cv.get_n_splits()}-fold chronological CV inside the training period",
        "chosen_model": chosen["model"],
        "chosen_row": chosen["kind"],
        "chosen_params": json.loads(chosen["best_params"]),
        "training_folds": {"MAE": round(float(chosen["cv_MAE_mean"]), 4),
                           "MAE_std": round(float(chosen["cv_MAE_std"]), 4),
                           "RMSE": round(float(chosen["cv_RMSE_mean"]), 4),
                           "R2": round(float(chosen["cv_R2_mean"]), 4)},
        "validation": {"MAE": round(float(chosen["val_MAE"]), 4),
                       "RMSE": round(float(chosen["val_RMSE"]), 4),
                       "R2": round(float(chosen["val_R2"]), 4)},
        "ols_benchmark": {"training_folds_MAE": round(float(base["cv_MAE_mean"]), 4),
                          "training_folds_R2": round(float(base["cv_R2_mean"]), 4),
                          "validation_MAE": round(float(base["val_MAE"]), 4),
                          "validation_R2": round(float(base["val_R2"]), 4)},
        "beats_ols_on_training_folds": bool(_better(_score(chosen, metric), _score(base, metric), metric)),
        "beats_ols_on_validation": bool(_better(val_score(chosen), val_score(base), metric)),
        "strongest_row_in_table": {"model": strongest["model"], "row": strongest["kind"],
                                   "score": round(float(_score(strongest, metric)), 4)},
        "tuned_vs_untuned": {n: {"untuned": round(float(_score(df[(df.model == n) & (df.kind == "untuned")].iloc[0], metric)), 4),
                                 "tuned": round(float(_score(df[(df.model == n) & (df.kind == "tuned")].iloc[0], metric)), 4),
                                 "winner": picks[n]["kind"]} for n in wanted},
        "random_forest_assigned_model": ({
            "untuned": {"params": json.loads(df[(df.model == "random_forest") & (df.kind == "untuned")].iloc[0]["best_params"]),
                        "cv_MAE": round(float(df[(df.model == "random_forest") & (df.kind == "untuned")].iloc[0]["cv_MAE_mean"]), 4),
                        "cv_R2": round(float(df[(df.model == "random_forest") & (df.kind == "untuned")].iloc[0]["cv_R2_mean"]), 4),
                        "val_MAE": round(float(df[(df.model == "random_forest") & (df.kind == "untuned")].iloc[0]["val_MAE"]), 4)},
            "tuned": {"params": json.loads(df[(df.model == "random_forest") & (df.kind == "tuned")].iloc[0]["best_params"]),
                      "cv_MAE": round(float(df[(df.model == "random_forest") & (df.kind == "tuned")].iloc[0]["cv_MAE_mean"]), 4),
                      "cv_R2": round(float(df[(df.model == "random_forest") & (df.kind == "tuned")].iloc[0]["cv_R2_mean"]), 4),
                      "val_MAE": round(float(df[(df.model == "random_forest") & (df.kind == "tuned")].iloc[0]["val_MAE"]), 4)},
            "result_row": picks["random_forest"]["kind"],
            "beats_ols_on_training_folds": bool(_better(_score(picks["random_forest"], metric), _score(base, metric), metric)),
        } if "random_forest" in wanted else None),
        "not_eligible": {"catboost": "Gannah's model - never run here"},
        "models_run": wanted,
        "trial_budget": {n: (1 if fast else (registry[n]["trials"] if trials < 0 else trials)) for n in wanted},
        "inputs_n": len(cols),
        "arrival_year_included": YEAR_COLUMN in num,
        "seed": seed,
        "test_set": "locked, not evaluated",
    }
    out_json = _tables_dir(cfg) / f"{out}_chosen.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("written (new files only, nothing else in the project was touched):")
    for name in (f"{out}_comparison.csv", f"{out}_trials.csv",
                 f"validation_by_month_regression_{metric}{suffix}.csv", out_json.name):
        print(f"  outputs/tables/{name}")
    print(f"  outputs/optuna_adr_{metric}.db   (resumable Optuna storage for this metric)")
    print("  run `python organize_outputs.py` to file the tables under outputs/tables/models/regression "
          "and outputs/tables/seasonal_analysis.")
    print()
    print("HOW TO READ THE RESULT")
    print("  - The pick is the best row on the TRAINING folds, after checking that tuning actually helped")
    print("    that model. The validation window only reports how it turned out; the test set is untouched.")
    print("  - A tuned row that is worse than its own untuned row is not used as that model's result.")
    print("  - The comparison table also holds the benchmarks: if no candidate row sits above the OLS row,")
    print("    the honest conclusion is that the current linear model stays.")
    return summary
