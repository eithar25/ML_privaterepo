"""Hyper-parameter optimisation of the MLP classifier (task B, IsCanceled) with Optuna.

Protocol (fair and leakage-safe, same as the other models):
  * the search sees ONLY training rows, scored with the same expanding-window TimeSeriesSplit as every other model;
  * the preprocessing is fitted on each fold's training part only, ONCE, and the transformed folds are cached
    (the preprocessing has no hyper-parameter, so recomputing it for every trial would only waste time);
  * the objective is the mean CV ROC-AUC (config tuning.mlp.metric); the validation set is used once, afterwards,
    to report the result; the test set is never touched;
  * TPE sampler (multivariate) + MedianPruner: weak trials are stopped after 2 of the 4 folds, so hundreds of
    trials are affordable; the study lives in a SQLite file, so it is resumable (re-run with a larger --trials);
  * the final model averages `n_seeds_final` networks (seed variance removed). The decision threshold is FIXED at
    0.5, exactly like every other classifier in the comparison: it is never fitted on validation, test or training
    data, so there is no threshold-selection step that could fail to generalise.
"""
import json
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline

from src.classification.mlp import SeedAveragedMLP, params_to_mlp_kwargs
from src.common import ROOT, artifacts_dir, save_fig, save_table
from src.output_layout import table_path
from src.data.splitting import cv_splitter
from src.evaluation.metrics import classification_metrics, confusion
from src.evaluation.runner import CV_SCORING, run_supervised
from src.features.builders import feature_lists
from src.preprocessing.pipelines import make_preprocessor

TASK = "classification"
METRIC_KEYS = list(CV_SCORING[TASK])           # Accuracy, Precision, Recall, F1, ROC_AUC, PR_AUC
DECISION_THRESHOLD = 0.5                       # fixed for every model in the comparison; never fitted on data
# the best known default-like starting point, queued as trial 0 so the study can never end worse than a sane network
START_POINT = dict(n_layers=1, first_units=100, shrink=1.0, activation="relu", alpha=1e-4, learning_rate_init=1e-3,
                   batch_size=256, early_stopping=False, n_iter_no_change=10)


# ----------------------------------------------------------------------------------------------- search machinery
def build_fold_cache(Xtr, ytr, cfg, num, cat):
    """Fit the preprocessing on each CV fold's training part only, transform both parts once, keep float32 arrays."""
    cache = []
    for tr, va in cv_splitter(cfg).split(Xtr):
        pre = make_preprocessor(num, cat, cfg, True, task=TASK)
        A = pre.fit_transform(Xtr.iloc[tr], ytr.iloc[tr]).astype(np.float32)
        B = pre.transform(Xtr.iloc[va]).astype(np.float32)
        cache.append((A, ytr.iloc[tr].to_numpy(), B, ytr.iloc[va].to_numpy()))
    return cache


def suggest(trial, space):
    """Search space = config.yaml -> tuning.mlp.space (documented there)."""
    return dict(
        n_layers=trial.suggest_int("n_layers", *space["n_layers"]),
        first_units=trial.suggest_int("first_units", *space["first_units"], log=True),
        shrink=trial.suggest_categorical("shrink", space["shrink"]),
        activation=trial.suggest_categorical("activation", space["activation"]),
        alpha=trial.suggest_float("alpha", *space["alpha"], log=True),
        learning_rate_init=trial.suggest_float("learning_rate_init", *space["learning_rate_init"], log=True),
        batch_size=trial.suggest_categorical("batch_size", space["batch_size"]),
        early_stopping=trial.suggest_categorical("early_stopping", space["early_stopping"]),
        n_iter_no_change=trial.suggest_categorical("n_iter_no_change", space["n_iter_no_change"]),
    )


def _score(metric, y, p):
    if metric == "roc_auc":
        return roc_auc_score(y, p)
    if metric == "average_precision":
        return average_precision_score(y, p)
    raise ValueError(f"unknown tuning metric '{metric}' (use roc_auc or average_precision)")


def make_objective(cache, cfg):
    t, seed = cfg["tuning"]["mlp"], cfg["project"]["seed"]

    def objective(trial):
        p = suggest(trial, t["space"])
        kw = params_to_mlp_kwargs(p, t["max_iter"])
        scores, iters, t0 = [], [], time.perf_counter()
        for step, (A, ya, B, yb) in enumerate(cache):
            m = SeedAveragedMLP(**kw, n_seeds=1, random_state=seed).fit(A, ya)
            scores.append(_score(t["metric"], yb, m.predict_proba(B)[:, 1]))
            iters.append(int(m.n_iter_[0]))
            trial.report(float(np.mean(scores)), step)       # running mean over the folds seen so far
            if trial.should_prune():
                trial.set_user_attr("pruned_after_folds", step + 1)
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_scores", [round(float(s), 5) for s in scores])
        trial.set_user_attr("epochs_per_fold", iters)
        trial.set_user_attr("seconds", round(time.perf_counter() - t0, 1))
        return float(np.mean(scores))

    return objective


def make_study(cfg):
    t, seed = cfg["tuning"]["mlp"], cfg["project"]["seed"]
    db = ROOT / t["study_db"]
    db.parent.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(
        study_name=f"mlp_{t['metric']}", storage=f"sqlite:///{db.as_posix()}", load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=t["sampler_startup_trials"]),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=t["pruner_startup_trials"], n_warmup_steps=1))


def _finished(study):
    S = optuna.trial.TrialState
    return [tr for tr in study.trials if tr.state in (S.COMPLETE, S.PRUNED)]


def run_study(cache, cfg, n_trials, timeout=None, n_jobs=1):
    study = make_study(cfg)
    if len(study.trials) == 0:
        study.enqueue_trial(START_POINT)
    remaining = n_trials - len(_finished(study))
    print(f"  [optuna] study '{study.study_name}': {len(_finished(study))} trials already done, running {max(remaining, 0)} more "
          f"(target {n_trials}, jobs={n_jobs}, timeout={timeout})", flush=True)
    t_start = time.perf_counter()

    def progress(st, tr):
        done = _finished(st)
        if len(done) % 5 == 0 or tr.state == optuna.trial.TrialState.COMPLETE and tr.number == st.best_trial.number:
            best = max((x.value for x in done if x.value is not None), default=float("nan"))
            print(f"  [optuna] {len(done):>4}/{n_trials} finished | best {cfg['tuning']['mlp']['metric']}={best:.4f} | "
                  f"{(time.perf_counter() - t_start) / 60:.1f} min", flush=True)

    if remaining > 0:
        study.optimize(make_objective(cache, cfg), n_trials=remaining, timeout=timeout, n_jobs=n_jobs,
                       catch=(ValueError, FloatingPointError), callbacks=[progress], gc_after_trial=True)
    return study


# ----------------------------------------------------------------------------------------------- final evaluation
def best_params_of(study):
    done = [tr for tr in study.trials if tr.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        raise RuntimeError("the study has no completed trial yet; run more trials")
    return dict(max(done, key=lambda tr: tr.value).params)


def make_pipeline(cfg, params, n_seeds, num, cat):
    t = cfg["tuning"]["mlp"]
    model = SeedAveragedMLP(**params_to_mlp_kwargs(params, t["max_iter"]), n_seeds=n_seeds, random_state=cfg["project"]["seed"])
    return Pipeline([("pre", make_preprocessor(num, cat, cfg, True, task=TASK)), ("model", model)])


def cv_over_cache(params, cache, cfg, n_seeds):
    """Per-fold metrics at the fixed 0.5 threshold (same folds / same metrics as cross_validate in the baseline)."""
    t = cfg["tuning"]["mlp"]
    kw = params_to_mlp_kwargs(params, t["max_iter"])
    per_fold, oof_y, oof_p, t0 = [], [], [], time.perf_counter()
    for A, ya, B, yb in cache:
        p = SeedAveragedMLP(**kw, n_seeds=n_seeds, random_state=cfg["project"]["seed"]).fit(A, ya).predict_proba(B)[:, 1]
        per_fold.append(classification_metrics(yb, p, DECISION_THRESHOLD))
        oof_y.append(yb)
        oof_p.append(p)
    return pd.DataFrame(per_fold), oof_y, oof_p, time.perf_counter() - t0       # oof_y / oof_p: one array per fold


def _row(cfg, model, label, cv_df, cv_time, pipe_fit_time, val_m, threshold, n_features, n_trials, params):
    row = {"task": TASK, "model": model, "config": label, "preprocessing": "impute+winsor+log1p+scale+one-hot",
           "n_features_in": n_features}
    for k in METRIC_KEYS:
        row[f"cv_{k}_mean"] = float(cv_df[k].mean()) if cv_df is not None else np.nan
        row[f"cv_{k}_std"] = float(cv_df[k].std(ddof=0)) if cv_df is not None else np.nan
    row.update({f"val_{k}": v for k, v in val_m.items()})
    row.update({"fit_time_s": pipe_fit_time, "cv_time_s": cv_time, "threshold": threshold,
                "search_metric": cfg["tuning"]["mlp"]["metric"], "n_trials": n_trials, "best_params": json.dumps(params)})
    return row


def _merge_table(cfg, name, rows, keys=("model", "config")):
    path = table_path(name, cfg) or (ROOT / cfg["paths"]["outputs"] / "tables" / f"{name}.csv")
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        mask = old[list(keys)].apply(tuple, axis=1).isin(new[list(keys)].apply(tuple, axis=1))
        new = pd.concat([old[~mask], new], ignore_index=True)
    save_table(new, cfg, name, index=False)
    return new


def run_tuning(ctx, cfg, n_trials=None, timeout=None, n_jobs=1):
    t = cfg["tuning"]["mlp"]
    n_trials = n_trials or t["n_trials"]
    if t["n_seeds_final"] < 2:
        raise ValueError("tuning.mlp.n_seeds_final must be >= 2 (it is the seed-averaged ensemble; the 1-seed model is always reported too)")
    sp = ctx.splits[TASK]
    num, cat = feature_lists(cfg, TASK)
    Xtr, ytr = sp.train[num + cat], sp.train["IsCanceled"]
    Xva, yva = sp.val[num + cat], sp.val["IsCanceled"]       # validation: reported once, never searched on; test stays locked

    print("[mlp] caching fold-wise preprocessed matrices ...", flush=True)
    cache = build_fold_cache(Xtr, ytr, cfg, num, cat)
    print(f"[mlp] {len(cache)} folds, feature matrix width {cache[0][0].shape[1]}", flush=True)

    study = run_study(cache, cfg, n_trials, timeout=timeout, n_jobs=n_jobs)
    trials = study.trials_dataframe()
    trials["state"] = trials["state"].astype(str).str.replace("TrialState.", "", regex=False)   # same text on every optuna version
    save_table(trials, cfg, "mlp_tuning_trials", index=False)
    params = best_params_of(study)
    n_done = len(_finished(study))
    print(f"[mlp] best CV {t['metric']} = {study.best_value:.4f} after {n_done} trials; params = {params}", flush=True)

    # ---- baseline (library defaults) from the Milestone-1 protocol
    base_art = artifacts_dir(cfg) / f"{TASK}_mlp_baseline.joblib"
    if not base_art.exists():
        run_supervised(TASK, ["mlp"], ctx, cfg)
    base_pipe = joblib.load(base_art)
    base_p = base_pipe.predict_proba(Xva)[:, 1]
    base_row = pd.read_csv(table_path(f"baseline_{TASK}_results", cfg)).query("model == 'mlp'")

    # ---- tuned: single seed, then seed-averaged ensemble, both with the SAME best parameters and the fixed 0.5 threshold
    n_seeds = t["n_seeds_final"]
    thr = DECISION_THRESHOLD
    rows, fitted = [], {}
    for label, k in ((f"tuned (Optuna, 1 seed)", 1), (f"tuned (Optuna, {n_seeds}-seed average)", n_seeds)):
        cv_df, oof_y, oof_p, cv_time = cv_over_cache(params, cache, cfg, k)
        pipe = make_pipeline(cfg, params, k, num, cat)
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)
        fit_time = time.perf_counter() - t0
        p = pipe.predict_proba(Xva)[:, 1]
        rows.append(_row(cfg, "mlp", label, cv_df, cv_time, fit_time, classification_metrics(yva, p, thr), thr, len(num + cat), n_done, params))
        fitted[label] = (pipe, p)
        print(f"  [mlp] {label}: val AUC={rows[-1]['val_ROC_AUC']:.4f} F1={rows[-1]['val_F1']:.4f} (fit {fit_time:.0f}s)", flush=True)
        if k == n_seeds:
            ens_pipe, ens_p = pipe, p

    tuned = _merge_table(cfg, f"tuned_{TASK}_results", rows)
    both = pd.concat([base_row, tuned[tuned.model == "mlp"]], ignore_index=True)
    save_table(both, cfg, "mlp_baseline_vs_tuned", index=False)

    # ---- artifacts / reproducible records
    joblib.dump({"pipeline": ens_pipe, "threshold": thr, "params": params, "task": TASK},
                artifacts_dir(cfg) / f"{TASK}_mlp_tuned_bundle.joblib")
    joblib.dump(fitted[rows[0]["config"]][0], artifacts_dir(cfg) / f"{TASK}_mlp_tuned_1seed.joblib")
    best_record = {"search_metric": t["metric"], "best_cv_value": study.best_value, "n_trials_finished": n_done,
                   "n_pruned": int(sum(tr.state == optuna.trial.TrialState.PRUNED for tr in study.trials)),
                   "params": params, "hidden_layer_sizes": list(params_to_mlp_kwargs(params, t["max_iter"])["hidden_layer_sizes"]),
                   "max_iter": t["max_iter"], "n_seeds_final": n_seeds, "decision_threshold": thr, "random_seed": cfg["project"]["seed"]}
    _bp = table_path("mlp_best_params", cfg) or (ROOT / cfg["paths"]["outputs"] / "tables" / "mlp_best_params.json")
    _bp.parent.mkdir(parents=True, exist_ok=True)
    with open(_bp, "w") as f:
        json.dump(best_record, f, indent=2)
    for name, p_ in (("mlp_baseline", base_p), ("mlp_tuned", ens_p)):
        save_table(pd.DataFrame(confusion(yva, p_, thr), index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"]),
                   cfg, f"confusion_matrix_val_{name}")

    # ---- figures
    _fig_history(trials, cfg)
    _fig_importance(study, cfg)
    _fig_slices(trials, cfg)
    _fig_val_curves(yva, base_p, ens_p, cfg)
    _fig_threshold(yva, ens_p, cfg)
    _fig_loss(base_pipe, fitted[rows[0]["config"]][0], cfg)
    return both


# ----------------------------------------------------------------------------------------------- figures
def _fig_history(trials, cfg):
    ok = trials[trials.state == "COMPLETE"].sort_values("number")
    pr = trials[trials.state == "PRUNED"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(ok.number, ok.value, s=14, alpha=.6, label=f"completed ({len(ok)})")
    if len(pr):
        ax.scatter(pr.number, np.full(len(pr), ok.value.min() if len(ok) else 0), marker="x", s=10, color="grey", alpha=.4,
                   label=f"pruned early ({len(pr)})")
    ax.plot(ok.number, ok.value.cummax(), color="crimson", lw=2, label="best so far")
    ax.set_xlabel("trial"); ax.set_ylabel(f"mean CV {cfg['tuning']['mlp']['metric']}")
    ax.set_title("MLP - Optuna optimisation history"); ax.legend(); ax.grid(alpha=.3)
    save_fig(fig, cfg, "mlp_opt_history")


def _fig_importance(study, cfg):
    try:
        imp = optuna.importance.get_param_importances(study)
    except Exception as e:                                         # too few completed trials, etc.
        print(f"  [mlp] parameter importance skipped: {e}")
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    names, vals = list(imp.keys())[::-1], list(imp.values())[::-1]
    ax.barh(names, vals, color="steelblue")
    ax.set_xlabel("importance (fANOVA)"); ax.set_title("Which hyper-parameters matter most for the MLP")
    save_fig(fig, cfg, "mlp_param_importance")


def _fig_slices(trials, cfg):
    ok = trials[trials.state == "COMPLETE"]
    if len(ok) < 5:
        return
    spec = [("alpha", True), ("learning_rate_init", True), ("first_units", True),
            ("n_layers", False), ("batch_size", False), ("activation", False)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    rng = np.random.default_rng(cfg["project"]["seed"])
    for ax, (name, log) in zip(axes.ravel(), spec):
        col = ok[f"params_{name}"]
        if log:
            ax.scatter(col.astype(float), ok.value, s=12, alpha=.6); ax.set_xscale("log")
        else:
            levels = sorted(col.unique(), key=lambda v: (0, v) if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) else (1, str(v)))
            x = col.map({v: i for i, v in enumerate(levels)}).to_numpy() + rng.uniform(-.15, .15, len(col))
            ax.scatter(x, ok.value, s=12, alpha=.6); ax.set_xticks(range(len(levels))); ax.set_xticklabels([str(v) for v in levels])
        ax.set_xlabel(name); ax.set_ylabel("CV score"); ax.grid(alpha=.3)
    fig.suptitle("MLP - score against each hyper-parameter (one dot = one finished trial)")
    save_fig(fig, cfg, "mlp_param_slices")


def _fig_val_curves(y, p_base, p_tuned, cfg):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
    for p, lab in ((p_base, "baseline (defaults)"), (p_tuned, "tuned (Optuna, seed-averaged)")):
        fpr, tpr, _ = roc_curve(y, p); a.plot(fpr, tpr, label=f"{lab}  AUC={roc_auc_score(y, p):.3f}")
        pr, rc, _ = precision_recall_curve(y, p); b.plot(rc, pr, label=f"{lab}  AP={average_precision_score(y, p):.3f}")
    a.plot([0, 1], [0, 1], "k:", lw=1); a.set_xlabel("false positive rate"); a.set_ylabel("true positive rate"); a.set_title("ROC (validation)")
    b.set_xlabel("recall"); b.set_ylabel("precision"); b.set_title("Precision-Recall (validation)")
    for ax in (a, b):
        ax.grid(alpha=.3); ax.legend(loc="lower right" if ax is a else "upper right")
    save_fig(fig, cfg, "mlp_val_roc_pr")


def _fig_threshold(y, p, cfg):
    """Why 0.5 is kept: how precision, recall and F1 move with the threshold on the validation set.

    No threshold is selected here. The figure documents the trade-off and shows the fixed operating point
    every model in the comparison is reported at.
    """
    grid = np.linspace(.05, .95, 91)
    m = [classification_metrics(y, p, g) for g in grid]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k in ("Precision", "Recall", "F1"):
        ax.plot(grid, [r[k] for r in m], label=k)
    ax.axvline(DECISION_THRESHOLD, color="k", ls="--", label=f"fixed threshold: {DECISION_THRESHOLD:.2f}")
    ax.set_xlabel("decision threshold"); ax.set_title("Tuned MLP - validation metrics against the threshold")
    ax.legend(); ax.grid(alpha=.3)
    save_fig(fig, cfg, "mlp_threshold_sweep")


def _fig_loss(base_pipe, tuned_pipe, cfg):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    b = base_pipe.named_steps["model"].estimators_[0]   # the wrapper holds the fitted nets; the curve lives on one of them
    ax.plot(b.loss_curve_, label="baseline - training loss")
    t = tuned_pipe.named_steps["model"].estimators_[0]
    ax.plot(t.loss_curve_, label="tuned - training loss")
    ax.set_xlabel("epoch"); ax.set_ylabel("log-loss"); ax.set_title("MLP training loss (final fit on the training set)")
    if getattr(t, "validation_scores_", None) is not None:
        ax2 = ax.twinx(); ax2.plot(t.validation_scores_, color="green", ls=":", label="tuned - internal hold-out accuracy")
        ax2.set_ylabel("accuracy")
    ax.legend(loc="upper right"); ax.grid(alpha=.3)
    save_fig(fig, cfg, "mlp_loss_curves")
