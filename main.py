"""CSE382 City Hotel (H2) project - command line interface.

  python main.py verify                              # load H2.csv and verify the schema
  python main.py analyze                             # data understanding + EDA tables and figures
  python main.py evidence [--quick]                   # independent verdict for all 31 columns, three tasks
  python main.py investigate [--quick]               # evidence scan + booking-lifetime charts + RF peeling
  python main.py audit [--quick]                     # automated leakage audit (all three tasks)
  python main.py train --task regression --model all
  python main.py train --task classification --model hist_gradient_boosting
  python main.py dimred --task all [--include-svm] [--quick]   # PCA / LDA experiments (with vs without, choice of k)
  python main.py tune --task classification --model svm   # tune a model (add --quick for a 10-second smoke test)
  python main.py tune --task regression --model svm --compare   # GridSearchCV vs RandomizedSearchCV vs Optuna, equal budget
  python main.py compare                            # ADR: every eligible model, untuned vs Optuna-tuned, on the training folds
  python main.py compare --models random_forest --metric r2   # one model, ranked by R2
  python main.py compare --fast                     # smoke test of the comparison code path (1 trial per model)
  python main.py cluster --algorithm kmeans
  python main.py cluster --algorithm kmeans --tune    # Optuna-tuned K-Means (internal criteria only)
  python main.py tune --task classification --model decision_tree   # Optuna tuning of the decision tree
  python main.py cluster --algorithm agglomerative [--tune]   # Task C: baseline, and baseline + tuned
  python main.py seasonal                            # per-month validation scores + seasonal baselines (season-robustness check)
  python main.py ablate                              # preprocessing / feature-engineering ablation (justifies the defaults)
  python main.py milestone1                          # everything above, in order
  python main.py report                              # rebuild reports/milestone1_progress_report.md from outputs/
"""
import argparse
import sys
import time

import pandas as pd

from src.classification.models import CATALOG as CLS
from src.clustering.kmeans_baseline import run_kmeans
from src.common import ROOT, load_config, set_seed
from src.context import build_context
from src.eda.analysis import run_eda
from src.evaluation.final_test import run_final_test
from src.evaluation.runner import run_supervised
from src.leakage.audit import run_audit
from src.regression.models import CATALOG as REG
from src.clustering.agglomerative import run_agglomerative
from src.clustering.birch import run_birch
from src.tuning.agglomerative_tuning import tune_agglomerative
from src.tuning.birch_tuning import tune_birch
from src.tuning.CatBoostRegressor_tuning import tune_catboost
from src.tuning.XGBoostClassifier_tuning import tune_xgboost
from src.tuning.kmeans_tuning import tune_kmeans


pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)


def cmd_verify(ctx, cfg, args):
    print("Schema report:"); [print(f"  {k}: {v}") for k, v in ctx.schema_report.items()]
    print("\nRow rules:"); print(ctx.row_log.to_string(index=False))
    for task, sp in ctx.splits.items():
        print(f"\nSplit sizes ({task}): {sp.sizes()}  [test locked: {sp.test_locked}]")


def cmd_analyze(ctx, cfg, args):
    run_eda(ctx, cfg)


def cmd_evidence(ctx, cfg, args):
    from src.leakage.independent import run_independent
    out = run_independent(ctx, cfg, quick=args.quick)
    print("\nVerdict per column (strongest task first):")
    print(out["summary"].to_string(index=False))
    print("\nEvidence tables: outputs/tables/evidence_features_*.csv, evidence_verdict_summary.csv")


def cmd_evidence_figures(ctx, cfg, args):
    from src.leakage.evidence_figures import run_evidence_figures
    run_evidence_figures(ctx, cfg, quick=args.quick, only=args.only)


def cmd_audit(ctx, cfg, args):
    res, ev = run_audit(ctx, cfg, quick=args.quick, rf_rounds=getattr(args, "rf_rounds", 4),
                        rf_threshold=getattr(args, "rf_threshold", .20))
    print(res.to_string(index=False))
    if len(ev["conflicts"]):
        print("\nConfig vs evidence:")
        print(ev["conflicts"][["task", "column", "verdict", "config_conflict"]].to_string(index=False))
    if (res.result == "FAIL").any():
        sys.exit("LEAKAGE AUDIT FAILED")


def cmd_investigate(ctx, cfg, args):
    from src.leakage.investigation import run_investigation
    run_investigation(ctx, cfg, quick=args.quick, rounds=args.rf_rounds, threshold=args.rf_threshold)
    print("Investigation tables and figures written under", cfg["paths"]["outputs"])


def cmd_train(ctx, cfg, args):
    names = [args.model]
    cat = REG if args.task == "regression" else CLS
    if args.model != "all" and args.model not in cat:
        sys.exit(f"unknown model '{args.model}' for {args.task}. Choose from: {', '.join(cat)} or 'all'")
    res, _, _ = run_supervised(args.task, names, ctx, cfg)
    cols = [c for c in res.columns if c.startswith("val_")] + ["model", "fit_time_s"]
    print(res[cols].round(3).to_string(index=False))

def cmd_tune(ctx, cfg, args):
    if args.compare:
        if args.model != "svm":
            sys.exit("--compare is implemented for the svm model only")

        from src.tuning.optimizer_comparison import compare_svm_optimisers
        compare_svm_optimisers(
            args.task, ctx, cfg, quick=args.quick, full=args.full
        )
        return

    if args.model == "svm":
        from src.tuning.svm_tuning import tune_svm
        tune_svm(args.task, ctx, cfg, quick=args.quick)

    elif args.model == "logistic_regression":
        if args.task != "classification":
            sys.exit("Logistic Regression is only available for classification.")

        from src.tuning.logistic_regression_tuning import tune_logistic_regression
        tune_logistic_regression(args.task, ctx, cfg, quick=args.quick)

    elif args.model == "xgboost_regressor":
        if args.task != "regression":
            sys.exit("xgboost_regressor is only available for regression.")

        from src.tuning.xgboost_tuning import tune_xgboost as tune_xgboost_regressor
        tune_xgboost_regressor(ctx, cfg)

    elif args.model == "catboost":
        if args.task != "regression":
            sys.exit("CatBoost is only available for regression.")

        from src.data.splitting import cv_splitter
        from src.features.builders import feature_lists

        num, cat = feature_lists(cfg, args.task)
        split = ctx.splits[args.task]
        target = cfg["tasks"][args.task]["target"]
        X_train = split.train[num + cat]
        y_train = split.train[target]

        tune_catboost(
            X_train, y_train, cat, cv_splitter(cfg),
            cfg["project"]["seed"], quick=args.quick
        )

    elif args.model == "xgboost":
        if args.task != "classification":
            sys.exit("xgboost is only available for classification.")

        from src.data.splitting import cv_splitter
        from src.features.builders import feature_lists
        from src.evaluation.runner import build_pipeline

        num, cat = feature_lists(cfg, args.task)
        split = ctx.splits[args.task]
        target = cfg["tasks"][args.task]["target"]
        X_train = split.train[num + cat]
        y_train = split.train[target]
        pipeline = build_pipeline(args.task, "xgboost", cfg)

        tune_xgboost(
            pipeline, X_train, y_train, cv_splitter(cfg),
            cfg["project"]["seed"], quick=args.quick
        )

    elif args.model == "decision_tree":
        from src.tuning.Dtree_tuning import tune_tree_classifier, tune_tree_regressor

        fn = tune_tree_classifier if args.task == "classification" else tune_tree_regressor
        fn(ctx, cfg, quick=args.quick)

    else:
        sys.exit(
            "Available tuners: svm, logistic_regression, "
            "xgboost_regressor, catboost, xgboost, decision_tree"
        )


def cmd_compare(ctx, cfg, args):
    """ADR model comparison: eligible models, untuned vs Optuna-tuned (src/regression/model_comparison.py)."""
    from src.regression.model_comparison import cleanup_legacy, run_comparison
    if args.cleanup_old:
        cleanup_legacy(ROOT, args.apply)
        return
    if args.apply:
        sys.exit("--apply only does something together with --cleanup-old")
    run_comparison(cfg, ctx, metric=args.metric, models=args.models, trials=args.trials,
                   fast=args.fast, with_year=not args.no_year, seed=args.seed,
                   jobs=args.jobs, rf_trees=args.rf_trees, fresh=args.fresh)


def cmd_dimred(ctx, cfg, args):
    from src.evaluation.dimred_experiments import run_dimred
    tasks = ["classification", "regression"] if args.task == "all" else [args.task]
    for task in tasks:
        run_dimred(task, ctx, cfg, quick=args.quick, include_svm=args.include_svm)


def cmd_cluster(ctx, cfg, args):
    if args.algorithm == "gmm":
        if args.tune:
            from src.tuning.gmm_tuning import tune_gmm
            tune_gmm(ctx, cfg)
        else:
            from src.clustering.gmm import run_gmm_baseline
            run_gmm_baseline(ctx, cfg)
        return
    if args.algorithm == "agglomerative":
        # Task C: Agglomerative Hierarchical Clustering. The untuned baseline is src/clustering/agglomerative.py;
        # the grid tuning and the like-for-like comparison are src/tuning/agglomerative_tuning.py. Without --tune
        # only the untuned baseline is written; with --tune the tuned variant and the comparison are written too.
        out = run_agglomerative(ctx, cfg)
        print("\nAgglomerative baseline results:")
        print(out["baseline"].round(3).to_string(index=False))
        if args.tune:
            tuned = tune_agglomerative(ctx, cfg)
            print("\nAgglomerative tuning trials:")
            print(tuned["trials"].round(3).to_string(index=False))
        return

    if args.algorithm == "kmeans":                                   #NEW
        if getattr(args, "tune", False):                                #NEW
            summary, trials, profile = tune_kmeans(ctx, cfg)         #NEW
            print(summary.round(3).to_string(index=False))                  #NEW
            return

        base, sweep, profile = run_kmeans(ctx, cfg)
        print(base.round(3).to_string(index=False))
        print(sweep.round(3).to_string(index=False))

    elif args.algorithm == "birch":

        if args.tune:
            results, best_model = tune_birch(ctx, cfg)
            print("\nBIRCH tuning results:")
            print(results.head(10).round(3).to_string(index=False))

        else:
            base, cluster_sizes, profile = run_birch(ctx, cfg)

            print("\nBIRCH baseline results:")
            print(base.round(3).to_string(index=False))
            

            print("\nCluster sizes:")
            print(cluster_sizes.to_string(index=False))

def cmd_seasonal(ctx, cfg, args):
    from src.evaluation.seasonal import run_seasonal
    for task, df in run_seasonal(ctx, cfg).items():
        print(f"\nValidation by month ({task}):"); print(df.to_string(index=False))


def cmd_ablate(ctx, cfg, args):
    from src.preprocessing.ablation import run_ablation
    for task, df in run_ablation(ctx, cfg).items():
        print(f"\nAblation ({task}):"); print(df.drop(columns=["n_numeric", "n_categorical"]).to_string(index=False))


def cmd_milestone1(ctx, cfg, args):
    for name, fn in [("verify", cmd_verify), ("analyze", cmd_analyze)]:
        print(f"\n=== {name} ==="); fn(ctx, cfg, args)
    for task in ("regression", "classification"):
        print(f"\n=== train {task} (baselines) ===")
        args.task, args.model = task, "all"; cmd_train(ctx, cfg, args)
    print("\n=== seasonal validation ==="); cmd_seasonal(ctx, cfg, args)
    print("\n=== cluster kmeans ==="); args.algorithm = "kmeans"; cmd_cluster(ctx, cfg, args)
    print("\n=== leakage audit ==="); args.quick = False; cmd_audit(ctx, cfg, args)


def cmd_report(ctx, cfg, args):
    from src.evaluation.report import build_report
    print("written:", build_report())

def cmd_evaluate(ctx, cfg, args):
    if not args.confirm_final:
        raise SystemExit("evaluate reads the locked test set ONCE. Freeze every preprocessing and tuning decision, "
                         "then re-run with --confirm-final.")
    for task in (["regression", "classification"] if args.task == "all" else [args.task]):
        run_final_test(ctx, cfg, task, force=args.force)

def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="path to an alternative config.yaml")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("verify"); sub.add_parser("analyze"); sub.add_parser("ablate"); sub.add_parser("seasonal")
    ef = sub.add_parser("evidence-figures")
    ef.add_argument("--quick", action="store_true", help="smaller samples: a fast first run")
    ef.add_argument("--only", default="all",
                    help="comma list: structural,provenance,association,leakcost,rf,cluster,matrix (default all)")
    sub.add_parser("evidence").add_argument("--quick", action="store_true", help="smaller samples: a fast first run")
    sub.add_parser("milestone1"); sub.add_parser("report")
    for mode in ("investigate", "audit"):
        a = sub.add_parser(mode)
        a.add_argument("--quick", action="store_true", help="smaller RF/K-Means samples; audit also skips legacy slow scans")
        a.add_argument("--rf-rounds", type=int, choices=range(9), default=4,
                       help="maximum RF drop/refit steps per supervised task (0-8)")
        a.add_argument("--rf-threshold", type=float, default=.20,
                       help="minimum raw-column impurity share for a diagnostic drop (default 0.20)")
    t = sub.add_parser("train"); t.add_argument("--task", required=True, choices=["regression", "classification"])
    t.add_argument("--model", default="all")
    tu = sub.add_parser("tune")
    tu.add_argument("--task", required=True, choices=["regression", "classification"])
    tu.add_argument("--model", default="svm")
    tu.add_argument("--quick", action="store_true", help="3,000 rows, 3 settings: a smoke test of the whole tuning code path")
    tu.add_argument("--compare", action="store_true", help="compare GridSearchCV, RandomizedSearchCV and Optuna at an equal budget")
    tu.add_argument("--full", action="store_true", help="with --compare: refit each best setting on the FULL training set (slower)")
    cp = sub.add_parser("compare", help="ADR regression: eligible models, untuned vs Optuna-tuned")
    cp.add_argument("--metric", default="mae", choices=["mae", "r2"],
                    help="selection metric for Optuna and for the ranking: mae (default) or r2")
    cp.add_argument("--models", default="",
                    help="comma separated subset of random_forest,ridge,elastic_net,huber,knn,mlp,extra_trees "
                         "(default: every eligible model, random_forest included; extra_trees is opt-in)")
    cp.add_argument("--trials", type=int, default=-1, help="Optuna trials per model (overrides the per-model budget)")
    cp.add_argument("--fast", action="store_true", help="1 trial per model: a smoke test, not a result")
    cp.add_argument("--no-year", action="store_true", help="drop ArrivalDateYear (the 18 shared inputs)")
    cp.add_argument("--seed", type=int, default=None, help="seed for Optuna and the models")
    cp.add_argument("--fresh", action="store_true", help="throw away the stored trials and start from zero")
    cp.add_argument("--jobs", type=int, default=-1, help="CPU threads for the tree / KNN models")
    cp.add_argument("--rf-trees", type=int, default=200, help="trees per forest for BOTH Random Forest rows")
    cp.add_argument("--cleanup-old", action="store_true",
                    help="list the files the OLD nonlinear comparison left (add --apply to move them out)")
    cp.add_argument("--apply", action="store_true",
                    help="with --cleanup-old: move those files to a backup folder next to the project")
    ev = sub.add_parser("evaluate", help="final test-set evaluation + selection of the deployed models")
    ev.add_argument("--task", default="all", choices=["all", "regression", "classification"])
    ev.add_argument("--confirm-final", action="store_true", help="required: the test set is read once")
    ev.add_argument("--force", action="store_true", help="overwrite an existing final_test_results file")
    d = sub.add_parser("dimred")
    d.add_argument("--task", default="all", choices=["all", "regression", "classification"])
    d.add_argument("--quick", action="store_true", help="4,000 rows, 3 candidate k, one model: a smoke test")
    d.add_argument("--include-svm", action="store_true", help="also compare the SVM (slow)")
    c = sub.add_parser("cluster")
    c.add_argument("--algorithm", choices=["kmeans", "birch", "gmm", "agglomerative"], default="kmeans")
    c.add_argument("--tune", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    t0 = time.perf_counter()
    ctx = build_context(cfg)
    {"verify": cmd_verify, "analyze": cmd_analyze, "audit": cmd_audit, "investigate": cmd_investigate,
     "evidence": cmd_evidence, "evidence-figures": cmd_evidence_figures, "train": cmd_train,
     "tune": cmd_tune, "compare": cmd_compare, "evaluate": cmd_evaluate, "dimred": cmd_dimred, "cluster": cmd_cluster,
     "ablate": cmd_ablate,
     "seasonal": cmd_seasonal, "milestone1": cmd_milestone1, "report": cmd_report}[args.command](ctx, cfg, args)
    try:  # keep outputs/tables/<group>/ (what the app reads) in sync after every command
        from src.output_layout import organize
        organize(quiet=True)
    except Exception as exc:
        print(f"[organize skipped: {exc}]")

    print(f"\n[done in {time.perf_counter() - t0:.0f}s]")


if __name__ == "__main__":
    main()