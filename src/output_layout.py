"""One organized home for the project outputs: a single copy of every figure and table, in a task folder.

While a command runs it still writes `outputs/tables/<name>.csv` and `outputs/figures/<name>.png`
(`src/common.save_table` / `save_fig`, and the few modules that write their own files).
`organize()` then moves each file into its task folder, so the project keeps exactly one copy of
every output:

    outputs/figures/<group>/<name>.png
    outputs/tables/<group>/<name>.csv

plus `outputs/ORGANIZED_FILES.md`, which says which command writes each file. Nothing is copied,
so no output exists twice. Readers look in the flat folder first and then in the task folders
(`table_path`, `canonical_path`, `figure_href`), so a command, the report and the index work
whichever step ran last.
"""
from __future__ import annotations

import filecmp
import os
import shutil
from pathlib import Path

from src.common import ROOT, load_config

GROUP_ORDER = [
    "data_analysis",
    "leakage/shared",
    "leakage/classification",
    "leakage/regression",
    "leakage/clustering",
    "models/classification",
    "models/regression",
    "models/clustering",
    "dimensionality_reduction",
    "seasonal_analysis",
    "_other",
]

# --------------------------------------------------------------------------------------- figure names
FIGURES = {
    "data_analysis": [
        "fig01_missing_cardinality", "fig02_numeric_distributions", "fig03_skew_log_transform",
        "fig04_outliers", "fig05_categorical_distributions", "fig06_cancellation_by_category",
        "fig07_adr_analysis", "fig08_correlation", "fig09_time_split",
        "fig12_duplicates_profile", "fig13_cramers_v", "fig14_dependence_with_targets",
        "fig15_temporal_trends", "fig16_pca_preview", "fig17_adr_outliers_by_segment",
        "fig18_drift_train_vs_val",
    ],
    "leakage/shared": [
        "fig10_leakage_evidence", "fig11_previous_cancellations",
        "evidence_structural_checks", "evidence_provenance_map", "evidence_decision_matrix",
        "evidence_verdict_matrix",
        "investigation_booking_age", "investigation_outcome_proxies", "investigation_proxy_stability",
        "investigation_adr_proxies",
    ],
    "leakage/classification": [
        "evidence_scan_classification", "evidence_ablation_classification",
        "evidence_association_classification", "evidence_leak_cost_classification",
        "evidence_rf_rank_drop_refit_classification", "investigation_rf_peeling_classification",
    ],
    "leakage/regression": [
        "evidence_scan_regression", "evidence_ablation_regression",
        "evidence_association_regression", "evidence_leak_cost_regression",
        "evidence_rf_rank_drop_refit_regression", "investigation_rf_peeling_regression",
    ],
    "leakage/clustering": [
        "evidence_cluster_sensitivity", "evidence_cluster_no_target", "investigation_cluster_sensitivity",
    ],
    "models/clustering": [
        "cluster_k_selection", "cluster_pca_baseline", "birch_cluster_sizes", "gmm_clusters_pca",
        "agglomerative_k_selection", "agglomerative_dendrogram", "agglomerative_pca_baseline",
        "agglomerative_pca_tuned",
    ],
    "seasonal_analysis": ["fig19_validation_by_month"],
}

# ---------------------------------------------------------------------------------------- table names
TABLES = {
    "data_analysis": [
        "dataset_overview", "summary_numeric", "summary_categorical", "variable_profile",
        "cardinality", "missing_values", "hidden_missing_and_padding", "invalid_or_unusual",
        "duplicates_summary", "duplicates_profile", "duplicates_market_segment_mix",
        "row_filtering", "row_filtering_regression", "split_summary", "skew_outliers",
        "correlated_pairs", "correlation_with_target", "cramers_v", "cramers_v_redundant_pairs",
        "cramers_v_with_target", "mutual_information", "monthly_trend", "adr_summary",
        "adr_outliers_by_segment", "drift_train_vs_val", "drift_targets",
        "pca_explained_variance", "pca_components_needed", "pca_top_loadings",
        "preprocessing_by_model_family", "preprocessing_ablation_classification",
        "preprocessing_ablation_regression",
    ],
    "leakage/shared": [
        "leakage_register", "leakage_audit_checks", "leakage_previous_cancellations_by_split",
        "leakage_single_feature_scan_classification", "leakage_single_feature_scan_regression",
        "leakage_experiments_classification", "leakage_experiments_regression",
        "feature_variants_classification", "feature_variants_regression",
        "evidence_verdict_summary", "evidence_config_conflicts",
        "previous_cancellations_contamination", "previous_cancellations_contamination_by_year",
        "investigation_lifecycle", "investigation_no_amendments", "investigation_booking_age",
        "investigation_outcome_proxies", "investigation_proxy_stability", "investigation_adr_proxies",
    ],
    "leakage/classification": [
        "evidence_features_classification", "audit_variants_classification",
        "audit_leak_cost_classification", "investigation_rf_scores_classification",
        "investigation_rf_ranks_classification",
    ],
    "leakage/regression": [
        "evidence_features_regression", "audit_variants_regression",
        "audit_leak_cost_regression", "investigation_rf_scores_regression",
        "investigation_rf_ranks_regression",
    ],
    "leakage/clustering": ["evidence_features_clustering", "investigation_cluster_sensitivity"],
    "models/classification": [
        "baseline_classification_results", "confusion_matrix_val_decision_tree",
        "confusion_matrix_val_dummy_prior", "confusion_matrix_val_gaussian_nb",
        "confusion_matrix_val_hist_gradient_boosting", "confusion_matrix_val_logistic_regression",
        "confusion_matrix_val_logistic_regression_tuned", "confusion_matrix_val_xgboost",
        "confusion_matrix_val_svm_rbf_tuned",
        "logistic_regression_tuned_results", "logistic_regression_tuning_trials",
        "tuning_svm_classification_trials", "svm_kernel_comparison_classification",
        "optimizer_comparison_classification", "optimizer_comparison_classification_trials",
    ],
    "models/regression": [
        "baseline_regression_results",
        "baseline_regression_mae_comparison", "baseline_regression_mae_trials",
        "baseline_regression_mae_chosen",
        "baseline_regression_mae_no_year_comparison", "baseline_regression_mae_no_year_trials",
        "baseline_regression_mae_no_year_chosen",
        "baseline_regression_r2_comparison", "baseline_regression_r2_trials",
        "baseline_regression_r2_chosen",
        "baseline_regression_r2_no_year_comparison", "baseline_regression_r2_no_year_trials",
        "baseline_regression_r2_no_year_chosen",
        "tuning_svm_regression_trials", "svm_kernel_comparison_regression",
        "optimizer_comparison_regression", "optimizer_comparison_regression_trials",
        "catboost_regression_trials", "catboost_regression_best",
        "xgboost_tuning_trials", "xgboost_tuned_results",

    ],
    "models/clustering": [
        "baseline_clustering_results", "kmeans_k_sweep", "kmeans_baseline_cluster_profile",
        "birch_baseline_results", "birch_cluster_sizes", "birch_cluster_profile",
        "birch_categorical_profile", "birch_tuning_results",
        "gmm_cluster_profiles", "gmm_tuning_results",
        "agglomerative_baseline_results", "agglomerative_tuning_trials", "agglomerative_tuned_results",
        "agglomerative_comparison", "agglomerative_cluster_sizes", "agglomerative_cluster_profile",
        "agglomerative_stability", "agglomerative_selection_stability", "agglomerative_data_scope",
    ],
    "dimensionality_reduction": [
        "pca_k_selection_classification", "pca_components_for_variance_classification",
        "pca_top_loadings_classification", "dimred_comparison_classification", "lda_summary_classification",
        "pca_k_selection_regression", "pca_components_for_variance_regression",
        "pca_top_loadings_regression", "dimred_comparison_regression",
    ],
    "seasonal_analysis": ["validation_by_month_classification", "validation_by_month_regression",
                          "validation_by_month_regression_mae", "validation_by_month_regression_r2",
                          "validation_by_month_regression_mae_no_year",
                          "validation_by_month_regression_r2_no_year"],
}

# name -> command, so the index can say where a file comes from
COMMANDS = [
    ("fig19_", "python main.py seasonal"),
    ("fig", "python main.py analyze"),
    ("evidence_scan_", "python main.py evidence"),
    ("evidence_ablation_", "python main.py evidence"),
    ("evidence_cluster_sensitivity", "python main.py evidence"),
    ("evidence_verdict_matrix", "python main.py evidence"),
    ("evidence_features_", "python main.py evidence"),
    ("evidence_verdict_summary", "python main.py evidence"),
    ("evidence_config_conflicts", "python main.py evidence"),
    ("evidence_structural_checks", "python main.py evidence-figures"),
    ("evidence_provenance_map", "python main.py evidence-figures"),
    ("evidence_decision_matrix", "python main.py evidence-figures"),
    ("evidence_association_", "python main.py evidence-figures"),
    ("evidence_leak_cost_", "python main.py evidence-figures"),
    ("evidence_rf_rank_drop_refit_", "python main.py evidence-figures"),
    ("evidence_cluster_no_target", "python main.py evidence-figures"),
    ("audit_variants_", "python main.py audit"),
    ("audit_leak_cost_", "python main.py audit"),
    ("leakage_register", "python main.py audit"),
    ("leakage_audit_checks", "python main.py audit"),
    ("leakage_", "python main.py audit (legacy table, no longer rewritten)"),
    ("feature_variants_", "python main.py audit (legacy table, no longer rewritten)"),
    ("investigation_rf_", "python main.py investigate"),
    ("investigation_", "python main.py investigate"),
    ("previous_cancellations_contamination", "python main.py analyze"),
    ("baseline_regression_mae", "python main.py compare"),
    ("baseline_regression_r2", "python main.py compare"),
    ("validation_by_month_regression_mae", "python main.py compare"),
    ("validation_by_month_regression_r2", "python main.py compare"),
    ("baseline_", "python main.py train"),
    ("confusion_matrix_val_", "python main.py train"),
    ("logistic_regression_", "python main.py tune"),
    ("xgboost_", "python main.py tune"),
    ("catboost_", "python main.py tune"),
    ("tuning_svm_", "python main.py tune"),
    ("svm_kernel_comparison_", "python main.py tune"),
    ("optimizer_comparison_", "python main.py tune"),
    ("optimizer_convergence_", "python main.py tune"),
    ("kmeans_", "python main.py cluster"),
    ("agglomerative_", "python main.py cluster --algorithm agglomerative"),
    ("birch_", "python main.py cluster"),
    ("gmm_", "python main.py cluster"),
    ("cluster_", "python main.py cluster"),
    ("pca_", "python main.py dimred"),
    ("lda_", "python main.py dimred"),
    ("dimred_", "python main.py dimred"),
    ("validation_by_month_", "python main.py seasonal"),
    ("preprocessing_ablation_", "python main.py ablate"),
]

_LOOKUP = {}
for _group, _names in FIGURES.items():
    for _n in _names:
        _LOOKUP[("figure", _n)] = _group
for _group, _names in TABLES.items():
    for _n in _names:
        _LOOKUP[("table", _n)] = _group


def _task_in(name):
    for task in ("classification", "regression", "clustering"):
        if task in name:
            return task
    return None


def group_for(name, kind):
    """Group for one output name. Explicit names first, then prefix rules for suffixed variants."""
    hit = _LOOKUP.get((kind, name))
    if hit:
        return hit
    task = _task_in(name)
    if name.startswith("tuning_svm_") or name.startswith("svm_kernel_comparison_") \
            or name.startswith("optimizer_comparison_") or name.startswith("optimizer_convergence_"):
        return "models/regression" if task == "regression" else "models/classification"
    if name.startswith("confusion_matrix_val_"):
        return "models/classification"
    if name.startswith(("pca_", "lda_", "dimred_")):
        return "dimensionality_reduction" if task else "data_analysis"
    if name.startswith(("evidence_", "audit_", "investigation_")):
        return f"leakage/{task}" if task else "leakage/shared"
    if name.startswith("leakage_"):
        return "leakage/shared"
    if name.startswith(("birch_", "gmm_", "kmeans_", "agglomerative_", "cluster_")):
        return "models/clustering"
    if name.startswith("baseline_"):
        return f"models/{task}" if task else "_other"
    if name.startswith("validation_by_month_"):
        return "seasonal_analysis"
    if name.startswith("fig"):
        return "data_analysis"
    if name.startswith(("xgboost_", "logistic_regression_")):
        return "models/classification"
    if name.startswith("catboost_"):
        return "models/regression"
    return "_other"


def command_for(name):
    for prefix, command in COMMANDS:
        if name.startswith(prefix):
            return command
    return "python main.py analyze"


def _outputs_root(cfg=None):
    cfg = cfg or load_config()
    return ROOT / cfg["paths"]["outputs"]


def _move_into(src, dst, stats):
    """Move one output into its task folder. An identical leftover is dropped, never kept twice."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size and filecmp.cmp(src, dst, shallow=True):
        src.unlink()
        stats["dropped"] += 1
        return False
    try:
        os.replace(src, dst)
    except OSError:                                            # different filesystem: copy, then delete
        shutil.move(str(src), str(dst))
    stats["written"] += 1
    return True


def _sweep(src_dir, kind, stats):
    """Move every file in src_dir into src_dir/<group>/, so each output exists exactly once."""
    if not src_dir.is_dir():
        return
    placed = {}
    for src in sorted(p for p in src_dir.iterdir() if p.is_file()):
        group = group_for(src.stem, kind)
        placed[src.name] = group
        _move_into(src, src_dir / group / src.name, stats)
        stats[kind + "s"] += 1
        if group == "_other":
            stats["unclassified"].append(src.name)
    for old in sorted(p for p in src_dir.rglob("*") if p.is_file()):
        where = old.parent.relative_to(src_dir).as_posix()
        if placed.get(old.name, where) != where:                # this file now belongs in another folder
            old.unlink()
            stats["removed"] += 1


def _write_index(cfg, stats):
    out_root = _outputs_root(cfg)
    lines = [
        "# Organized output view",
        "",
        "Generated by `python organize_outputs.py` (also refreshed by `python main.py report`).",
        "",
        "Every figure and table has exactly one copy in the project, in the task folder listed below, so a reader",
        "can see which command produced which file. The flat `outputs/figures/` and `outputs/tables/` folders only",
        "hold what a command wrote since the last refresh; `python organize_outputs.py` moves those files here.",
        "",
    ]
    for kind, sub in (("figure", "figures"), ("table", "tables")):
        src_dir = out_root / sub
        if not src_dir.is_dir():
            continue
        for group in GROUP_ORDER:
            folder = src_dir / group
            if not folder.is_dir():
                continue
            files = sorted(p.name for p in folder.iterdir() if p.is_file())
            if not files:
                continue
            lines += [f"## {sub}/{group}", ""]
            lines += [f"- `{name}` - {command_for(Path(name).stem)}" for name in files]
            lines += [""]
    if stats["unclassified"]:
        lines += ["## Files with no group yet", ""]
        lines += [f"- `{name}`" for name in sorted(set(stats["unclassified"]))]
        lines += [""]
    (out_root / "ORGANIZED_FILES.md").write_text("\n".join(lines), encoding="utf-8")


def organize(cfg=None, quiet=False):
    """Move every output the commands wrote into its task folder. Safe to run repeatedly."""
    cfg = cfg or load_config()
    stats = {"figures": 0, "tables": 0, "written": 0, "dropped": 0, "removed": 0, "unclassified": []}
    out_root = _outputs_root(cfg)
    _sweep(out_root / "figures", "figure", stats)
    _sweep(out_root / "tables", "table", stats)
    _write_index(cfg, stats)
    if not quiet:
        print(f"  [outputs] {stats['figures']} figures and {stats['tables']} tables organized by task "
              f"({stats['written']} moved, {stats['dropped']} identical duplicates dropped, "
              f"{stats['removed']} stale files removed)", flush=True)
        if stats["unclassified"]:
            print(f"  [outputs] no group yet: {', '.join(sorted(set(stats['unclassified'])))}", flush=True)
    return stats


def organized_path(kind, name, cfg=None):
    """Path of the organized copy of one output, or None when it has not been generated."""
    ext = ".png" if kind == "figure" else ".csv"
    sub = "figures" if kind == "figure" else "tables"
    path = _outputs_root(cfg) / sub / group_for(name, kind) / f"{name}{ext}"
    return path if path.is_file() else None


def canonical_path(kind, name, cfg=None):
    ext = ".png" if kind == "figure" else ".csv"
    sub = "figures" if kind == "figure" else "tables"
    path = _outputs_root(cfg) / sub / f"{name}{ext}"
    return path if path.is_file() else None


def figure_href(name, cfg=None):
    """Link to use from a file in reports/: the organized copy when it exists, else the canonical file."""
    out_root = _outputs_root(cfg)
    path = organized_path("figure", name, cfg) or canonical_path("figure", name, cfg)
    if path is None:
        return None
    try:
        return "../" + path.relative_to(ROOT).as_posix()
    except ValueError:                                        # outputs/ configured outside the project
        return path.as_posix()


def table_path(name, cfg=None):
    """Canonical table first (that is what the commands write), then the organized copy."""
    return canonical_path("table", name, cfg) or organized_path("table", name, cfg)
