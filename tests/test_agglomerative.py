"""Tests for the Agglomerative (hierarchical) clustering work: the baseline and the grid tuning.

The code is split the way the project splits its other clustering models: the untuned baseline and the shared
protocol live in `src/clustering/agglomerative.py`, the search lives in `src/tuning/agglomerative_tuning.py`. The
checks below follow that split, and one of them asserts it.

Fast where it can be (synthetic arrays), and it loads the real context once for the data-boundary checks, which are
the ones that would be expensive to get wrong: no row from the locked test period may reach the workflow.

Run with `python tests/run_tests.py` (no pytest needed) or `pytest -q tests/test_agglomerative.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:                                                          # python tests/run_tests.py
    from test_milestone1 import ctx
except ImportError:                                           # pytest
    from tests.test_milestone1 import ctx
import src.clustering.agglomerative as ag                     # noqa: E402
import src.tuning.agglomerative_tuning as at                  # noqa: E402
from src.common import load_config                            # noqa: E402


def _blobs(n=300, seed=0):
    """Two well-separated blobs: a partition any index can see."""
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(0, .3, size=(n, 4)), rng.normal(4, .3, size=(n, 4))])


# --------------------------------------------------------------------------------------------- data boundary
def test_data_scope_excludes_every_test_period_row():
    cfg, c = ctx()
    allowed = ag.data_scope(c, cfg)
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    dates = c.d["ArrivalDate"]
    assert allowed.sum() == int((dates < test_start).sum())
    assert not (dates[allowed] >= test_start).any(), "a test-period row is inside the allowed scope"
    assert int((~allowed).sum()) > 0, "this check is meaningless if nothing is excluded"


def test_test_period_row_is_refused_by_the_guard():
    cfg, c = ctx()
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    late = np.flatnonzero((c.d["ArrivalDate"] >= test_start).to_numpy())[:1]
    assert len(late) == 1
    try:
        ag.assert_within_scope(c, cfg, late)
    except PermissionError:
        return
    raise AssertionError("a test-period row must raise, not pass silently")


def test_matrix_is_fitted_on_allowed_rows_only():
    cfg, c = ctx()
    allowed = ag.data_scope(c, cfg)
    X, num, cat, pre, rows = ag.clustering_matrix(c, cfg)
    assert len(X) == int(allowed.sum())
    assert np.array_equal(rows, np.flatnonzero(allowed))
    assert "IsCanceled" not in num + cat and "ADR" not in num + cat


# ----------------------------------------------------------------------------------------------- the protocol
def test_cut_matches_scikit_learn_estimator():
    from sklearn.metrics import adjusted_rand_score
    X = _blobs()
    for k in (2, 3, 4):
        swept = ag._cut(ag._tree(X, "ward", "euclidean"), k)
        _, fitted, _ = ag._fit(X, "ward", "euclidean", k)
        assert adjusted_rand_score(swept, fitted) == 1.0, f"scipy cut and sklearn disagree at k={k}"


def test_ranking_puts_singleton_candidates_last():
    frame = pd.DataFrame([
        {"linkage": "average", "metric": "euclidean", "k": 8, "silhouette": 0.90, "davies_bouldin": 0.5,
         "min_cluster_share": 0.0005, "degenerate": True},
        {"linkage": "ward", "metric": "euclidean", "k": 8, "silhouette": 0.20, "davies_bouldin": 1.4,
         "min_cluster_share": 0.06, "degenerate": False}])
    ranked = at._rank(frame)
    assert ranked.iloc[0].linkage == "ward", "a candidate with a singleton cluster must not win on silhouette"
    assert ranked.iloc[1].degenerate


def test_ranking_uses_davies_bouldin_as_tie_break():
    frame = pd.DataFrame([
        {"linkage": "ward", "metric": "euclidean", "k": 2, "silhouette": 0.40, "davies_bouldin": 1.2,
         "min_cluster_share": 0.1, "degenerate": False},
        {"linkage": "complete", "metric": "euclidean", "k": 2, "silhouette": 0.40, "davies_bouldin": 0.8,
         "min_cluster_share": 0.1, "degenerate": False}])
    assert at._rank(frame).iloc[0].linkage == "complete"


def test_selection_and_evaluation_samples_are_disjoint_and_reproducible():
    cfg, c = ctx()
    allowed, sel_pos, eval_pos, sel_rows, eval_rows, n_sel, n_eval = ag.sample_split(c, cfg)
    assert len(allowed) == int(ag.data_scope(c, cfg).sum())
    assert not set(sel_rows.tolist()) & set(eval_rows.tolist()), "the two samples overlap"
    assert n_sel == min(ag.settings(cfg)["selection_sample"], len(allowed) // 2)
    assert n_eval == min(ag.settings(cfg)["evaluation_sample"], len(allowed) - n_sel)
    again = ag.sample_split(c, cfg)
    assert np.array_equal(sel_pos, again[1]) and np.array_equal(eval_pos, again[2]), "the split is not seeded"


def test_bootstrap_interval_is_ordered_and_sees_a_clear_gap():
    X = _blobs()
    good = (X[:, 0] > 2).astype(int)                          # the real split
    bad = np.random.default_rng(1).integers(0, 2, size=len(X))
    ci = at._bootstrap_silhouette_diff(X, bad, good, resamples=60, sample_size=200, seed=42)
    assert ci["diff_ci_low"] <= ci["silhouette_diff"] <= ci["diff_ci_high"]
    assert ci["diff_ci_low"] > 0, "a clearly better partition must give an interval above zero"


def test_settings_read_config_and_fall_back_to_defaults():
    cfg = load_config()
    s = ag.settings(cfg)
    ts = at.tuning_settings(cfg)
    assert s["evaluation_sample"] == cfg["tasks"]["clustering"]["agglomerative"]["evaluation_sample"]
    assert ts["min_cluster_share"] > 0
    cfg_min = {"tasks": {"clustering": {}}}                   # a config without the block still runs
    assert ag.settings(cfg_min)["selection_sample"] == ag.DEFAULTS["selection_sample"]
    assert at.tuning_settings(cfg_min)["min_cluster_share"] == at.TUNING_DEFAULTS["min_cluster_share"]


def test_every_screened_pair_is_valid_for_the_estimator():
    cfg = load_config()
    for linkage_method, metric in at.tuning_settings(cfg)["linkage_metric_screen"]:
        assert linkage_method in ("ward", "complete", "average")
        assert metric in ("euclidean", "cosine", "manhattan")
        assert not (linkage_method == "ward" and metric != "euclidean")


def test_baseline_module_fits_and_tuning_module_searches():
    """The split the project uses: src/clustering/<model>.py fits, src/tuning/<model>_tuning.py chooses."""
    assert hasattr(ag, "run_agglomerative") and hasattr(ag, "clustering_matrix") and hasattr(ag, "_fit")
    assert hasattr(at, "tune_agglomerative") and hasattr(at, "_grid") and hasattr(at, "_rank")
    assert not hasattr(ag, "_grid"), "the search must live in src/tuning/agglomerative_tuning.py"
    assert at.sample_split is ag.sample_split, "both halves must draw the same rows from the same helper"
