"""Task C: Agglomerative (hierarchical) clustering - the untuned baseline.

The assignment is Agglomerative Hierarchical Clustering. This module is the BASELINE half of Task C: the untuned
`ward` / `euclidean` fit at the project's `baseline_k`, its scores, its profile, its PCA figure, and the data
boundary both halves share. The grid tuning and the like-for-like comparison live in
`src/tuning/agglomerative_tuning.py`, which is the same split the other clustering models use
(`src/clustering/birch.py` + `src/tuning/birch_tuning.py`, `src/clustering/gmm.py` + `src/tuning/gmm_tuning.py`).

Data boundary, enforced in code
-------------------------------
Only rows before the locked test period may be used, for anything: the preprocessing statistics, the sample that
chooses linkage / distance / k, the fit, the scores, the profiles and the figures. `data_scope()` returns exactly
those rows (`ArrivalDate < split.test_start`, i.e. the training and validation months), `clustering_matrix()` builds
the matrix from them alone, and `assert_within_scope()` raises if a row from the test period ever reaches a fit or a
score. So the test split is untouched even though clustering is unsupervised: no test row contributes a mean, a
quantile, a one-hot level, a cluster label or a profile line. The count of excluded rows is printed on every run and
written to `agglomerative_data_scope.csv`.

Protocol, and why it is built this way
--------------------------------------
* Inputs: exactly the project's booking-time clustering features (`tasks.clustering`), through the same
  preprocessing as K-Means / BIRCH / GMM (`make_preprocessor(..., scale=True, task="clustering")`). No label is used
  in fitting, screening or selection; `IsCanceled` and `ADR` appear only in the post-hoc profile, after the clusters
  are fixed.
* Hierarchical clustering needs the full pairwise distance matrix and cannot label a point it was not fitted on, so
  it runs on a seeded SAMPLE of the allowed rows. The project's own Milestone 2 plan asks for the sampled run with a
  dendrogram, so this is the documented method, not a shortcut.
* Selection sample and evaluation sample are DISJOINT, and both are drawn from the allowed rows by `sample_split()`
  with the project seed. The baseline and the tuned configuration are refitted on the same evaluation sample and
  scored there, so both reported rows come from the same rows, and no row that helped choose a hyper-parameter is
  scored.
* The baseline is untuned by definition: `ward` linkage, `euclidean` distance, `n_clusters = tasks.clustering
  .baseline_k`, the same convention as K-Means, BIRCH and GMM. Everything that chooses a setting is in
  `src/tuning/agglomerative_tuning.py`.
* Internal indices are not ground truth. Silhouette / Davies-Bouldin / Calinski-Harabasz reward compact, roughly
  spherical groups, and on this matrix the best k is small for every algorithm in the project (K-Means, BIRCH and
  GMM all pick k=2). A higher silhouette means "more separated under this index", not "better segments". The
  profile in original units, the cluster sizes, the k-sweep table and reports/agglomerative.md carry that caveat.

Commands
--------
  python main.py cluster --algorithm agglomerative            # this module: baseline only (fast)
  python main.py cluster --algorithm agglomerative --tune     # baseline + src/tuning/agglomerative_tuning.py
"""
from __future__ import annotations

import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage as scipy_linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.common import artifacts_dir, save_fig, save_table
from src.features.builders import feature_lists
from src.preprocessing.pipelines import make_preprocessor

# The two sample sizes this model needs. The search settings (grid, min cluster share, bootstrap, dendrogram) sit
# in src/tuning/agglomerative_tuning.py, next to the code that uses them; both modules read the same config block,
# tasks.clustering.agglomerative, and fall back to these defaults when a key is missing.
DEFAULTS = {
    "selection_sample": 6000,       # rows the tuning module uses to choose linkage / distance / k
    "evaluation_sample": 8000,      # disjoint rows the baseline and the tuned model are both scored on
}

# scipy names the L1 distance "cityblock"; scikit-learn accepts "manhattan". The config uses the estimator's
# spelling and the sweep translates it.
_SCIPY_METRIC = {"manhattan": "cityblock", "cityblock": "cityblock", "euclidean": "euclidean", "cosine": "cosine"}


def settings(cfg):
    """The sample sizes, config values overriding the defaults above."""
    s = dict(DEFAULTS)
    s.update(cfg["tasks"]["clustering"].get("agglomerative") or {})
    return s


# ------------------------------------------------------------------------------------------------ data boundary
def data_scope(ctx, cfg):
    """Boolean mask of the rows this task may touch: everything before the locked test period.

    `split.test_start` is the same boundary `src/data/splitting.py` uses, so this cannot drift from the split.
    """
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    return (ctx.d["ArrivalDate"] < test_start).to_numpy()


def assert_within_scope(ctx, cfg, rows):
    """Refuse to continue if any row comes from the test period. Called before every fit and every score."""
    rows = np.asarray(rows)
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    dates = ctx.d["ArrivalDate"].to_numpy()[rows]
    late = dates >= test_start
    if late.any():
        raise PermissionError(
            f"Agglomerative clustering: {int(late.sum())} row(s) at or after {test_start.date()} reached the "
            f"workflow. Only rows before the locked test period may be used.")


def clustering_matrix(ctx, cfg):
    """(X, num, cat, preprocessor, rows): the matrix built from allowed rows only, and their positions in ctx.d."""
    num, cat = feature_lists(cfg, "clustering")
    rows = np.flatnonzero(data_scope(ctx, cfg))
    assert_within_scope(ctx, cfg, rows)
    pre = make_preprocessor(num, cat, cfg, scale=True, task="clustering")
    X = pre.fit_transform(ctx.d.iloc[rows][num + cat])
    return X, num, cat, pre, rows


# ------------------------------------------------------------------------------------------------- scoring
def _scores(X, labels):
    """Internal indices for one labelling. NaN when the labelling is degenerate (fewer than two groups)."""
    labels = np.asarray(labels)
    n = int(len(np.unique(labels)))
    if n < 2 or n >= len(labels):
        return {"n_clusters": n, "silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {"n_clusters": n,
            "silhouette": float(silhouette_score(X, labels)),
            "davies_bouldin": float(davies_bouldin_score(X, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(X, labels))}


def _tree(X, linkage_method, metric):
    """The full hierarchical tree for one linkage / distance pair.

    The tree does not depend on k, so the tuning module builds one tree per pair and cuts it at every candidate k,
    which is why the complete k sweep costs almost nothing. Ward / euclidean gives the same tree scikit-learn's
    AgglomerativeClustering builds; the agreement is recorded in `agglomerative_stability.csv`.
    """
    return scipy_linkage(pdist(X, metric=_SCIPY_METRIC.get(metric, metric)), method=linkage_method)


def _cut(tree, k):
    """Cut a tree into k groups. `maxclust` can return fewer groups than asked when merges are tied."""
    return fcluster(tree, t=k, criterion="maxclust")


def _fit(X, linkage_method, metric, k):
    """scikit-learn AgglomerativeClustering, the estimator this task is about."""
    model = AgglomerativeClustering(n_clusters=k, linkage=linkage_method, metric=metric)
    t0 = time.perf_counter()
    labels = model.fit_predict(X)
    return model, labels, time.perf_counter() - t0


# ------------------------------------------------------------------------------------------------- samples
def sample_split(ctx, cfg, allowed=None):
    """The two disjoint seeded samples, and the allowed rows they are drawn from.

    Returns (allowed, sel_pos, eval_pos, sel_rows, eval_rows, n_sel, n_eval). `sel_pos` / `eval_pos` index the
    allowed-rows matrix (`clustering_matrix`); `sel_rows` / `eval_rows` are positions in `ctx.d`, which the profiles
    need. Both modules call this, so the baseline and the tuning always work on exactly the same rows.
    """
    seed = cfg["project"]["seed"]
    s = settings(cfg)
    if allowed is None:
        allowed = np.flatnonzero(data_scope(ctx, cfg))
    n_pool = len(allowed)
    perm = np.random.default_rng(seed).permutation(n_pool)
    n_sel = int(min(s["selection_sample"], n_pool // 2))
    n_eval = int(min(s["evaluation_sample"], n_pool - n_sel))
    sel_pos, eval_pos = np.sort(perm[:n_sel]), np.sort(perm[n_sel:n_sel + n_eval])
    sel_rows, eval_rows = allowed[sel_pos], allowed[eval_pos]          # positions in ctx.d, for the profiles
    assert_within_scope(ctx, cfg, np.concatenate([sel_rows, eval_rows]))
    return allowed, sel_pos, eval_pos, sel_rows, eval_rows, n_sel, n_eval


# ------------------------------------------------------------------------------------------------- profiles
def _profile(ctx, rows, labels, num, cat):
    """Cluster profile in ORIGINAL units. Cancellation and ADR are post-hoc description only, never inputs."""
    frame = ctx.d.iloc[rows].copy()
    frame["cluster"] = labels
    g = frame.groupby("cluster")
    out = pd.DataFrame({"size": g.size(), "share_%": (g.size() / len(frame) * 100).round(1)})
    for c in num:
        out[f"mean_{c}"] = g[c].mean().round(2)
    for c in cat:
        out[f"top_{c}"] = g[c].agg(
            lambda s: f"{s.value_counts().index[0]} ({s.value_counts(normalize=True).iloc[0]:.0%})")
    out["posthoc_cancel_rate"] = g["IsCanceled"].mean().round(3)
    out["posthoc_mean_ADR"] = g["ADR"].mean().round(2)
    out.index.name = "cluster"
    return out.reset_index()


def _pca_scatter(X, labels, title, cfg, name, seed):
    pca = PCA(n_components=2, random_state=seed).fit(X)
    Z = pca.transform(X)
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", s=5, alpha=.6)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    ax.set_title(title)
    ax.legend(*sc.legend_elements(), title="cluster", loc="best", fontsize=7)
    save_fig(fig, cfg, name)


# ---------------------------------------------------------------------------------------------------- driver
def run_agglomerative(ctx, cfg):
    """Fit the untuned baseline and write its row, figure, sizes, profile and artifact.

    The tuning half is `src/tuning/agglomerative_tuning.py::tune_agglomerative`, which re-derives the same matrix,
    samples and baseline labels from the same seeds and then scores the tuned configuration on the same rows.
    """
    seed = cfg["project"]["seed"]
    ccfg = cfg["tasks"]["clustering"]
    baseline_k = int(ccfg["baseline_k"])
    X, num, cat, pre, allowed = clustering_matrix(ctx, cfg)
    n_pool = len(allowed)
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    print(f"  [agglomerative] scope: {n_pool:,} rows before {test_start.date()} "
          f"(training + validation); {len(ctx.d) - n_pool:,} later rows excluded and never read", flush=True)
    print(f"  [agglomerative] matrix {X.shape} ({len(num)} numeric + {len(cat)} categorical source features), "
          f"preprocessing fitted on those rows only", flush=True)
    save_table(pd.DataFrame([{
        "rows_total": len(ctx.d), "rows_allowed": n_pool,
        "rows_excluded_after_test_start": len(ctx.d) - n_pool,
        "scope_rule": f"ArrivalDate < {test_start.date()} (split.test_start); test period never read",
        "preprocessing_fitted_on": "allowed rows only", "selection_sample": int(settings(cfg)["selection_sample"]),
        "evaluation_sample": int(settings(cfg)["evaluation_sample"])}]), cfg, "agglomerative_data_scope", index=False)

    allowed, sel_pos, eval_pos, sel_rows, eval_rows, n_sel, n_eval = sample_split(ctx, cfg, allowed)
    Xs, Xe = X[sel_pos], X[eval_pos]
    print(f"  [agglomerative] selection sample {n_sel:,}, evaluation sample {n_eval:,} (disjoint, seed {seed})",
          flush=True)

    eval_note = f"disjoint seeded sample of {n_eval:,} allowed rows (seed {seed})"

    # --- baseline: ward / euclidean at the project's baseline k, untuned ---------------------------------
    base_model, base_labels, base_time = _fit(Xe, "ward", "euclidean", baseline_k)
    base_scores = _scores(Xe, base_labels)
    base = pd.DataFrame([{
        "algorithm": "agglomerative", "config": f"baseline (ward/euclidean, k={baseline_k})",
        "linkage": "ward", "metric": "euclidean", "requested_k": baseline_k,
        "n_clusters": base_scores["n_clusters"], "silhouette": base_scores["silhouette"],
        "davies_bouldin": base_scores["davies_bouldin"], "calinski_harabasz": base_scores["calinski_harabasz"],
        "n_rows": n_eval, "n_matrix_columns": X.shape[1], "fit_time_s": base_time,
        "scored_on": eval_note}])
    save_table(base, cfg, "agglomerative_baseline_results", index=False)
    print(f"  [agglomerative] baseline ward/euclidean k={baseline_k}: "
          f"silhouette={base_scores['silhouette']:.3f} DB={base_scores['davies_bouldin']:.3f} "
          f"({base_time:.1f}s on {n_eval:,} held-apart rows)", flush=True)

    _pca_scatter(Xe, base_labels, f"Agglomerative baseline (ward/euclidean, k={baseline_k}) in PCA space",
                 cfg, "agglomerative_pca_baseline", seed)

    artifact = {"preprocessor": pre, "numeric_features": num, "categorical_features": cat,
                "baseline": {"model": base_model, "linkage": "ward", "metric": "euclidean", "k": baseline_k},
                "allowed_rows": allowed, "selection_rows": sel_rows, "evaluation_rows": eval_rows,
                "settings": settings(cfg), "scope_rule": f"ArrivalDate < {test_start.date()}"}
    joblib.dump(artifact, artifacts_dir(cfg) / "clustering_agglomerative.joblib")

    sizes = pd.DataFrame({"model": "baseline", "cluster": base_labels}).value_counts().rename(
        "n_bookings").reset_index()
    save_table(sizes, cfg, "agglomerative_cluster_sizes", index=False)
    profile = _profile(ctx, eval_rows, base_labels, num, cat).assign(model="baseline")
    save_table(profile, cfg, "agglomerative_cluster_profile", index=False)
    return {"baseline": base, "sizes": sizes, "profile": profile}
