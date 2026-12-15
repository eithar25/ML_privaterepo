"""Task C: Agglomerative (hierarchical) clustering - the grid tuning and the like-for-like comparison.

This module is the TUNING half of Task C, in the same place and with the same name pattern as the project's other
tuners (`src/tuning/birch_tuning.py`, `src/tuning/gmm_tuning.py`): `tune_agglomerative(ctx, cfg)` is what
`python main.py cluster --algorithm agglomerative --tune` runs, after the untuned baseline in
`src/clustering/agglomerative.py` has written its row. Everything that chooses a setting happens here; the baseline
module owns the data boundary, the matrix, the estimator fit and the scoring, and this module imports them, so the
two halves cannot drift apart.

What the search does
--------------------
* The search is the complete grid over linkage x distance x k (one tree per linkage / distance pair, cut at every
  candidate k), ranked by silhouette with Davies-Bouldin as the tie-break. A coordinate-wise search was tried first
  and dropped: a k sweep limited to the linkage that wins at the baseline k can miss the best k of another family,
  and on this data it does.
* The grid runs on the SELECTION sample only. A candidate whose smallest cluster holds less than `min_cluster_share`
  (default 1%) of the sampled rows is ranked after every usable candidate: average and complete linkage chain one
  large group plus a few singleton groups on this matrix, and a singleton is not a segment. That is a documented
  constraint on the selection, not a change to the index.
* The selected configuration is refitted on the EVALUATION sample, the same rows the baseline was scored on, so the
  comparison is like-for-like. The k chart shows the silhouette the search optimised, measured on the selection
  sample; every number in the reported tables is measured on the held-apart evaluation sample.
* Sampling limits the claim, so the comparison reports a bootstrap interval for the silhouette gap, and
  `agglomerative_selection_stability.csv` shows whether a second, independent selection sample picks the same
  configuration.
* Internal indices are not ground truth. A higher silhouette means "more separated under this index", not "better
  segments"; reports/agglomerative.md carries that caveat.

Outputs (all written through `src/common.save_table` / `save_fig`, filed by `organize_outputs.py`)
--------------------------------------------------------------------------------------------------
  agglomerative_tuning_trials       every candidate, ranked
  agglomerative_tuned_results       the selected configuration, scored on the evaluation sample
  agglomerative_comparison          baseline and tuned side by side, with the bootstrap interval
  agglomerative_selection_stability the winning configuration from two independent selection samples
  agglomerative_stability           sweep-vs-estimator, linkage agreement, training-months-only refit
  agglomerative_cluster_sizes, agglomerative_cluster_profile   both models, on the evaluation rows
  agglomerative_k_selection, agglomerative_dendrogram, agglomerative_pca_tuned   figures
  artifacts/clustering_agglomerative.joblib  updated with the tuned model

Command
-------
  python main.py cluster --algorithm agglomerative --tune
"""
from __future__ import annotations

import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score

from src.clustering.agglomerative import (_cut, _fit, _pca_scatter, _profile, _scores, _tree,
                                          assert_within_scope, clustering_matrix, sample_split, settings)
from src.common import artifacts_dir, save_fig, save_table
from src.features.builders import feature_lists
from src.preprocessing.pipelines import make_preprocessor

# The search settings. The two sample sizes this module reads come from src/clustering/agglomerative.py; both
# modules read the same config block, tasks.clustering.agglomerative, and fall back to these defaults when a key is
# missing.
TUNING_DEFAULTS = {
    "linkage_metric_screen": [["ward", "euclidean"], ["complete", "euclidean"], ["average", "euclidean"],
                              ["complete", "cosine"], ["average", "cosine"],
                              ["complete", "manhattan"], ["average", "manhattan"]],
    "min_cluster_share": 0.01,      # a candidate is rejected when one of its clusters holds fewer rows than this
    "bootstrap_resamples": 300,     # resamples behind the silhouette-difference interval
    "bootstrap_sample": 2000,       # rows per resample
    "dendrogram_sample": 1500,      # rows drawn in the dendrogram figure
}


def tuning_settings(cfg):
    """The search settings, config values overriding the defaults above."""
    s = dict(TUNING_DEFAULTS)
    s.update(cfg["tasks"]["clustering"].get("agglomerative") or {})
    return s


def _shares(labels):
    """Smallest and largest cluster share, so a candidate with singleton clusters can be rejected."""
    shares = pd.Series(np.asarray(labels)).value_counts(normalize=True)
    return float(shares.min()), float(shares.max())


def _rank(frame):
    """Rank candidates by silhouette (higher first), Davies-Bouldin (lower first), usable candidates first.

    A candidate whose smallest cluster holds fewer than `min_cluster_share` of the sampled rows is not a
    segmentation of the bookings, it is a handful of outliers with their own group, so it ranks after every usable
    candidate. If every candidate is degenerate the least degenerate one is returned.
    """
    usable = frame[~frame["degenerate"]].sort_values(["silhouette", "davies_bouldin"], ascending=[False, True])
    if usable.empty:
        return frame.sort_values(["min_cluster_share", "silhouette"], ascending=[False, False])
    return pd.concat([usable, frame[frame["degenerate"]].sort_values("silhouette", ascending=False)])


def _bootstrap_silhouette_diff(X, labels_a, labels_b, resamples, sample_size, seed):
    """Bootstrap interval for silhouette(tuned) - silhouette(baseline) on the SAME rows.

    Per-row silhouette values are computed once per labelling; the resampling then only re-weights rows, so the
    interval answers "how much of this gap is sampling noise" without refitting anything.
    """
    sa = silhouette_samples(X, labels_a)
    sb = silhouette_samples(X, labels_b)
    rng = np.random.default_rng(seed)
    size = int(min(sample_size, len(X)))
    diffs = np.empty(resamples)
    for i in range(resamples):
        idx = rng.integers(0, len(X), size=size)
        diffs[i] = sb[idx].mean() - sa[idx].mean()
    return {"silhouette_diff": float(sb.mean() - sa.mean()),
            "diff_ci_low": float(np.quantile(diffs, 0.025)),
            "diff_ci_high": float(np.quantile(diffs, 0.975)),
            "bootstrap_resamples": int(resamples),
            "bootstrap_rows": size}


def _grid(X, rows, grid_cfgs, k_grid, min_share):
    """Search linkage x distance x k on ONE sample of rows and return the ranked grid with the winning config.

    The grid is complete rather than coordinate-wise: a k sweep restricted to the linkage that happened to win at
    the baseline k can miss the best k of another family, and on this data it does (ward/euclidean at k=2 is far
    ahead of every other candidate, but it does not always win the k=8 screen). One tree per linkage / distance
    pair is built once and cut at every candidate k, so the complete grid is still cheap.
    """
    Xs = X[rows]
    n_sel = len(rows)
    rows_out = []
    for linkage_method, metric in grid_cfgs:
        if linkage_method == "ward" and metric != "euclidean":
            continue                                # ward is defined on euclidean distances only
        t0 = time.perf_counter()
        tree = _tree(Xs, linkage_method, metric)
        build_time = time.perf_counter() - t0
        for k in k_grid:
            labels = _cut(tree, k)
            lo, hi = _shares(labels)
            rows_out.append({"linkage": linkage_method, "metric": metric, "k": k, **_scores(Xs, labels),
                             "min_cluster_share": round(lo, 4), "max_cluster_share": round(hi, 4),
                             "degenerate": lo < min_share, "sample_rows": n_sel,
                             "tree_time_s": round(build_time, 3)})
    ranked = _rank(pd.DataFrame(rows_out)).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    top = ranked.iloc[0]
    return ranked, str(top["linkage"]), str(top["metric"]), int(top["k"])


def _k_selection_figure(sweep, baseline_k, cfg, selection_rows):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for family, colour in zip(sweep["family"].unique(), ("#4f81bd", "#9bbb59")):
        d = sweep[sweep.family == family].sort_values("k")
        ax[0].plot(d.k, d.silhouette, "o-", color=colour, label=family)
        ax[1].plot(d.k, d.davies_bouldin, "o-", color=colour, label=family)
        ax[2].plot(d.k, d.calinski_harabasz, "o-", color=colour, label=family)
    ax[0].set_title("Silhouette (higher is better)")
    ax[1].set_title("Davies-Bouldin (lower is better)")
    ax[2].set_title("Calinski-Harabasz (higher is better)")
    for a in ax:
        a.axvline(baseline_k, color="#7f7f7f", ls=":", lw=1, label=f"baseline k={baseline_k}")
        a.set_xlabel("number of clusters k")
        a.legend(fontsize=7)
    fig.suptitle(f"Measured on the {selection_rows:,}-row SELECTION sample, the surface the search optimised. "
                 f"The reported baseline and tuned scores are measured on the held-apart evaluation sample.",
                 fontsize=8)
    save_fig(fig, cfg, "agglomerative_k_selection")


def _dendrogram_figure(X, rows, linkage_method, metric, k, cfg):
    tree = _tree(X[rows], linkage_method, metric)
    cut = (tree[len(tree) - k, 2] + tree[len(tree) - k + 1, 2]) / 2 if 1 < k < len(tree) + 1 else 0
    fig, ax = plt.subplots(figsize=(10, 5))
    dendrogram(tree, truncate_mode="lastp", p=30, ax=ax, no_labels=True, color_threshold=cut)
    if cut:
        ax.axhline(cut, color="#c0504d", ls="--", lw=1.2, label=f"cut for k={k}")
        ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"Truncated dendrogram ({linkage_method} / {metric}) on {len(rows):,} sampled bookings")
    ax.set_xlabel("clusters merged (30 largest branches shown)")
    ax.set_ylabel("merge distance")
    save_fig(fig, cfg, "agglomerative_dendrogram")


def tune_agglomerative(ctx, cfg):
    """Search linkage / distance / k, refit the winner on the evaluation sample, and compare it with the baseline.

    Re-derives the matrix, the two samples and the baseline labels from the same seeds as
    `src/clustering/agglomerative.py`, so the comparison is on exactly the rows the baseline row reports.
    """
    seed = cfg["project"]["seed"]
    ccfg = cfg["tasks"]["clustering"]
    s = settings(cfg)
    ts = tuning_settings(cfg)
    min_share = float(ts["min_cluster_share"])
    baseline_k = int(ccfg["baseline_k"])
    k_grid = [int(k) for k in ccfg["k_sweep"]]
    X, num, cat, pre, allowed = clustering_matrix(ctx, cfg)
    n_pool = len(allowed)
    _, sel_pos, eval_pos, sel_rows, eval_rows, n_sel, n_eval = sample_split(ctx, cfg, allowed)
    Xs, Xe = X[sel_pos], X[eval_pos]
    eval_note = f"disjoint seeded sample of {n_eval:,} allowed rows (seed {seed})"

    # The baseline row, refitted here on the same evaluation rows so the comparison is like-for-like.
    _, base_labels, base_time = _fit(Xe, "ward", "euclidean", baseline_k)
    base_scores = _scores(Xe, base_labels)

    # --- selection: linkage / distance / k, on the selection sample only ---------------------------------
    print(f"  [agglomerative] tuning: complete grid over "
          f"{len(ts['linkage_metric_screen'])} linkage/distance pairs x {len(k_grid)} k values, "
          f"on the {n_sel:,}-row selection sample", flush=True)
    trials, win_linkage, win_metric, win_k = _grid(X, sel_pos, ts["linkage_metric_screen"], k_grid, min_share)
    best = trials.iloc[0]
    print(f"  [agglomerative] tuned configuration: {win_linkage}/{win_metric}, k={win_k} "
          f"(selection-sample silhouette {best['silhouette']:.3f}, "
          f"smallest cluster {best['min_cluster_share']:.1%}, largest {best['max_cluster_share']:.1%})",
          flush=True)
    trials["selected"] = trials["rank"] == 1
    trials["measured_on"] = f"selection sample ({n_sel:,} allowed rows, seed {seed})"
    save_table(trials, cfg, "agglomerative_tuning_trials", index=False)

    # --- the same selection on a second, independent allowed sample: does the choice survive sampling? ---
    alt_pos = np.sort(np.random.default_rng(seed + 3).permutation(n_pool)[:n_sel])
    assert_within_scope(ctx, cfg, allowed[alt_pos])
    _, alt_linkage, alt_metric, alt_k = _grid(X, alt_pos, ts["linkage_metric_screen"], k_grid, min_share)
    save_table(pd.DataFrame([
        {"selection_sample": "primary", "seed": seed, "linkage": win_linkage, "metric": win_metric, "k": win_k,
         "matches_primary": True},
        {"selection_sample": "repeat", "seed": seed + 3, "linkage": alt_linkage, "metric": alt_metric, "k": alt_k,
         "matches_primary": (alt_linkage, alt_metric, alt_k) == (win_linkage, win_metric, win_k)}]),
        cfg, "agglomerative_selection_stability", index=False)

    # --- tuned model, refitted on the SAME evaluation sample as the baseline -----------------------------
    tuned_model, tuned_labels, tuned_time = _fit(Xe, win_linkage, win_metric, win_k)
    tuned_scores = _scores(Xe, tuned_labels)
    tuned = pd.DataFrame([{
        "algorithm": "agglomerative", "config": f"tuned ({win_linkage}/{win_metric}, k={win_k})",
        "linkage": win_linkage, "metric": win_metric, "requested_k": win_k,
        "n_clusters": tuned_scores["n_clusters"], "silhouette": tuned_scores["silhouette"],
        "davies_bouldin": tuned_scores["davies_bouldin"], "calinski_harabasz": tuned_scores["calinski_harabasz"],
        "n_rows": n_eval, "n_matrix_columns": X.shape[1], "fit_time_s": tuned_time,
        "scored_on": eval_note}])
    save_table(tuned, cfg, "agglomerative_tuned_results", index=False)

    # --- like-for-like comparison on the same rows, with a bootstrap interval on the silhouette gap ------
    ci = _bootstrap_silhouette_diff(Xe, base_labels, tuned_labels, int(ts["bootstrap_resamples"]),
                                    int(ts["bootstrap_sample"]), seed)
    ari_base_tuned = float(adjusted_rand_score(base_labels, tuned_labels))
    base_row = pd.DataFrame([{
        "algorithm": "agglomerative", "config": f"baseline (ward/euclidean, k={baseline_k})",
        "linkage": "ward", "metric": "euclidean", "requested_k": baseline_k,
        "n_clusters": base_scores["n_clusters"], "silhouette": base_scores["silhouette"],
        "davies_bouldin": base_scores["davies_bouldin"], "calinski_harabasz": base_scores["calinski_harabasz"],
        "n_rows": n_eval, "n_matrix_columns": X.shape[1], "fit_time_s": base_time, "scored_on": eval_note}])
    comparison = pd.concat([base_row.assign(model="baseline"), tuned.assign(model="tuned")], ignore_index=True)
    comparison["silhouette_vs_baseline"] = comparison.silhouette - base_scores["silhouette"]
    comparison["davies_bouldin_vs_baseline"] = comparison.davies_bouldin - base_scores["davies_bouldin"]
    comparison["ari_vs_other_model"] = ari_base_tuned
    for key, value in ci.items():
        comparison[key] = value
    save_table(comparison, cfg, "agglomerative_comparison", index=False)

    # --- stability checks (all of them inside the allowed rows) ------------------------------------------
    checks = [
        {"check": "sweep_vs_sklearn_ari",
         "value": float(adjusted_rand_score(base_labels, _cut(_tree(Xe, "ward", "euclidean"), baseline_k))),
         "rows": n_eval, "note": "scipy ward/euclidean cut at k vs scikit-learn AgglomerativeClustering, same rows"},
        {"check": "baseline_vs_tuned_ari", "value": ari_base_tuned, "rows": n_eval,
         "note": "how differently the two reported partitions split the same rows"},
        {"check": "selection_repeat_matches", "value": float((alt_linkage, alt_metric, alt_k) ==
                                                             (win_linkage, win_metric, win_k)),
         "rows": n_sel, "note": f"second selection sample chose {alt_linkage}/{alt_metric}, k={alt_k}"}]

    k_link = {m: _cut(_tree(Xe, m, "euclidean"), win_k) for m in ("ward", "complete", "average")}
    names = sorted(k_link)
    checks.append({"check": "linkage_agreement_at_tuned_k_ari",
                   "value": float(min(adjusted_rand_score(k_link[a], k_link[b])
                                      for i, a in enumerate(names) for b in names[i + 1:])),
                   "rows": n_eval,
                   "note": f"smallest pairwise ARI between {', '.join(names)} (euclidean) at k={win_k}"})

    # Does including the validation months move the segments? Both sides are allowed rows, so this is a
    # within-scope sensitivity check, not a test-set comparison.
    val_start = pd.Timestamp(cfg["split"]["val_start"])
    train_pos = np.flatnonzero((ctx.d["ArrivalDate"].to_numpy()[allowed] < val_start))
    if len(train_pos) >= n_eval:
        take = np.sort(np.random.default_rng(seed + 1).choice(train_pos, size=n_eval, replace=False))
        assert_within_scope(ctx, cfg, allowed[take])
        pre_t = make_preprocessor(num, cat, cfg, scale=True, task="clustering")
        Xt = pre_t.fit_transform(ctx.d.iloc[allowed[take]][num + cat])
        _, labels_allowed, _ = _fit(X[take], win_linkage, win_metric, win_k)
        _, labels_train_only, _ = _fit(Xt, win_linkage, win_metric, win_k)
        checks += [
            {"check": "train_only_vs_train_plus_val_ari",
             "value": float(adjusted_rand_score(labels_allowed, labels_train_only)), "rows": len(take),
             "note": "tuned config; preprocessing and fit on training months only vs training + validation months"},
            {"check": "train_only_silhouette", "value": float(silhouette_score(Xt, labels_train_only)),
             "rows": len(take), "note": "tuned config refitted with training-months preprocessing"},
            {"check": "train_plus_val_silhouette_same_rows",
             "value": float(silhouette_score(X[take], labels_allowed)), "rows": len(take),
             "note": "the same rows under the primary (training + validation) preprocessing"}]
    stability = pd.DataFrame(checks).round(4)
    stability["measured_on"] = "allowed rows only (before the locked test period)"
    save_table(stability, cfg, "agglomerative_stability", index=False)

    # --- figures, sizes, profiles, artifact ---------------------------------------------------------------
    fam = trials[(trials.linkage == win_linkage) & (trials.metric == win_metric)]
    fig_rows = fam.assign(family=f"selected family ({win_linkage}/{win_metric})")
    other = trials[(trials.linkage != win_linkage) | (trials.metric != win_metric)].iloc[0]
    fig_rows = pd.concat([fig_rows, trials[(trials.linkage == other.linkage) & (trials.metric == other.metric)]
                          .assign(family=f"next best family ({other.linkage}/{other.metric})")], ignore_index=True)
    _k_selection_figure(fig_rows, baseline_k, cfg, n_sel)

    drow = np.sort(np.random.default_rng(seed + 2).choice(n_pool, size=int(min(ts["dendrogram_sample"], n_pool)),
                                                          replace=False))
    assert_within_scope(ctx, cfg, allowed[drow])
    _dendrogram_figure(X, drow, win_linkage, win_metric, win_k, cfg)
    _pca_scatter(Xe, tuned_labels, f"Agglomerative tuned ({win_linkage}/{win_metric}, k={win_k}) in PCA space",
                 cfg, "agglomerative_pca_tuned", seed)

    sizes = pd.concat([pd.DataFrame({"model": m, "cluster": labels}).value_counts().rename("n_bookings").reset_index()
                       for m, labels in (("baseline", base_labels), ("tuned", tuned_labels))], ignore_index=True)
    save_table(sizes, cfg, "agglomerative_cluster_sizes", index=False)
    profiles = pd.concat([_profile(ctx, eval_rows, base_labels, num, cat).assign(model="baseline"),
                          _profile(ctx, eval_rows, tuned_labels, num, cat).assign(model="tuned")],
                         ignore_index=True)
    save_table(profiles, cfg, "agglomerative_cluster_profile", index=False)

    artifact_path = artifacts_dir(cfg) / "clustering_agglomerative.joblib"
    artifact = joblib.load(artifact_path) if artifact_path.is_file() else {
        "preprocessor": pre, "numeric_features": num, "categorical_features": cat, "allowed_rows": allowed,
        "selection_rows": sel_rows, "evaluation_rows": eval_rows,
        "settings": dict(s, **ts), "scope_rule": f"ArrivalDate < {pd.Timestamp(cfg['split']['test_start']).date()}"}
    artifact.update({"tuned": {"model": tuned_model, "linkage": win_linkage, "metric": win_metric, "k": win_k},
                     "comparison": ci})
    joblib.dump(artifact, artifact_path)

    print("\n  [agglomerative] baseline vs tuned, same held-apart evaluation rows:")
    print(comparison[["model", "config", "n_clusters", "silhouette", "davies_bouldin", "calinski_harabasz",
                      "fit_time_s"]].round(3).to_string(index=False))
    print(f"  [agglomerative] silhouette gap {ci['silhouette_diff']:+.3f} "
          f"(95% bootstrap interval {ci['diff_ci_low']:+.3f} to {ci['diff_ci_high']:+.3f}); "
          f"ARI between the two partitions {ari_base_tuned:.3f}")
    print("\n  [agglomerative] stability checks (allowed rows only):")
    print(stability[["check", "value", "rows"]].to_string(index=False))
    return {"tuned": tuned, "comparison": comparison, "trials": trials,
            "stability": stability, "profiles": profiles, "sizes": sizes}
