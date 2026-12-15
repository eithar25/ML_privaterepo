## Agglomerative clustering: baseline and tuned

The code is split the way the project splits its other clustering models: the untuned baseline and the shared
protocol (the data boundary, the matrix, the estimator fit, the scoring, the profile) are
`src/clustering/agglomerative.py`, and the grid tuning with the like-for-like comparison is
`src/tuning/agglomerative_tuning.py`, next to `birch_tuning.py` and `gmm_tuning.py`. One command still runs both.

I fitted Agglomerative (hierarchical) clustering to the bookings, using the team's clustering features and the same
preprocessing as the other clustering models: `LeadTime`, `TotalNights`, `TotalGuests`, `HasKids`, `MarketSegment`,
`CustomerType`, one-hot encoded and standardised, 16 columns in total. No label is used to fit, screen or choose
anything; `IsCanceled` and `ADR` are only described afterwards.

### The data boundary

Only rows **before the locked test period** are used, for everything: the preprocessing statistics, the sample that
chooses the parameters, the fit, the scores, the profiles and the figures. `ArrivalDate < 2017-05-01` is the same
boundary `src/data/splitting.py` uses, so it cannot drift from the split. On this data that is 41,754 rows (the
training and validation months); the 11,288 rows from the test period are never read, not even to compute a mean, a
quantile, a one-hot level or a cluster profile. `src/clustering/agglomerative.py` enforces it in code: `data_scope()` returns the
allowed rows, the matrix is built from them alone, and `assert_within_scope()` raises if a later row ever reaches a
fit or a score. The run prints the counts and writes them to
[`agglomerative_data_scope.csv`](../outputs/tables/models/clustering/agglomerative_data_scope.csv).

Hierarchical clustering builds a full pairwise distance matrix and cannot label a booking it was not fitted on, so
it runs on a seeded sample of the allowed rows, as the plan for this milestone says ("Agglomerative, sampled, with a
dendrogram"). The run uses two disjoint samples, both drawn with the project seed 42:

| sample | rows | what it is for |
|---|---:|---|
| selection | 6,000 | chooses linkage, distance and k |
| evaluation | 8,000 | the rows both reported models are scored on |

The baseline and the tuned model are refitted on the same evaluation rows, so the two numbers below come from the
same bookings, and no row that helped choose a setting is scored. The k chart below plots the silhouette the search
optimised, measured on the **selection** sample; every number in the tables is measured on the **held-apart
evaluation** sample, which is a different set of rows.

### Baseline

The untuned baseline is the estimator's default family at the project's baseline k: `ward` linkage, `euclidean`
distance, `n_clusters = 8`.

### Tuning

The search is `src/tuning/agglomerative_tuning.py::tune_agglomerative`; it imports the matrix, the samples and the
estimator helpers from the baseline module, so both halves work on the same rows.

I searched the complete grid over linkage (`ward`, `complete`, `average`), distance (`euclidean`, `cosine`,
`manhattan`) and k (`2`-`10`), 63 candidates, and ranked them by silhouette, with Davies-Bouldin as the tie-break.
One tree is built per linkage / distance pair and cut at every k, so the whole grid costs about 15 seconds. A
candidate whose smallest cluster holds fewer than 1% of the sampled rows is ranked last: `average` and `complete`
linkage chain one large group plus a few singleton groups on this matrix, and a singleton is not a segment.

The grid picked `ward` / `euclidean` with **k = 2**.

### Results, on the same 8,000 held-apart evaluation rows

| model | linkage / distance | k | silhouette | Davies-Bouldin | Calinski-Harabasz | fit time |
|---|---|---:|---:|---:|---:|---:|
| baseline (untuned) | ward / euclidean | 8 | 0.210 | 1.558 | 1,921 | 1.0 s |
| tuned | ward / euclidean | 2 | 0.459 | 0.872 | 2,962 | 0.9 s |

The tuned model gains **+0.249 silhouette** over the baseline, with a bootstrap 95% interval of
**+0.241 to +0.257** (300 resamples of 2,000 evaluation rows), so the gap is far larger than sampling noise. The
Davies-Bouldin index moves the same way (1.558 to 0.872). The two partitions are very different: the adjusted Rand
index between them is 0.07.

[Baseline row](../outputs/tables/models/clustering/agglomerative_baseline_results.csv) ·
[tuned row](../outputs/tables/models/clustering/agglomerative_tuned_results.csv) ·
[side by side with the interval](../outputs/tables/models/clustering/agglomerative_comparison.csv) ·
[all 63 candidates](../outputs/tables/models/clustering/agglomerative_tuning_trials.csv)

![Silhouette, Davies-Bouldin and Calinski-Harabasz against k](../outputs/figures/models/clustering/agglomerative_k_selection.png)

![Truncated dendrogram of the winning configuration](../outputs/figures/models/clustering/agglomerative_dendrogram.png)

### What the two models actually find

The baseline's eight groups are balanced (6.8% to 20.7% of the rows) and differ in lead time, stay length, guests,
market segment and post-hoc cancellation rate:

| baseline cluster | size | mean lead time | mean nights | mean guests | top market segment | cancellation rate | mean ADR |
|---:|---:|---:|---:|---:|---|---:|---:|
| 0 | 969 | 56.4 | 4.66 | 1.99 | Offline TA/TO (50%) | 0.192 | 93.29 |
| 1 | 1,656 | 107.5 | 4.38 | 2.28 | Online TA (96%) | 0.411 | 112.08 |
| 2 | 544 | 100.3 | 3.07 | 1.00 | Online TA (37%) | 0.278 | 87.63 |
| 3 | 1,471 | 62.1 | 2.07 | 2.07 | Online TA (93%) | 0.355 | 109.48 |
| 4 | 845 | 4.1 | 1.97 | 2.02 | Online TA (63%) | 0.130 | 106.73 |
| 5 | 1,007 | 12.2 | 1.83 | 1.00 | Online TA (38%) | 0.150 | 88.39 |
| 6 | 724 | 138.5 | 2.93 | 2.02 | Online TA (37%) | 0.289 | 91.41 |
| 7 | 784 | 70.4 | 3.33 | 3.30 | Online TA (77%) | 0.327 | 144.22 |

The tuned model splits the same rows into two groups: 7,216 bookings (90.2%) and 784 (9.8%). The small group is
exactly the baseline's cluster 7, the bookings that include children (mean guests 3.30, mean ADR 144.22 against
101.18 for the rest, cancellation rate 0.327 against 0.278). So the tuned model is a coarse split of one distinct
segment from everything else, not eight comparable segments.

### What the tuning result does and does not say

* **The k = 2 split is not an artefact of one linkage.** At k = 2 every linkage and distance pair tried produces
  essentially the same partition (adjusted Rand index 0.998 between ward, complete and average with euclidean
  distance, so the same split apart from a few rows), and all six usable pairs tie at the same silhouette on the
  selection sample. Above k = 2 the linkages disagree.
* **The choice survives a second sample.** Repeating the whole selection on an independent 6,000-row allowed sample
  (seed 45) chose `ward` / `euclidean`, k = 2 again.
  [Selection stability](../outputs/tables/models/clustering/agglomerative_selection_stability.csv)
* **The validation months do not change the segments.** Fitting the tuned configuration with preprocessing and fit
  restricted to the training months only, on the same rows, reproduces the same segments (adjusted Rand index 1.000,
  silhouette 0.449 against 0.451 for the training + validation preprocessing). Both sides are allowed rows, so this
  is a within-scope sensitivity check, not a test-set comparison.
  [Stability checks](../outputs/tables/models/clustering/agglomerative_stability.csv)
* **Silhouette is not ground truth.** It rewards compact, well-separated groups, and on this matrix the index has one
  clear boundary and then a flat plateau: on the selection sample k = 2 scores 0.460, while every k from 3 to 10
  scores between 0.197 and 0.233. The stored K-Means sweep in the project behaves the same way (0.686 at k = 2
  against 0.198 at k = 8), and BIRCH's and GMM's tuned runs both pick k = 2. The tuned Agglomerative result is
  therefore consistent with the rest of the team, and it also means "best by silhouette" is not the same as "most
  useful segmentation".
* **A finer k is a choice, not an improvement the index supports.** If the report needs more than two segments, the
  balanced option is the k = 8 baseline (eight groups, 6.8%-20.7% of the rows, silhouette 0.210); k = 3 and k = 4
  score 0.233 on the selection sample, which is the same plateau. The submitted "tuned" row follows the project's
  own rule (highest silhouette, no singleton clusters), so it stays k = 2.
* **The stored tables from the other clustering models were produced with an earlier clustering feature list**
  (20 matrix columns, from before the leakage revision) and on their own samples, so their silhouette values should
  not be compared with the numbers above until they are re-run on the current 6-feature list.

### Reproducing

```bash
python main.py cluster --algorithm agglomerative            # baseline only, about 5 s (src/clustering/agglomerative.py)
python main.py cluster --algorithm agglomerative --tune     # baseline + grid tuning, about 1.5 min (src/tuning/agglomerative_tuning.py)
python organize_outputs.py                                  # optional: refreshes outputs/ORGANIZED_FILES.md
python tests/run_tests.py                                   # the project's own runner, no pytest needed
pytest -q tests/test_agglomerative.py                       # the same checks, if pytest is installed
```

`python tests/run_tests.py` runs the five test modules the project's runner imports (56 checks in total), and
`tests/test_agglomerative.py` adds 11 of them: the scipy sweep against the scikit-learn estimator, the
ranking rule with and without a singleton cluster, the disjointness and reproducibility of the two samples, the
test-period guard, the bootstrap interval, that no label can enter the matrix, the settings fallback, and that the
search lives in `src/tuning/` while the fit lives in `src/clustering/`. `pytest` covers the same checks
plus the other modules; the numbers above were produced by `python main.py cluster --algorithm agglomerative --tune`
on a clean copy of the project.

The fitted models, the preprocessor and the sample row indices are saved in
`artifacts/clustering_agglomerative.joblib` (the baseline writes it, the tuning adds the tuned model to it), and
every setting lives under `tasks.clustering.agglomerative` in
`config.yaml`.
