## Gaussian Mixture Model (GMM) — Baseline and Tuning

### 1. Objective

The Gaussian Mixture Model (GMM) was applied to discover
natural booking segments based on booking-time characteristics
using unsupervised learning.

### 2. Features and Preprocessing

A total of 53,042 cleaned bookings were used.

The following six features were selected:

- LeadTime
- TotalNights
- TotalGuests
- HasKids
- MarketSegment
- CustomerType

Numerical features were processed using median imputation
and standardization, with winsorization and logarithmic
transformation applied to selected skewed features.

Categorical features were encoded using one-hot encoding,
producing a final representation of 16 dimensions.

Neither IsCanceled nor ADR was used as an input feature
for clustering. ADR was used for post-clustering interpretation.

### 3. Baseline Configuration

The baseline Gaussian Mixture Model used:

- Number of components: 2
- Covariance type: diagonal
- Number of initializations: 2
- Random state: 42

Diagonal covariance allows each component to have its own
feature variances while assuming zero covariance between
different features within each component.

### 4. Hyperparameter Optimization

An exhaustive grid search was performed over the following
parameter combinations:

| Hyperparameter | Values |
|---|---|
| n_components | 2, 3, 4, 5, 6, 8 |
| covariance_type | diag, tied |

A total of 12 configurations were evaluated.

The Silhouette Score was used as the primary selection
criterion, while the Davies-Bouldin Index was used as a
secondary evaluation metric.

Only converged configurations were considered for selection.

The Silhouette Score was calculated using a reproducible
sample of 10,000 bookings to reduce computational cost.

### 5. Baseline vs Tuned Results

| Metric | Baseline | Tuned |
|---|---:|---:|
| Number of Components | 2 | 2 |
| Covariance Type | diag | tied |
| Silhouette Score | 0.178 | 0.458 |
| Davies-Bouldin Index | 1.733 | 0.882 |

The selected configuration used two components with tied
covariance.

Tied covariance allows all components to share a full
covariance matrix, capturing feature correlations while
maintaining a common covariance structure.

The tuned configuration achieved the highest Silhouette Score
and the lowest Davies-Bouldin Index among the evaluated
configurations, indicating improved cluster separation
according to both internal evaluation metrics.

### 6. Baseline Cluster Profiles

| Feature | Cluster 0 | Cluster 1 |
|---|---:|---:|
| Number of Bookings | 49,874 | 3,168 |
| Mean Lead Time | 81.80 | 18.95 |
| Mean Stay Nights | 3.23 | 2.01 |
| Kids Share | 0.10 | 0.02 |
| Mean ADR | 114.10 | 73.16 |
| Most Common Segment | Online TA | Corporate |

### 7. Tuned Cluster Profiles

| Feature | Cluster 0 | Cluster 1 |
|---|---:|---:|
| Number of Bookings | 5,220 | 47,822 |
| Percentage of Bookings | 9.84% | 90.16% |
| Mean Lead Time | 84.61 | 77.33 |
| Mean Stay Nights | 3.35 | 3.13 |
| Kids Share | 1.00 | 0.00 |
| Mean ADR | 150.38 | 107.43 |
| Most Common Segment | Online TA | Online TA |

### 8. Cluster Interpretation

#### Cluster 0 — Bookings with Children

This cluster represents approximately 9.84% of all bookings.
It contains bookings with children or babies.

These bookings have a longer average lead time, a slightly
longer average stay, and a higher average daily rate.

#### Cluster 1 — Bookings without Children

This cluster represents approximately 90.16% of all bookings.
It contains bookings without children or babies.

These bookings have a shorter average lead time and a lower
average daily rate compared with Cluster 0.

### 9. PCA Visualization

Principal Component Analysis (PCA) was applied after clustering
to project the 16-dimensional feature representation into two
dimensions for visualization.

The GMM was fitted using the complete preprocessed feature
space. A reproducible sample of 5,000 bookings was plotted
for readability.

#### Baseline GMM

![GMM Baseline](../outputs/figures/models/clustering/gmm_clusters_pca.png)

#### Tuned GMM

![GMM Tuned](../outputs/figures/models/clustering/gmm_tuned_clusters_pca.png)

### 10. Limitations and Conclusion

The tuned GMM improved both internal clustering metrics
compared with the baseline.

However, the selected configuration produced a partition
that corresponded directly to the HasKids feature.
This limits the diversity of the discovered customer segments.

Although the resulting groups provide interpretable differences
in booking behavior and average daily rates, further feature
sensitivity analysis could help identify additional booking
patterns.

### 11. Supporting Results

- [Full tuning results](../outputs/tables/models/clustering/gmm_tuning_results.csv)
- [Baseline cluster profiles](../outputs/tables/models/clustering/gmm_cluster_profiles.csv)
- [Tuned cluster profiles](../outputs/tables/models/clustering/gmm_tuned_cluster_profiles.csv)