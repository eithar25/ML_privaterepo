# Where each experiment result comes from

Every table and figure under `outputs/` is written by a command in this project. This page goes the
other way: from a file in `outputs/` back to the module and the command that produced it, so the
feature-leakage investigation and the ADR model comparison are findable in the code, not only in the
results folder.

`python organize_outputs.py` files each output into its task folder
(`outputs/tables/leakage/...`, `outputs/tables/models/regression`, ...) and rewrites
`outputs/ORGANIZED_FILES.md`, which also lists the command for every file.

## 1. Feature leakage

### 1.1 The five commands and the modules behind them

| command | module | what it computes |
|---|---|---|
| `python main.py evidence [--quick]` | `src/leakage/independent.py` | A verdict for all 31 source columns in all three tasks from three independent kinds of evidence: structural facts in the data, a chronological association score for the column alone and when added to a neutral booking-time set, and the documented booking-lifetime provenance. It never reads `leakage_register` or the task feature lists, so the verdict is not circular. |
| `python main.py audit [--quick]` | `src/leakage/audit.py` | Runs the independent evidence, then the integrity checks: every source column has a decision, the leakage guard refuses a condemned column, train / validation / test are disjoint and chronological, the test set is locked, winsorising limits and scaler means come from TRAIN only, the shuffled-label control, the `strict` / `unverified` / `extended` variant scores, and what each condemned column would be worth if it were added back. Exits with an error if a proven leak is in use. |
| `python main.py investigate [--quick]` | `src/leakage/investigation.py` | Booking-lifetime tables and charts, the random-forest drop/refit peeling of the strongest columns, and the targetless cluster sensitivity run. |
| `python main.py evidence-figures [--quick]` | `src/leakage/evidence_figures.py` | The evidence figures (structural checks, provenance map, association, leak cost, random-forest rank drop, decision matrix). It reads the audit tables and runs `run_audit` itself when they are missing. |
| `python main.py analyze` | `src/eda/analysis.py` | The EDA tables and `fig01`-`fig18`, plus the three leakage items in the EDA section: `fig10_leakage_evidence`, `fig11_previous_cancellations` and the `previous_cancellations_contamination` tables. |

`--quick` uses smaller samples (12,000 training rows in the evidence scan, fewer RF rounds and
K-Means points in the investigation) so a first run finishes in minutes. It writes the same files as
a full run; only the sampled numbers differ slightly.

### 1.2 Tables, and the command that writes them

| command | tables |
|---|---|
| `evidence` | `evidence_verdict_summary`, `evidence_config_conflicts`, `evidence_features_classification`, `evidence_features_regression`, `evidence_features_clustering` |
| `audit` | `leakage_register`, `leakage_audit_checks`, `audit_variants_classification`, `audit_variants_regression`, `audit_leak_cost_classification`, `audit_leak_cost_regression` (plus the `evidence_*` tables, because the audit runs the scan) |
| `investigate` | `investigation_lifecycle`, `investigation_booking_age`, `investigation_outcome_proxies`, `investigation_proxy_stability`, `investigation_no_amendments`, `investigation_adr_proxies`, `investigation_age_quality`, `investigation_rf_scores_classification`, `investigation_rf_scores_regression`, `investigation_rf_ranks_classification`, `investigation_rf_ranks_regression`, `investigation_cluster_sensitivity` |
| `analyze` | `previous_cancellations_contamination`, `previous_cancellations_contamination_by_year` |

### 1.3 Figures, and the command that writes them

| command | figures |
|---|---|
| `evidence` | `evidence_scan_classification`, `evidence_scan_regression`, `evidence_ablation_classification`, `evidence_ablation_regression`, `evidence_verdict_matrix`, `evidence_cluster_sensitivity` |
| `evidence-figures` | `evidence_structural_checks`, `evidence_provenance_map`, `evidence_association_classification`, `evidence_association_regression`, `evidence_leak_cost_classification`, `evidence_leak_cost_regression`, `evidence_rf_rank_drop_refit_classification`, `evidence_rf_rank_drop_refit_regression`, `evidence_cluster_no_target`, `evidence_decision_matrix` |
| `investigate` | `investigation_booking_age`, `investigation_outcome_proxies`, `investigation_proxy_stability`, `investigation_adr_proxies`, `investigation_rf_peeling_classification`, `investigation_rf_peeling_regression`, `investigation_cluster_sensitivity` |
| `analyze` | `fig10_leakage_evidence`, `fig11_previous_cancellations` |

### 1.4 The decisions are decisions; the evidence is generated

`config.yaml: leakage_register` and the per-task `numeric` / `categorical` lists are decisions, one
row per source column, each carrying its evidence tier (`label`, `proven`, `unverified`,
`legitimate`, `quality`), the check that produced it and the reason in words. They are written by
hand because a feature list is a judgement about the prediction point, not a number a script can
choose.

The evidence behind them is not hand-written: `python main.py evidence` re-derives a verdict for
every column and prints every place where the register and the data disagree, and `python main.py
audit` turns the two failure modes (using a label, or using a column the evidence condemns) into a
non-zero exit code. Timing calls that the file cannot settle are labelled `unverified` rather than
proven, which is why `IsRepeatedGuest`, `PreviousBookingsNotCanceled`, `DepositType`,
`DaysInWaitingList`, `BookingChanges`, `TotalOfSpecialRequests` and `ADR` are reported as
assumptions in `reports/feature_leakage_investigation.md`.

### 1.5 Three tables in `outputs/` have no generator, on purpose

These are pre-decision snapshots from the earlier audit, kept as milestone history. Nothing rewrites
them, and the project does not need them:

* `leakage_single_feature_scan_classification.csv` and
  `leakage_single_feature_scan_regression.csv`: one row per column with a single-feature score and
  the decision at that time (`kept` / `EXCLUDED`). Superseded by `evidence_features_*.csv`, which
  carries the same `single_feature_AUC` (the values agree, e.g. `ReservationStatus` 1.000,
  `StatusDaysFromArrival` 1.000) plus `delta_*_when_added`, the structural flag, the verdict and its
  evidence tier. The `kind` column of the old file records the decision set of that day, before the
  register was finalised.
* `leakage_previous_cancellations_by_split.csv`: the 686 rows where `PreviousCancellations > 0` on a
  guest flagged as not repeated, split by period, with their 0.999 cancel rate. Superseded by
  `previous_cancellations_contamination.csv` (`python main.py analyze`), which reports the same 686
  rows and the same rate without a period split.

## 2. ADR model comparison

`python main.py compare` runs `src/regression/model_comparison.py`: every eligible regression model
gets an untuned row and an Optuna-tuned row on the project's own 4 chronological folds inside the
training period, next to two benchmarks (OLS with the arrival year, and the team's
HistGradientBoosting). Validation is reported and never used to choose; the test set is locked.

```bash
python main.py compare                                  # full run, ranked on MAE (about 13-15 minutes)
python main.py compare --models random_forest           # the assigned model only
python main.py compare --metric r2                      # the same run, ranked on R2
python main.py compare --fast                           # smoke test: 1 trial per model, written as *_fast files
python main.py compare --no-year                        # the 18 shared inputs, written as *_no_year
python main.py compare --cleanup-old                    # list what the old nonlinear script left behind
```

| output | content |
|---|---|
| `outputs/tables/baseline_regression_<metric>_comparison.csv` | one row per model and row (benchmark / untuned / tuned), with per-fold MAE, RMSE and R2 |
| `outputs/tables/baseline_regression_<metric>_trials.csv` | every Optuna trial with its parameters and scores |
| `outputs/tables/baseline_regression_<metric>_chosen.json` | the pick, the comparison against OLS, the protocol and the seed |
| `outputs/tables/validation_by_month_regression_<metric>.csv` | validation MAE, RMSE and R2 per calendar month |
| `outputs/optuna_adr_<metric>.db` | resumable Optuna storage, one file per metric |

`--fast` writes the same four files with a `_fast` suffix, so a smoke test never replaces a real
result row. The tables are merged, not overwritten: rows from an earlier run of the same metric and the same
input set stay in the table, and the `objective` and `inputs_n` columns say which protocol a row
belongs to. `--no-year` writes its own `*_no_year` tables, so an 18-input run can never overwrite a
19-input one.

Two input sets, deliberately:

* every row of this comparison uses the same 19 inputs (the 18 project inputs plus
  `ArrivalDateYear`), because that is what the OLS benchmark uses;
* the project itself gives the year to `linear_regression` only, through
  `tasks.regression.model_additions`. Every other model in `python main.py train` keeps the 18
  inputs, and `python compare_arrival_year.py` is the paired no-year check behind that decision.

The standalone `adr_model_comparison.py` (or `.txt`) script is this module. Once the command works,
the loose script can be deleted; `--cleanup-old` lists the older nonlinear comparison's leftovers.

## 3. Agglomerative clustering (Task C)

`python main.py cluster --algorithm agglomerative [--tune]` runs the two halves of Task C, split the way the other
clustering models are: `src/clustering/agglomerative.py` holds the untuned baseline (ward / euclidean at the
project's `baseline_k`) and the shared protocol, and `src/tuning/agglomerative_tuning.py` holds the complete grid
over linkage x distance x k ranked by silhouette with Davies-Bouldin as the tie-break, plus the like-for-like
comparison. Only rows before the locked test period are used, for the preprocessing, the samples, the scores and the
profiles (`data_scope()`), and hierarchical clustering cannot label a booking it was not fitted on, so both models
run on a seeded sample: linkage, distance and k are chosen on a selection sample, and both reported models are
refitted and scored on a disjoint evaluation sample.

| output | written by | content |
|---|---|---|
| `agglomerative_data_scope` | `src/clustering/agglomerative.py` | how many rows are in scope, how many are excluded, and the rule |
| `agglomerative_baseline_results` | `src/clustering/agglomerative.py` | the untuned row, scored on the evaluation sample |
| `agglomerative_pca_baseline` | `src/clustering/agglomerative.py` | baseline clusters in PCA space |
| `agglomerative_tuning_trials` | `src/tuning/agglomerative_tuning.py` | all 63 candidates, ranked, with each candidate's smallest and largest cluster share and whether it was rejected for a singleton cluster |
| `agglomerative_tuned_results` | `src/tuning/agglomerative_tuning.py` | the selected configuration, scored on the same evaluation sample |
| `agglomerative_comparison` | `src/tuning/agglomerative_tuning.py` | baseline and tuned side by side, the silhouette gap and its bootstrap interval |
| `agglomerative_cluster_sizes`, `agglomerative_cluster_profile` | both (the tuned run rewrites them for both models) | sizes, and the profile in original units (cancellation and ADR are post-hoc description only) |
| `agglomerative_selection_stability` | `src/tuning/agglomerative_tuning.py` | the winning configuration from the primary selection sample and from an independent repeat |
| `agglomerative_stability` | `src/tuning/agglomerative_tuning.py` | sweep-vs-scikit-learn agreement, linkage agreement at the tuned k, and the training-months-only refit |
| `agglomerative_k_selection`, `agglomerative_dendrogram`, `agglomerative_pca_tuned` | `src/tuning/agglomerative_tuning.py` | figures |

`reports/agglomerative.md` is the written result.

## 4. Order to run, and what each step costs

| step | approximate time on one CPU core |
|---|---|
| `python main.py verify` | seconds |
| `python main.py evidence --quick` | 1 minute |
| `python main.py investigate --quick` | 1 minute |
| `python main.py audit --quick` | 1.5 minutes |
| `python main.py evidence-figures --quick` | 4 minutes (it also computes the audit tables when they are missing) |
| `python main.py analyze` | a few minutes |
| `python main.py compare --fast` | about 5 minutes for the whole model list |
| `python main.py compare` | 13-15 minutes for the whole model list |

Drop `--quick` for the numbers quoted in the report; keep it for a first pass.

## 5. What none of these commands touch

`config.yaml`, the feature lists, the split dates, the locked test set, the other models and their
tables, and any output a command does not own. The test split is read only through
`Splits._test` for reporting its size, and `Splits.test` raises on purpose.
