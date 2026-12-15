# Feature leakage investigation: City Hotel (H2)

## Run it

From the extracted folder, with Python 3.10 or newer:

```sh
python -m pip install -r requirements.txt
python main.py verify
python main.py investigate
python main.py audit --quick
```

`investigate` reproduces the included investigation tables and charts (about 80 seconds in the test environment; machine speed varies). Use `investigate --quick` for a faster first run. `audit --quick` also runs the project's automated checks; `audit` adds its older, slower single-feature and gradient-boosting experiments. The quick commands overwrite the investigation outputs with quick-run results. The CSV contains the same 79,330 H2 records and 31 columns supplied in the separate investigation archive. No download or credentials are needed after dependencies are installed. The project was tested on Python 3.10 with scikit-learn 1.7.2, pandas 2.3.3, NumPy 2.2.6 and Matplotlib 3.10.9.

## 1. Establish what existed when

The [31-column lifecycle worksheet](../outputs/tables/leakage/shared/investigation_lifecycle.csv) lists when each variable is expected to exist, its risk, and the actual input decision for each task. Classification predicts **IsCanceled at creation**; regression predicts **ADR at quote/creation**; clustering describes **creation-time bookings**, with **no target**. A variable may be legal for one task and unavailable for another. A planned value may also be available at creation while its final recorded version is not. H2 has no point-in-time snapshots to confirm the exact versions.

| Feature or group | Evidence and decision |
|---|---|
| `ReservationStatus`, `ReservationStatusDate` | Exclude from all three creation-time feature sets. Final status exactly separates `IsCanceled` in both splits; its date, expressed relative to arrival, is also nearly/detectably deterministic in practice (validation ROC-AUC **1.000**, rounded). Both come from the future, even when they add little to ADR prediction. |
| `IsCanceled` | Classification label only. Exclude from ADR predictors and creation-time clustering. |
| `AssignedRoomType`, `RoomMismatch`, `RequiredCarParkingSpaces` | Exclude. Room assignment is not the same as what was requested, and the late assigned room surfaced after removing legitimate ADR predictors. No cancellation among the **1,635** cleaned train/validation rows with positive parking; this indicates outcome-dependent recording in H2, not that parking prevents cancellation. |
| `BookingChanges`, `TotalOfSpecialRequests` | Final counts can accumulate after creation. Exclude from the default features. The age chart shows much more frequent requests beyond day zero; amendment/age comparisons are evidence of association, not time-stamped proof. |
| `PreviousCancellations` | Exclude the raw counter. **685 of 686** training rows with positive history and a non-repeat flag were canceled; none of these inconsistent rows were in validation. The existing repaired counter zeros non-repeat rows; it does not prove that retained guest history is an as-of-creation snapshot. |
| `DepositType` | Strong proxy, not automatically a leak. Non-refundable bookings canceled **95.7%** in train and **100%** in validation (557 and 126 rows). Confirm the stored code is the initial policy before using in deployment. The current supervised defaults include it; clustering excludes it. |
| `ADR`, `DaysInWaitingList` | Recorded ADR is the regression label, not necessarily the original quote. Do not use stored ADR for classification or creation-time clusters unless verified as available then. Final wait duration belongs at confirmation rather than request/quote time. Both are included in some original task defaults, but removed where applicable in the conservative investigation reference. |
| `TotalGuests`, `ReservedRoomType` | Keep the original values if known at quote. Their strong importance for ADR does not make them leaks. An amended snapshot can still invalidate the timing assumption. |

## 2. Look for indirect or timing-related signals

- [Booking-age chart](../outputs/figures/leakage/shared/investigation_booking_age.png): compare positive-value rates within age bands and cancellation classes. Age is estimated from `LeadTime` and, for cancellations, the final status date; it is **audit-only**, never a model feature. The age CSV includes counts. This is a cross-sectional comparison, not a history of updates to individual bookings.
- [Cancellation proxy chart](../outputs/figures/leakage/shared/investigation_outcome_proxies.png), [half-year stability chart](../outputs/figures/leakage/shared/investigation_proxy_stability.png), and [no-amendment table](../outputs/tables/leakage/shared/investigation_no_amendments.csv): check whether signals persist across cohorts. A zero recorded amendment count does not prove an original snapshot. Drift and low counts can explain apparent changes.
- [ADR proxy chart](../outputs/figures/leakage/shared/investigation_adr_proxies.png): compare the ADR label across groups separately from the cancellation investigation. It shows group medians, interquartile ranges, and counts, not causal effects.

## 3. Random Forest: rank, remove and refit

Fit on earlier-arrival training rows; score on the next dates. Imputation and one-hot levels are learned on training only. Sum impurity importance over dummy levels for the same input; back it up with grouped raw-column permutation on a fixed validation subsample for each round's top eight. A high score triggers review, not an automatic model exclusion. Correlation, redundant predictors and high cardinality all affect importance.

| Task | Original project defaults | Conservative reference | Quarantined stress test |
|---|---:|---:|---|
| Classification (ROC-AUC) | 0.820 | 0.821 | 1.000 with `ReservationStatus`; still 1.000 after it is removed (`StatusDaysFromArrival` then dominates); **0.850** after removing both. Some other suspect inputs remain in that run. |
| Regression (R²; MAE) | 0.672; 15.08 | 0.667; 15.18 | First drops `TotalGuests`, then `ReservedRoomType`, then `AssignedRoomType`. R² in those rounds: **0.670 → 0.685 → 0.679 → 0.602**. The last drop is on a model already missing two legitimate signals; it is not the marginal gain of adding assigned room to the original default. |

The experiment refits on the same rows after each removal. It removes the highest-ranked input when its grouped impurity share meets `--rf-threshold` (default 0.20); then it stops below that threshold or after `--rf-rounds` drops (default 4). The CSVs list each round's score, ranks and which feature was removed. Do not feed the quarantined variables or stress-test models back into training. No audit model artifacts are saved. The conservative reference removes monitored snapshot-dependent price, wait, deposit and history variables where present. It is a comparison, not certification of every input.

## 4. Clustering: targetless sensitivity check

Random Forest importance needs a target, so it is not used to rank features against a made-up target. Instead, fit K-Means on the same 8,000 pre-test rows with the same `k=8`, and compare assignments after adding suspect inputs to the conservative reference. No supervised label is passed to the estimator; only the quarantined stress case intentionally feeds eventual outcomes as columns to show how the partition changes. Adjusted Rand index versus the conservative reference was **0.336** for project defaults, **0.636** with ADR alone, **0.404** with the raw history counter, and **0.319** with final-outcome columns. This measures changes in assignments, not validity. Silhouettes are computed in each variant's own feature space; a higher value does not show that the features are valid at booking time. The [table](../outputs/tables/leakage/clustering/investigation_cluster_sensitivity.csv) also gives the smallest cluster share.

## 5. What this supports, and what it cannot show

Keep the late fields out; confirm creation-time definitions for deposit, waiting-list days, price and guest history before deployment. The investigation does not change the original default feature lists or retune project models. The added lineage guard refuses known diagnostic fields and transitive aliases, and blocks the raw cancellation counter while allowing its explicit repair. The original row eligibility still uses cleaned final snapshots (including ADR quality exclusions and exact-record deduplication). Those filters can affect which rows enter the study, and are not a serving-time policy. Arrival-based chronological splits follow the existing project protocol; a real-time model should also reconstruct booking timestamps and enforce that training labels were known at the training cutoff. The absence of booking IDs and historical snapshots prevents certifying that every repetition, update and history counter is truly point-in-time safe. The final held-out test is not used to fit, rank or score any new investigation model.
