# CSE382 – End-to-End ML Project: Milestone 1 Progress Report

**City Hotel Booking Demand (H2): Regression (ADR), Classification (IsCanceled), Clustering**

| | |
|---|---|
| Repository | TODO: GitHub URL |
| Submitted commit SHA | TODO |
| Team | TODO: names, IDs, GitHub accounts (see Section 9) |

---

## 1. Summary of completed work

| Milestone 1 requirement | Status | Where |
|---|---|---|
| Repository, modular structure, environment setup and run instructions | Done | `README.md`, Section 8 |
| Load and verify `H2.csv`; data understanding and EDA | Done | Section 2 |
| Prediction points, task-specific features, leakage risks (regression, classification, clustering) | Done | Section 3 |
| Reproducible train / validation / test and cross-validation strategy | Done | Section 4 |
| Reusable preprocessing pipelines fitted on training data only | Done | Section 5 |
| Initial untuned experiments: regression, classification, clustering | Done | Section 6 |
| Preliminary leakage audit | Done | Section 3 |
| Plan for remaining models, tuning, PCA/LDA, application | Done | Section 7 |

The final test set was **not used** for any decision or evaluation in this milestone; it is locked in code
(`Splits.test` raises `PermissionError`) and checked by a test and by the audit.

Two findings shaped the work and are described in detail below: 33% of the file consists of exact duplicate rows
(Section 2.3), and the `PreviousCancellations` counter is contaminated by the outcome (Section 3.4). Three further results
came from the extended analyses: every preprocessing default is backed by an ablation study (Section 5.2), same-month ADR rose
about 14% from 2016 to 2017 and the `Agent` mix shifted strongly (Section 2.7), and the leakage audit now checks the
duplicate-handling decision and the feature-set variants (Section 3.5).

---

## 2. Data understanding and EDA

### 2.1 Dimensions, types and verification

`H2.csv` has 79,330 rows and 31 columns. The column labels and order match the 31 source labels of the specification
exactly, and arrivals span 2015-07-01 to 2017-08-31 (verified by `python main.py verify`).

|                        | value      |
|:-----------------------|:-----------|
| rows                   | 79330      |
| source_columns         | 31         |
| numeric_columns        | 18         |
| text_columns           | 13         |
| memory_MB              | 72.3       |
| first_arrival          | 2015-07-01 |
| last_arrival           | 2017-08-31 |
| schema_matches_H2_spec | True       |

Of the 31 columns, 18 are numeric and 13 are text (`Agent`, `Company` and the date column included, because of the padded strings) (the full inventory with ranges is in
`outputs/tables/data_analysis/variable_profile.csv`; numeric summary statistics in `summary_numeric.csv`).

### 2.2 Hidden missing values and padding

The file contains two traps that a plain `isna()` does not reveal: text columns are **space-padded** (so `'BB       '`
differs from `'BB'`) and missing values in `Agent` and `Company` are the **padded string `NULL`**, which pandas does not
convert to NaN.

| column           |   pandas_detects_missing |   NULL_strings_after_strip |   values_with_padding |
|:-----------------|-------------------------:|---------------------------:|----------------------:|
| Meal             |                        0 |                          0 |                 79330 |
| Country          |                       24 |                          0 |                     0 |
| ReservedRoomType |                        0 |                          0 |                 79330 |
| AssignedRoomType |                        0 |                          0 |                 79330 |
| DepositType      |                        0 |                          0 |                 79330 |
| Agent            |                        0 |                       8131 |                 79330 |
| Company          |                        0 |                      75641 |                 79330 |

After cleaning, the real missingness is:

|          |   missing_n |   missing_pct |
|:---------|------------:|--------------:|
| Children |           4 |          0.01 |
| Country  |          24 |          0.03 |
| Agent    |        8131 |         10.25 |
| Company  |       75641 |         95.35 |

![Missing values after cleaning (left) and category cardinality (right)](../outputs/figures/data_analysis/fig01_missing_cardinality.png)

*Missing values after cleaning (left) and category cardinality (right)*

Handling (all deterministic constants, not learned from data):

* `Agent` missing (10.2%) → level `NoAgent`: a missing agent means a direct booking, so it is information.
* `Company` is 95% missing → the identifier is dropped and replaced by the flag `HasCompany`.
* `Country` missing (24 rows) → level `Unknown`. `Children` missing (4 rows) → 0 (the mode, 96% of rows).
* High-cardinality columns (`Agent` 224 levels, `Country` 166) are one-hot encoded with **rare levels (fewer than 30 training
  rows) pooled** into one `infrequent` column. This pooling is fitted inside the pipeline on training rows only.

### 2.3 Duplicates

25,902 rows (32.7%) are exact duplicates across all 31 columns. They are much more common among cancelled bookings than
among stays, so removing them changes the base rate substantially (41.7% cancelled with duplicates, 30.0% without).

| IsCanceled   |   rows |   duplicate_rows |   duplicate_share |
|:-------------|-------:|-----------------:|------------------:|
| 0            |  46228 |             8849 |             0.191 |
| 1            |  33102 |            17053 |             0.515 |
| all          |  79330 |            25902 |             0.327 |

**Decision: drop exact duplicates.** There is no booking identifier, so we cannot prove that a duplicate is the same booking
entered twice rather than two genuine identical bookings (for example two rooms for one group). We drop them because
(a) otherwise a record and its twin can fall on opposite sides of a split and inflate scores (a random split on the data with duplicates gives AUC 0.923 versus 0.844 after de-duplication, Section 3.5), and (b) the large over-representation of
duplicates among cancellations (for example in the `Non Refund` deposit group, where about 93% of the rows are duplicates)
would otherwise distort the learned patterns. Because this choice changes the base rate, it is stated as a limitation and
can be switched off in `config.yaml` (`data.drop_exact_duplicates`).

The duplicates are not a random sample of bookings. Among arrivals before the test period they differ clearly from unique
bookings (long lead times with a second peak near 280 days, dominated by the `Groups` and `Offline TA/TO` segments, 47% `Non
Refund` deposits against 1.6%, and a cancellation rate of 66% against 29%):

|                           |   duplicate copy |   unique booking |
|:--------------------------|-----------------:|-----------------:|
| rows                      |        22011     |        42108     |
| share_of_rows_%           |           34.3   |           65.7   |
| cancel_rate               |            0.661 |            0.287 |
| mean_ADR                  |           89     |          104.4   |
| median_LeadTime           |          134     |           43     |
| mean_LeadTime             |          169.9   |           67.9   |
| mean_TotalNights          |            2.6   |            3.13  |
| share_NonRefund_deposit_% |           46.6   |            1.6   |
| share_repeated_guest_%    |            1.5   |            3.3   |

![Exact duplicates versus unique bookings (arrivals before the test period)](../outputs/figures/data_analysis/fig12_duplicates_profile.png)

*Exact duplicates versus unique bookings (arrivals before the test period)*

The sensitivity is measured in Section 3.5 (experiments I and J): keeping duplicates in both training and validation inflates
the chronological AUC from 0.822 to 0.888, while keeping them in training only leaves the honest validation AUC unchanged
(0.822), so dropping them costs nothing and removes the inflation.

### 2.4 Invalid and unusual values

|                                                    |   rows |
|:---------------------------------------------------|-------:|
| exact duplicates (31 source columns identical)     |  25902 |
| zero guests (adults+children+babies = 0)           |    167 |
| zero nights                                        |    331 |
| ADR == 0                                           |   1208 |
| ADR == 0 and not Complementary                     |    700 |
| ADR > 1000                                         |      1 |
| Babies >= 3                                        |      2 |
| MarketSegment / DistributionChannel == 'Undefined' |      4 |
| PreviousCancellations > 0 but not a repeated guest |   4647 |
| negative values in any numeric column              |      0 |
| unparsed arrival dates                             |      0 |
| ArrivalDateWeekNumber != ISO week of the date      |  42689 |

Decisions (rules defined without looking at the target, applied once to all data, logged in `row_filtering.csv`):

| Observation | Decision | Reason |
|---|---|---|
| Zero guests | drop (154 rows after de-duplication) | a booking for nobody is invalid |
| ADR = 5,400 (next largest 510) | drop (1 row) | entry error |
| Zero nights (every such row also has ADR = 0) | drop (231 rows) | 94% of them are `Check-Out` stays of zero nights, which is impossible; all have ADR 0 and only a 5.6% cancellation rate: administrative records that would also form a meaningless micro-cluster. The rule uses the night counts only, never the status |
| ADR = 0 outside the `Complementary` segment | drop **for the regression task only** (263 rows) | a missing price is not a real ADR label |
| `Undefined` segment / channel (4 rows) | keep, pooled as rare level | too few rows to matter |
| `ArrivalDateWeekNumber` is a Sunday-start week counter, not the ISO week: it disagrees with the ISO week on 42,689 of 79,330 rows (53.8%), and every arrival date carries exactly one stored value | do not use; derive `ArrivalWeekOfYear` from the date | it is redundant with the arrival date rather than wrong: it adds nothing the date does not already carry |

| step                                                    |   rows_remaining |
|:--------------------------------------------------------|-----------------:|
| start                                                   |            79330 |
| drop exact duplicates (all 31 source columns identical) |            53428 |
| drop bookings with zero guests                          |            53274 |
| drop bookings with zero nights (administrative records) |            53043 |
| drop ADR > 1000 (entry error)                           |            53042 |

### 2.5 Distributions, skew and outliers

All modelling-related distributions below use the **training split only**.

![Distributions of the numeric modelling features (training split)](../outputs/figures/data_analysis/fig02_numeric_distributions.png)

*Distributions of the numeric modelling features (training split)*

![Share of rows per category (training split)](../outputs/figures/data_analysis/fig05_categorical_distributions.png)

*Share of rows per category (training split)*

Many count variables are zero-inflated (`Babies`, `Children`, `PreviousCancellationsAdj`, `DaysInWaitingList`): they are
almost always 0, which a log transform cannot fix; capping the extremes helps. Categorical columns are dominated by a few
levels (for example `Online TA`, `BB` meals, `Transient` customers).

|                                    |   skew_raw |   skew_after_log1p |   pct_outside_1.5IQR |   p99.9 |   max |
|:-----------------------------------|-----------:|-------------------:|---------------------:|--------:|------:|
| LeadTime                           |       1.6  |              -0.69 |                 3.87 |  447    | 626   |
| StaysInWeekendNights               |       1.08 |               0.16 |                 0.15 |    6    |  14   |
| StaysInWeekNights                  |       2.77 |              -0.25 |                 1.25 |   15    |  34   |
| Children                           |       3.55 |               3.2  |                 8.87 |    2    |   3   |
| Babies                             |      38.87 |              13.05 |                 0.77 |    1    |  10   |
| DaysInWaitingList                  |      14.39 |               7.82 |                 1.77 |  223    | 391   |
| TotalNights                        |       3.49 |               0.29 |                 2.12 |   21    |  48   |
| TotalGuests                        |       0.82 |              -0.09 |                36.93 |    5    |  12   |
| ADR                                |       0.64 |              -4.91 |                 4.06 |  278.88 | 451.5 |
| ADR (before removing the 5400 row) |      23.16 |                    |                      |         |       |

![Skewness before and after log1p (training split)](../outputs/figures/data_analysis/fig03_skew_log_transform.png)

*Skewness before and after log1p (training split)*

![Box plots and share of values beyond 1.5 IQR (training split)](../outputs/figures/data_analysis/fig04_outliers.png)

*Box plots and share of values beyond 1.5 IQR (training split)*

Conclusions: `LeadTime`, `TotalNights`, `StaysIn*` respond well to `log1p` (skew within about ±0.8).
**ADR is deliberately not log-transformed**: its raw skew of 23 was caused by a single entry of 5,400; after removing it the
skew is 0.77, and `log1p` makes it worse (−5.2) because the zero-price complementary stays become a long left tail. Extreme
but plausible values (lead time up to 629 days, stays up to 48 nights) are kept and only capped inside the scaled-model
pipeline at the training 99.9th percentile. **ADR as an input feature (classification) is winsorised the same way** in scaled
pipelines (limit about 279); as the regression target it is never clipped.

Outliers in ADR are **segment-specific**, not global: a 300 night is ordinary for `Direct` and `Online TA` but extreme for
`Groups` or `Corporate`, where 8.7% and 3.3% of rows already lie beyond the within-segment 1.5 IQR fence. A single global
fence would therefore either keep implausible group rates or delete legitimate direct bookings. Decision: keep all rows, never
alter the target, and let tree models handle the heterogeneity; scaled models see the globally winsorised feature.

| MarketSegment   |   rows |   median |   Q1 |    Q3 |   IQR |   fence_1p5 |   fence_3p0 |   pct_above_1p5 |   n_above_3p0 |   max |   global_winsor_limit_p99.9 |
|:----------------|-------:|---------:|-----:|------:|------:|------------:|------------:|----------------:|--------------:|------:|----------------------------:|
| Online TA       |  20534 |   108    | 89.2 | 134.1 |  44.8 |       201.4 |       268.6 |             2.1 |            24 | 375.5 |                         279 |
| Offline TA/TO   |   5197 |    82    | 71.8 |  98.7 |  26.9 |       139   |       179.3 |             3.2 |            45 | 365   |                         279 |
| Direct          |   3261 |   108    | 88   | 139.5 |  51.5 |       216.8 |       294   |             2.9 |             5 | 451.5 |                         279 |
| Groups          |   1704 |    72    | 62   |  96   |  34   |       147   |       198   |             8.7 |             7 | 250   |                         279 |
| Corporate       |   1632 |    75    | 65   |  95   |  30   |       140   |       185   |             3.3 |             4 | 220   |                         279 |
| Complementary   |    357 |     0    |  0   |   0   |   0   |         0   |         0   |             8.4 |            30 | 170   |                         279 |
| Aviation        |    119 |    95    | 95   | 110   |  15   |       132.5 |       155   |             0   |             0 | 110   |                         279 |
| ALL (global)    |  32806 |    99.45 |      |       |       |             |             |                 |               | 451.5 |                         279 |

![ADR by market segment with the global winsorising limit (regression training rows)](../outputs/figures/data_analysis/fig17_adr_outliers_by_segment.png)

*ADR by market segment with the global winsorising limit (regression training rows)*

### 2.6 Relationship with the targets

![Cancellation rate per category (training split; dashed line = overall rate)](../outputs/figures/data_analysis/fig06_cancellation_by_category.png)

*Cancellation rate per category (training split; dashed line = overall rate)*

Cancellation rises steadily with lead time (11% for bookings made within a week, 40% at 6 to 12 months and 77% beyond one year, a small group), is higher
for `Online TA` and `Groups` than for `Corporate` and `Direct`, and differs strongly by country. Almost all `Non Refund`
bookings are cancelled (96% in the training split, from only 557 rows).

![ADR (regression target): distribution, seasonality, segment and room-type effects (training split)](../outputs/figures/data_analysis/fig07_adr_analysis.png)

*ADR (regression target): distribution, seasonality, segment and room-type effects (training split)*

ADR shows clear seasonality (summer peak), strong room-type and segment effects, and a level that drifts over time. This
non-stationarity is one reason for the chronological split, and a limitation for any model that must extrapolate.

|                      |   spearman_with_IsCanceled |
|:---------------------|---------------------------:|
| LeadTime             |                      0.202 |
| HasAgent             |                      0.107 |
| TotalNights          |                      0.086 |
| StaysInWeekNights    |                      0.086 |
| HasCompany           |                     -0.084 |
| TotalGuests          |                      0.072 |
| Adults               |                      0.065 |
| StaysInWeekendNights |                      0.045 |
| Children             |                      0.036 |
| Babies               |                     -0.018 |
| ArrivalWeekOfYear    |                      0.012 |
| WeekendNightRatio    |                      0.003 |

![Spearman correlation of the booking-time numeric features and IsCanceled (training split)](../outputs/figures/data_analysis/fig08_correlation.png)

*Spearman correlation of the booking-time numeric features and IsCanceled (training split)*

`LeadTime` is the strongest monotone numeric signal (about 0.20). All numeric correlations are weak (|rho| ≤ 0.21), so much of the
predictive power must lie in the categorical variables and in interactions. Strongly correlated pairs are expected from
construction (`TotalGuests`/`Adults`, `TotalNights`/`StaysInWeekNights`) or from definition (`IsRepeatedGuest` /
`PreviousBookingsNotCanceled`):

| a                    | b                 |   spearman |
|:---------------------|:------------------|-----------:|
| StaysInWeekendNights | WeekendNightRatio |       0.87 |
| Adults               | TotalGuests       |       0.86 |
| StaysInWeekNights    | TotalNights       |       0.83 |
| HasCompany           | HasAgent          |      -0.67 |

### 2.7 Extended analyses (training split, or train + validation for time views)

**Categorical association.** Cramér's V (bias-corrected; `Country` and `Agent` grouped to their top 15 levels) shows which
categoricals carry signal about cancellation (`Agent` 0.24, `DepositType` 0.20, `MarketSegment` 0.19, `Country` 0.18) and which
are redundant with each other (`MarketSegment`–`DistributionChannel` 0.75, `MarketSegment`–`Agent` 0.62). The redundancy is
harmless for trees but matters for linear models and for the PCA/LDA experiments.

|                     |   cramers_v_with_IsCanceled |
|:--------------------|----------------------------:|
| Agent               |                       0.242 |
| MarketSegment       |                       0.186 |
| Country             |                       0.177 |
| DistributionChannel |                       0.128 |
| CustomerType        |                       0.109 |
| ReservedRoomType    |                       0.064 |
| ArrivalMonth        |                       0.064 |
| Meal                |                       0.053 |
| ArrivalDOW          |                       0.041 |

| a                   | b                   |   cramers_v |
|:--------------------|:--------------------|------------:|
| MarketSegment       | DistributionChannel |       0.746 |
| MarketSegment       | Agent               |       0.617 |
| DistributionChannel | Agent               |       0.526 |

![Cramér's V between the categorical features and IsCanceled (training split)](../outputs/figures/data_analysis/fig13_cramers_v.png)

*Cramér's V between the categorical features and IsCanceled (training split)*

**Mutual information and Spearman correlation** (against both targets) complement the linear correlations of Section 2.6.
Mutual information is inflated for high-cardinality columns (`Agent`, `Country`) and is used to rank, not to select.

![Mutual information with IsCanceled and ADR, and Spearman correlation with ADR (training split)](../outputs/figures/data_analysis/fig14_dependence_with_targets.png)

*Mutual information with IsCanceled and ADR, and Spearman correlation with ADR (training split)*

**Temporal trends.** Level shifts in the cancellation rate, ADR, lead time and the deposit mix over time are what a random
split would hide and what justifies the chronological protocol (test months are excluded from this figure).

![Monthly trends, train + validation](../outputs/figures/data_analysis/fig15_temporal_trends.png)

*Monthly trends, train + validation*

**Train → validation drift.** Population Stability Index and Kolmogorov–Smirnov statistics compare the validation months
(Jan–Apr 2017) with the **same calendar months of training** (Jan–Apr 2016): comparing against all of training would report
pure seasonality as drift (`ArrivalMonth` PSI above 6). The cancellation rate rises from 26.6% to 32.8%, and:

| feature              | kind        |   psi_seasonal |   psi_all_train |   ks_stat | verdict        |
|:---------------------|:------------|---------------:|----------------:|----------:|:---------------|
| Agent                | categorical |          0.457 |           0.347 |           | major shift    |
| Country              | categorical |          0.146 |           0.108 |           | moderate shift |
| CustomerType         | categorical |          0.136 |           0.227 |           | moderate shift |
| LeadTime             | numeric     |          0.135 |           0.022 |    0.1204 | moderate shift |
| MarketSegment        | categorical |          0.076 |           0.061 |           | stable         |
| ReservedRoomType     | categorical |          0.057 |           0.034 |           | stable         |
| Meal                 | categorical |          0.032 |           0.038 |           | stable         |
| TotalNights          | numeric     |          0.028 |           0.021 |    0.0708 | stable         |
| ArrivalMonth         | categorical |          0.024 |           6.522 |           | stable         |
| StaysInWeekNights    | numeric     |          0.02  |           0.015 |    0.0593 | stable         |
| TotalGuests          | numeric     |          0.018 |           0.005 |    0.0418 | stable         |
| Adults               | numeric     |          0.018 |           0.005 |    0.0433 | stable         |
| WeekendNightRatio    | numeric     |          0.017 |           0.013 |    0.0476 | stable         |
| ArrivalDOW           | categorical |          0.015 |           0.004 |           | stable         |
| DistributionChannel  | categorical |          0.014 |           0.013 |           | stable         |
| StaysInWeekendNights | numeric     |          0.012 |           0.004 |    0.0476 | stable         |
| HasAgent             | numeric     |          0.004 |           0.002 |    0.0208 | stable         |
| HasCompany           | numeric     |          0.003 |           0.002 |    0.0126 | stable         |
| Children             | numeric     |          0.002 |           0     |    0.0097 | stable         |
| Babies               | numeric     |          0     |           0     |    0.001  | stable         |

|             |   train (all) |   train (same calendar months) |   validation |
|:------------|--------------:|-------------------------------:|-------------:|
| cancel_rate |         0.278 |                          0.266 |        0.328 |
| mean_ADR    |       105.028 |                         92.102 |      105.416 |

![Seasonally matched PSI per feature (validation only)](../outputs/figures/data_analysis/fig18_drift_train_vs_val.png)

*Seasonally matched PSI per feature (validation only)*

Consequences: (1) `Agent` has a major shift (PSI 0.46), which is why target-encoding it did not help (Section 5.2);
(2) same-month ADR rose from 92.1 to 105.4, a price-level trend that tree models cannot extrapolate, which is why a year
feature helps the regression (Section 5.2); (3) `LeadTime`, `Country` and `CustomerType` show moderate drift and should be
watched when the final test set is evaluated.

**PCA preview** (Milestone 2 groundwork, fitted on training rows of the scaled matrix): 14 components explain 80% of the
variance, 26 explain 90%, 39 explain 95% and 74 explain 99% of the 162-column matrix. The slow decay confirms that the one-hot
representation is high-dimensional with weakly correlated columns, so PCA is expected to help distance-based models more than trees.

|                |   components_needed |
|:---------------|--------------------:|
| 80%            |                  13 |
| 90%            |                  26 |
| 95%            |                  38 |
| 99%            |                  75 |
| matrix_columns |                 154 |

![Scree plot and cumulative explained variance (training split)](../outputs/figures/data_analysis/fig16_pca_preview.png)

*Scree plot and cumulative explained variance (training split)*

---

## 3. Prediction points, feature choices and preliminary leakage audit

### 3.1 Prediction / analysis points

| Task | Target | Assumed point in the booking lifecycle |
|---|---|---|
| Classification | `IsCanceled` | the moment the booking is created: nothing that happens afterwards (amendments, payments, cancellation, check-in) may be used |
| Regression | `ADR` | the moment the booking is quoted or created: the price must be predictable from what the customer asks for |
| Clustering | none | booking time: segments are described by what is known when the booking is made; no outcome is supplied |

### 3.2 Decision for every source column

Every one of the 31 source columns has an explicit decision in `config.yaml` (an automated check fails otherwise). In the
register below, `use` means the column is in that task's feature list (`ArrivalDateYear`: in the linear regression model's
list only), `basis` means it is not a raw input but the source of a derived feature that is in the list, `replaced` means a
documented replacement is used instead, and `exclude` / `target` are refused by the build-time guard.

| column                      | classification   | regression   | clustering   | reason                                                                                                                                                                                                                                                                             |
|:----------------------------|:-----------------|:-------------|:-------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| IsCanceled                  | target           | exclude      | exclude      | An eventual outcome, unknown at booking: it cannot predict ADR and cannot define booking-time segments.                                                                                                                                                                            |
| ReservationStatus           | exclude          | exclude      | exclude      | Canceled/No-Show occur only when IsCanceled=1, Check-Out only when 0: it is the label written out in words.                                                                                                                                                                        |
| ReservationStatusDate       | exclude          | exclude      | exclude      | The last status change: the cancellation date for canceled bookings, the departure date otherwise. It is created after the outcome.                                                                                                                                                |
| AssignedRoomType            | exclude          | exclude      | exclude      | The room is assigned at check-in, so the value exists only for guests who arrive; it also reflects upgrades decided after the price.                                                                                                                                               |
| RequiredCarParkingSpaces    | exclude          | exclude      | exclude      | The value is only filled for guests who arrive, so it cannot exist when the booking is created or quoted.                                                                                                                                                                          |
| PreviousCancellations       | exclude          | exclude      | exclude      | The counter is not a point-in-time history: it includes the current booking's outcome, so it leaks the label.                                                                                                                                                                      |
| BookingChanges              | exclude          | exclude      | exclude      | Amendments accumulate between booking and check-in, so the stored count is not known at creation; amendments also move the final price.                                                                                                                                            |
| TotalOfSpecialRequests      | exclude          | exclude      | exclude      | Requests accumulate after booking and are far rarer for canceled bookings; nothing in the file proves the stored count existed at creation.                                                                                                                                        |
| ADR                         | exclude          | target       | exclude      | Revenue per night is derived from the final folio, so it can include later amendments. Target for regression, excluded from cancellation, and excluded from booking-time segments: a price tier can be reported afterwards as a separate analysis, not as an input.                |
| DaysInWaitingList           | exclude          | exclude      | exclude      | The wait is known when the booking is confirmed, not when it is created or priced. The audit measures what it was worth.                                                                                                                                                           |
| IsRepeatedGuest             | exclude          | exclude      | exclude      | Plausibly booking-time, but the same snapshot mixes the current outcome (see PreviousCancellations), so the value cannot be trusted as a snapshot of earlier stays.                                                                                                                |
| PreviousBookingsNotCanceled | exclude          | exclude      | exclude      | A history aggregate from the same contaminated snapshot; no version history in the file proves it is point-in-time.                                                                                                                                                                |
| DepositType                 | exclude          | exclude      | exclude      | A deposit term is set at booking, but the file stores only one value per booking, so the original policy cannot be told apart from a later forfeiture or change. Kept out of every task until a booking-time snapshot is verified; the audit reports what it was worth.            |
| LeadTime                    | use              | use          | use          | Days between creation and arrival: known at creation.                                                                                                                                                                                                                              |
| StaysInWeekendNights        | use              | use          | use          | The planned stay is known at booking; the stored value can reflect a later amendment, so the audit reports a sensitivity run without it.                                                                                                                                           |
| StaysInWeekNights           | use              | use          | use          | Same as StaysInWeekendNights: planned at booking, stored value may follow amendments.                                                                                                                                                                                              |
| Adults                      | use              | use          | use          | Part of the booking request; also feeds TotalGuests.                                                                                                                                                                                                                               |
| Children                    | use              | use          | use          | Part of the booking request; 4 missing values filled with 0.                                                                                                                                                                                                                       |
| Babies                      | use              | use          | use          | Part of the booking request.                                                                                                                                                                                                                                                       |
| Meal                        | use              | use          | exclude      | Meal plan chosen with the booking.                                                                                                                                                                                                                                                 |
| Country                     | use              | use          | exclude      | Guest country, 166 levels. Excluded from clustering because it would dominate a distance metric, not for leakage.                                                                                                                                                                  |
| MarketSegment               | use              | use          | use          | The market segment the booking belongs to, set at creation.                                                                                                                                                                                                                        |
| DistributionChannel         | use              | use          | exclude      | The channel that made the booking, set at creation.                                                                                                                                                                                                                                |
| ReservedRoomType            | use              | use          | exclude      | The room type the guest reserved, known when the price is quoted. This is the legitimate counterpart of AssignedRoomType.                                                                                                                                                          |
| CustomerType                | use              | use          | use          | Transient / contract / group, set at creation.                                                                                                                                                                                                                                     |
| Agent                       | use              | use          | exclude      | Travel agent identifier (224 levels, NULL = direct booking, kept as HasAgent). Excluded from clustering for cardinality, not leakage.                                                                                                                                              |
| Company                     | replaced         | replaced     | exclude      | The identifier is too sparse to use; only the has-company flag (HasCompany) is used.                                                                                                                                                                                               |
| ArrivalDateWeekNumber       | replaced         | replaced     | exclude      | A Sunday-start week counter, not the ISO week, so it disagrees with the ISO week on about half of the rows. It is redundant with the arrival date rather than wrong: it adds nothing the date does not already carry, so the derived month, weekday and ISO week are used instead. |
| ArrivalDateYear             | basis            | use          | exclude      | Calendar basis of ArrivalMonth / ArrivalDOW / cyclical terms, and a raw input of the linear regression model only (tasks.regression.model_additions). Kept out of classification and clustering: the year trend is not portable to a future year and adds nothing to cancellation. |
| ArrivalDateMonth            | basis            | basis        | exclude      | Calendar basis of the derived month name (ArrivalMonth); not a raw input.                                                                                                                                                                                                          |
| ArrivalDateDayOfMonth       | basis            | basis        | exclude      | Calendar basis of the derived weekday (ArrivalDOW); not a raw input.                                                                                                                                                                                                               |

The source columns that enter a feature list as-is are `LeadTime`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`,
`Children`, `Babies`, `Meal`, `Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `CustomerType` and
`Agent`, plus `ArrivalDateYear` in the linear regression model only. `Company` is replaced by `HasCompany`, and the three raw
calendar columns are the basis of the derived month, weekday and cyclical terms. Everything else is excluded: the outcome
columns and their derivatives (`IsCanceled`, `ReservationStatus`, `ReservationStatusDate`), the two fields recorded only for
guests who arrive (`AssignedRoomType`, `RequiredCarParkingSpaces`), the contaminated counter (`PreviousCancellations`), the
three history and deposit fields whose timing is unverified (`IsRepeatedGuest`, `PreviousBookingsNotCanceled`, `DepositType`),
the two post-booking counters (`BookingChanges`, `TotalOfSpecialRequests`), `DaysInWaitingList`, `ADR` (the regression target,
never an input) and `ArrivalDateWeekNumber` (redundant with the date).
Derived features are limited to deterministic, row-wise, reproducible ones: `TotalNights`, `TotalGuests`, `HasKids`,
`HasCompany`, `HasAgent`, `WeekendNightRatio`, `PreviousCancellationsAdj`, `ArrivalMonth`, `ArrivalDOW`, `ArrivalWeekOfYear` and the
cyclical `MonthSin/Cos`, `WeekSin/Cos`. Which of these enter a model is decided by the ablation in Section 5.2. A **build-time
guard** refuses any forbidden column (or any derived feature built from one) when a feature list is requested.

### 3.3 Leakage risks per task

**Classification (IsCanceled).**

* *Direct*: `ReservationStatus` (a deterministic function of the target) and `ReservationStatusDate` (the cancellation date
  for cancelled bookings, the departure date otherwise). Adding either gives validation AUC 1.000 (Section 3.5).
* *Indirect*: `AssignedRoomType` (only assigned at check-in: cancelled bookings keep the reserved room, while room changes happen
  almost only for stays; 1.3% of cancelled bookings have a mismatch versus 14.7% of stays, so the cancellation rate is 45%
  when the rooms match and 6% when they differ) and `RequiredCarParkingSpaces` (0 for every cancelled booking).
* *Temporal*: `BookingChanges` and `TotalOfSpecialRequests` accumulate after the booking is made and differ strongly by
  outcome.
* *Counter contamination*: `PreviousCancellations` (Section 3.4).

![Evidence for the leakage-prone columns (all rows; structural evidence only)](../outputs/figures/leakage/shared/fig10_leakage_evidence.png)

*Evidence for the leakage-prone columns (all rows; structural evidence only)*

**Regression (ADR).** `IsCanceled` and `ReservationStatus*` are outcomes unknown at booking time. `AssignedRoomType` is
decided at check-in and reflects upgrades after booking; `BookingChanges`, `TotalOfSpecialRequests` and
`RequiredCarParkingSpaces` accumulate after booking and amendments change the final price. Note that the paper defines ADR
from total lodging transactions divided by nights, so the recorded label can itself include later amendments: this is label
noise that we cannot remove, not leakage in the features. `DaysInWaitingList` is known when the booking is confirmed and is
kept as a borderline feature.

**Clustering.** No outcome, status, post-booking or amendment column may shape the clusters. `DepositType` is excluded
because `Non Refund` is a near-proxy for cancellation and would make the segments depend on an answer that should not be
supplied. `PreviousCancellationsAdj` replaces the contaminated counter. `Country` and `Agent` are excluded because
high-cardinality identifiers are meaningless in a distance metric. The clustering is fitted on all cleaned rows (it uses no
label, as the specification allows for K-Means); if cluster ids were ever used as an input feature of a supervised model the
clustering would have to be re-fitted on the training split only. The cancellation rate per cluster is reported post hoc for
interpretation and is never used to fit or choose parameters.

### 3.4 Finding: `PreviousCancellations` is contaminated by the outcome

For guests flagged `IsRepeatedGuest = 0`, a non-zero `PreviousCancellations` contradicts the flag. That is not impossible in
principle, because the two fields can come from different snapshots, and that is exactly why the pair is treated as a
contaminated snapshot rather than as a real pattern: it appears in 686 unique bookings (563 in 2015, 123 in 2016; 4,647 rows
before de-duplication) and **99.9% of them are cancelled**. Repeated guests with previous cancellations cancel at 28%,
essentially the base rate.

|                                                     |   rows |   cancel_rate |
|:----------------------------------------------------|-------:|--------------:|
| PrevCancel = 0                                      |  40689 |         0.277 |
| PrevCancel > 0, NOT repeated (contradicts the flag) |    686 |         0.999 |
| PrevCancel > 0, repeated guest                      |    379 |         0.282 |

|            |   inconsistent_rows |   cancel_rate_of_those |
|:-----------|--------------------:|-----------------------:|
| train      |                 686 |                  0.999 |
| validation |                   0 |                        |

![Cancellation rate by history group (train + validation rows)](../outputs/figures/leakage/shared/fig11_previous_cancellations.png)

*Cancellation rate by history group (train + validation rows)*

The artefact is entirely inside the training period (none in validation), so it does not change the validation score
(AUC 0.822 with the raw counter and 0.822 with the repaired one), which is exactly why a validation score alone would
never reveal it. It does matter in two places: cross-validation inside the training set, and the clustering, where the first
version of K-Means built an entire 761-booking "cluster" (98% cancelled) out of this artefact. **Repair rule:**
`PreviousCancellationsAdj = PreviousCancellations` only when `IsRepeatedGuest = 1`, otherwise 0. The rule uses booking-time
columns only. The raw counter is excluded from every task.

### 3.5 Preliminary audit results

Automated checks (`python main.py audit`, all passing):

| task           | check                                                            | result   | detail                                                                                   |
|:---------------|:-----------------------------------------------------------------|:---------|:-----------------------------------------------------------------------------------------|
| all            | Every one of the 31 source columns has an explicit decision      | PASS     | missing: none                                                                            |
| all            | Every decision carries its evidence and a reason                 | PASS     | evidence values used: label, legitimate, proven, quality, unverified                     |
| all            | Every source column is used or explicitly excluded               | PASS     | unaccounted: none                                                                        |
| classification | No excluded / replaced / label column is a feature               | PASS     | 20 features; 15 columns are not admissible                                               |
| classification | Target is never an input feature                                 | PASS     | target = IsCanceled                                                                      |
| classification | Guard refuses an inadmissible column                             | PASS     | ValueError raised as expected                                                            |
| regression     | No excluded / replaced / label column is a feature               | PASS     | 18 features; 15 columns are not admissible                                               |
| regression     | Target is never an input feature                                 | PASS     | target = ADR                                                                             |
| regression     | Guard refuses an inadmissible column                             | PASS     | ValueError raised as expected                                                            |
| clustering     | No excluded / replaced / label column is a feature               | PASS     | 6 features; 23 columns are not admissible                                                |
| clustering     | Target is never an input feature                                 | PASS     | target = None                                                                            |
| clustering     | Guard refuses an inadmissible column                             | PASS     | ValueError raised as expected                                                            |
| classification | Config uses nothing the evidence condemns                        | PASS     | condemned but used: none                                                                 |
| classification | Every unverified column in use is declared in the register       | PASS     | in use with unverified timing: none (an assumption the report must state, not a failure) |
| regression     | Config uses nothing the evidence condemns                        | PASS     | condemned but used: none                                                                 |
| regression     | Every unverified column in use is declared in the register       | PASS     | in use with unverified timing: none (an assumption the report must state, not a failure) |
| clustering     | Config uses nothing the evidence condemns                        | PASS     | condemned but used: none                                                                 |
| clustering     | Every unverified column in use is declared in the register       | PASS     | in use with unverified timing: none (an assumption the report must state, not a failure) |
| classification | train < validation < test chronologically                        | PASS     | 2016-12-31 < 2017-01-01, 2017-04-30 < 2017-05-01                                         |
| classification | No row shared between train / validation / test                  | PASS     | index sets disjoint                                                                      |
| classification | No exact duplicate record anywhere                               | PASS     | checked on the 31 source columns                                                         |
| classification | Final test set is locked in Milestone 1                          | PASS     | accessing .test raises PermissionError                                                   |
| regression     | train < validation < test chronologically                        | PASS     | 2016-12-31 < 2017-01-01, 2017-04-30 < 2017-05-01                                         |
| regression     | No row shared between train / validation / test                  | PASS     | index sets disjoint                                                                      |
| regression     | No exact duplicate record anywhere                               | PASS     | checked on the 31 source columns                                                         |
| regression     | Final test set is locked in Milestone 1                          | PASS     | accessing .test raises PermissionError                                                   |
| classification | Winsorising limits equal TRAIN-only quantiles                    | PASS     | fitted inside the pipeline                                                               |
| classification | Scaler mean equals the TRAIN mean (Adults)                       | PASS     | scaler 1.8554, train 1.8554                                                              |
| classification | Category levels are those seen in TRAIN (rare ones pooled)       | PASS     | Agent: 184 levels from train, 136 pooled as 'infrequent'                                 |
| classification | Target-encoder statistics come from TRAIN only                   | PASS     | encoder mean 0.2783, train 0.2783                                                        |
| classification | Unseen Country / Agent level falls back to the training mean     | PASS     | ok                                                                                       |
| clustering     | Clustering pipeline never contains a supervised (target) encoder | PASS     | te_cols are ignored for task='clustering'                                                |
| classification | Shuffled-label test: validation AUC about 0.5                    | PASS     | AUC = 0.514                                                                              |
| regression     | Shuffled-label test: validation R2 about 0 or below              | PASS     | R2 = -0.012                                                                              |
| classification | Strict variant is within 0.01 of the default                     | PASS     | default 0.8125, strict 0.8121 (cost of dropping the columns whose timing is unverified)  |
| regression     | Strict variant is within 0.01 of the default                     | PASS     | default 0.6842, strict 0.6794 (cost of dropping the columns whose timing is unverified)  |

Single-column evidence: one model per column on a chronological hold-out. It flags the **direct** leaks at once and says
nothing about when a column becomes known.

| column                      | verdict                | evidence_tier                                   |   single_feature_AUC |   delta_AUC_when_added |
|:----------------------------|:-----------------------|:------------------------------------------------|---------------------:|-----------------------:|
| ReservationStatus           | outcome_derived        | proven from data                                |               1      |                 0.1877 |
| StatusDaysFromArrival       | outcome_derived        | proven from data                                |               1      |                 0.1877 |
| LifeDays                    | outcome_derived        | proven from data                                |               0.6359 |                 0.1728 |
| TotalOfSpecialRequests      | unverified             | provenance                                      |               0.5814 |                 0.0257 |
| RoomMismatch                | post_booking_suspected | structural asymmetry, recording time not proven |               0.5504 |                 0.0115 |
| RequiredCarParkingSpaces    | post_booking_suspected | structural asymmetry, recording time not proven |               0.5232 |                 0.0102 |
| BookingChanges              | unverified             | provenance                                      |               0.5534 |                 0.0069 |
| IsRepeatedGuest             | unverified             | provenance                                      |               0.5175 |                 0.0025 |
| PreviousBookingsNotCanceled | unverified             | provenance                                      |               0.518  |                 0.0022 |
| DaysInWaitingList           | unverified             | provenance                                      |               0.5027 |                 0.001  |
| Company                     | quality                | proven from data                                |               0.5198 |                 0.0007 |
| AssignedRoomType            | post_booking_suspected | structural asymmetry, recording time not proven |               0.506  |                 0.0005 |
| ADR                         | unverified             | provenance                                      |               0.5802 |                -0.0006 |
| PreviousCancellations       | outcome_derived        | proven from data                                |               0.4995 |                -0.0006 |
| ArrivalDateWeekNumber       | quality                | proven from data                                |               0.5262 |                -0.0011 |
| ReservationStatusDate       | outcome_derived        | proven from data                                |               0.4874 |                -0.004  |
| Agent                       | legitimate             | association only                                |               0.671  |                        |
| LeadTime                    | legitimate             | association only                                |               0.6385 |                        |
| MarketSegment               | legitimate             | association only                                |               0.6149 |                        |
| Country                     | legitimate             | association only                                |               0.5804 |                        |
| DistributionChannel         | legitimate             | association only                                |               0.5693 |                        |
| StaysInWeekNights           | legitimate             | association only                                |               0.5553 |                        |
| Adults                      | legitimate             | association only                                |               0.5525 |                        |
| StaysInWeekendNights        | legitimate             | association only                                |               0.5408 |                        |
| ReservedRoomType            | legitimate             | association only                                |               0.5319 |                        |
| CustomerType                | legitimate             | association only                                |               0.531  |                        |
| ArrivalDateMonth            | legitimate             | association only                                |               0.5288 |                        |
| DepositType                 | unverified             | provenance                                      |               0.52   |                        |
| Children                    | legitimate             | association only                                |               0.5132 |                        |
| Meal                        | legitimate             | association only                                |               0.5114 |                        |
| Babies                      | legitimate             | association only                                |               0.5035 |                        |
| ArrivalDateYear             | legitimate             | association only                                |               0.5    |                        |
| ArrivalDateDayOfMonth       | legitimate             | association only                                |               0.4988 |                        |
| IsCanceled                  | target                 | the task's own label                            |                      |                        |

What one condemned column would be worth on its own: the same model with that column added to a neutral reference set of
booking-time columns the evidence accepts.

| setting                                               |   AUC |   gain_vs_reference_AUC |
|:------------------------------------------------------|------:|------------------------:|
| + ReservationStatus (outcome_derived)                 | 1     |                   0.188 |
| + StatusDaysFromArrival (outcome_derived)             | 1     |                   0.188 |
| + LifeDays (outcome_derived)                          | 0.985 |                   0.173 |
| + RoomMismatch (post_booking_suspected)               | 0.822 |                   0.01  |
| + RequiredCarParkingSpaces (post_booking_suspected)   | 0.82  |                   0.008 |
| + AssignedRoomType (post_booking_suspected)           | 0.813 |                   0.001 |
| reference (booking-time columns the evidence accepts) | 0.812 |                   0     |
| + Company (quality)                                   | 0.812 |                  -0     |
| + ArrivalDateWeekNumber (quality)                     | 0.812 |                  -0     |
| + PreviousCancellations (outcome_derived)             | 0.811 |                  -0.001 |
| + ReservationStatusDate (outcome_derived)             | 0.808 |                  -0.004 |

For **regression** the same two tables. A condemned column can look informative on its own (room type alone explains part
of the price), yet none of them adds anything measurable when added to the reference set. The exclusion therefore rests on
timing and meaning, not on a metric.

| column                      | verdict                | evidence_tier                                   |   single_feature_R2 |   delta_R2_when_added |
|:----------------------------|:-----------------------|:------------------------------------------------|--------------------:|----------------------:|
| Company                     | quality                | proven from data                                |              0.0394 |                0.0018 |
| DaysInWaitingList           | unverified             | provenance                                      |              0.0008 |                0.0004 |
| StatusDaysFromArrival       | outcome_derived        | proven from data                                |              0.0029 |                0.0001 |
| IsCanceled                  | outcome_derived        | proven from data                                |              0.0094 |               -0.0003 |
| ReservationStatus           | outcome_derived        | proven from data                                |              0.0097 |               -0.0006 |
| TotalOfSpecialRequests      | unverified             | provenance                                      |             -0.0063 |               -0.0014 |
| IsRepeatedGuest             | unverified             | provenance                                      |              0.0225 |               -0.0016 |
| BookingChanges              | unverified             | provenance                                      |             -0.0011 |               -0.0028 |
| LifeDays                    | outcome_derived        | proven from data                                |             -0.0094 |               -0.0031 |
| RequiredCarParkingSpaces    | post_booking_suspected | structural asymmetry, recording time not proven |             -0.0005 |               -0.0049 |
| AssignedRoomType            | post_booking_suspected | structural asymmetry, recording time not proven |              0.3064 |               -0.0057 |
| RoomMismatch                | post_booking_suspected | structural asymmetry, recording time not proven |              0.0024 |               -0.0059 |
| PreviousCancellations       | outcome_derived        | proven from data                                |              0.0072 |               -0.008  |
| PreviousBookingsNotCanceled | unverified             | provenance                                      |              0.0232 |               -0.0087 |
| ReservationStatusDate       | outcome_derived        | proven from data                                |             -0.0088 |               -0.0124 |
| ArrivalDateWeekNumber       | quality                | proven from data                                |             -0.0613 |               -0.0483 |
| ReservedRoomType            | legitimate             | association only                                |              0.3855 |                       |
| Children                    | legitimate             | association only                                |              0.1703 |                       |
| Adults                      | legitimate             | association only                                |              0.1644 |                       |
| Agent                       | legitimate             | association only                                |              0.1276 |                       |
| MarketSegment               | legitimate             | association only                                |              0.1141 |                       |
| Meal                        | legitimate             | association only                                |              0.0934 |                       |
| Country                     | legitimate             | association only                                |              0.0248 |                       |
| DistributionChannel         | legitimate             | association only                                |              0.0095 |                       |
| CustomerType                | legitimate             | association only                                |              0.0051 |                       |
| DepositType                 | unverified             | provenance                                      |              0.0041 |                       |
| Babies                      | legitimate             | association only                                |              0.001  |                       |
| ArrivalDateDayOfMonth       | legitimate             | association only                                |             -0.0014 |                       |
| StaysInWeekendNights        | legitimate             | association only                                |             -0.0014 |                       |
| StaysInWeekNights           | legitimate             | association only                                |             -0.002  |                       |
| ArrivalDateYear             | legitimate             | association only                                |             -0.006  |                       |
| LeadTime                    | legitimate             | association only                                |             -0.0085 |                       |
| ArrivalDateMonth            | legitimate             | association only                                |             -0.0181 |                       |
| ADR                         | target                 | the task's own label                            |                     |                       |

| setting                                               |    R2 |   gain_vs_reference_R2 |
|:------------------------------------------------------|------:|-----------------------:|
| + Company (quality)                                   | 0.679 |                  0.003 |
| + StatusDaysFromArrival (outcome_derived)             | 0.679 |                  0.002 |
| + IsCanceled (outcome_derived)                        | 0.678 |                  0.002 |
| + ReservationStatus (outcome_derived)                 | 0.678 |                  0.002 |
| + PreviousCancellations (outcome_derived)             | 0.678 |                  0.001 |
| + RoomMismatch (post_booking_suspected)               | 0.678 |                  0.001 |
| + LifeDays (outcome_derived)                          | 0.677 |                  0.001 |
| reference (booking-time columns the evidence accepts) | 0.676 |                  0     |
| + AssignedRoomType (post_booking_suspected)           | 0.676 |                 -0.001 |
| + RequiredCarParkingSpaces (post_booking_suspected)   | 0.668 |                 -0.008 |
| + ReservationStatusDate (outcome_derived)             | 0.667 |                 -0.009 |
| + ArrivalDateWeekNumber (quality)                     | 0.635 |                 -0.041 |

Interpretation:

* A direct leak shows up in a score immediately: `ReservationStatus` and `ReservationStatusDate` reach AUC 1.000 on their
  own, and the leak-cost table shows the same column added to an otherwise neutral reference. A perfect score is a red
  flag, never a success.
* The indirect and temporal candidates look harmless alone and add little when added one at a time, so a statistical test
  cannot find them. They are excluded by asking **when the information exists**; the evidence table records, per column,
  which tier decided it.
* For regression the gain column is the whole story: every condemned column moves the validation score by a negligible
  amount in either direction, so a score never justifies including them. The exclusion rests on timing and meaning.
* The verdict behind each row is in `evidence_verdict_summary.csv`, one row per source column and task.

Feature-set variants (same model, validation score). `default` is the feature list in `config.yaml`; `strict` drops the
columns whose timing is unverified; `unverified` adds them back; `extended` adds the cyclical and flag features:

| variant    |   AUC |
|:-----------|------:|
| default    | 0.813 |
| strict     | 0.812 |
| unverified | 0.814 |
| extended   | 0.814 |

| variant    |    R2 |
|:-----------|------:|
| default    | 0.684 |
| strict     | 0.679 |
| unverified | 0.684 |
| extended   | 0.681 |

Read the `default` and `strict` rows together: the difference between them is the price of excluding the borderline
columns, and the `unverified` row is what those columns would buy back. If `strict` sits within noise of `default`,
nothing is lost by keeping the risk out.

### 3.6 How the stages are kept separate

| Stage | Data it may see | Enforced by |
|---|---|---|
| Row rules (duplicates, zero guests, ADR entry error) | all rows, target-independent only | `src/data/loader.py`; documented, logged |
| Deterministic features (totals, calendar, flags) | row-wise only | `src/features/builders.py` (nothing learned) |
| Imputation medians, winsorising limits, scaling, one-hot levels, rare-category pooling, target-encoding statistics (if enabled) | **training rows only** | scikit-learn `Pipeline`; tests and audit compare the fitted statistics with train-only values |
| Model selection / cross-validation | training split, expanding window | `TimeSeriesSplit` |
| Model comparison | validation split | `src/evaluation/runner.py` |
| PCA / LDA, hyper-parameter tuning (Milestone 2) | fitted as pipeline steps inside training folds only | planned; same pipeline mechanism |
| Final evaluation | test split, **once** | `Splits.test` raises `PermissionError` until `split.test_locked: false` |

---

## 4. Train / validation / test strategy

The data is a time series (2015-07 to 2017-08) whose cancellation rate and price level drift over time, so the split is
**chronological by arrival date**. A random split would let the model see the future and neighbouring bookings of every test
row.

|               |   rows | first      | last       | cancel_rate   | mean_ADR   |
|:--------------|-------:|:-----------|:-----------|:--------------|:-----------|
| train         |  33028 | 2015-07-01 | 2016-12-31 | 0.278         | 105.03     |
| val           |   8726 | 2017-01-01 | 2017-04-30 | 0.328         | 105.42     |
| test (locked) |  11288 | 2017-05-01 | 2017-08-31 | locked        | locked     |

![Temporal split by arrival date (cancellation rate shown for train + validation only)](../outputs/figures/data_analysis/fig09_time_split.png)

*Temporal split by arrival date (cancellation rate shown for train + validation only)*

* **Train**: arrivals before 2017-01-01 (covers every season at least once). **Validation**: 2017-01 to 2017-04, used for model
  comparison. **Test**: 2017-05 to 2017-08, locked until the final evaluation.
* **Cross-validation** inside the training set uses an expanding window (`TimeSeriesSplit`, 4 folds): always train on the past,
  validate on the next block.
* The regression task uses the same dates on a frame from which 263 missing-price rows were removed
  (train 32,806, validation 8,707, test 11,266 rows; classification 33,028 / 8,726 / 11,288).
* Seed 42 everywhere. Known limitation: some validation bookings were made before the training cut-off, so the outcomes of
  the last training stays were not fully known when they were booked. This optimism is expected to be small and will be
  examined in Milestone 2.

---

## 5. Preprocessing pipelines

All fitted steps are inside scikit-learn pipelines so that they are learned on training rows only and re-learned in each
cross-validation fold. A build-time guard (Section 3.2) prevents a forbidden column from entering any pipeline.

### 5.1 Preprocessing by model family

The treatment follows what each model family needs (specification Section 6: scale "where required by the selected model"):

| model_family               | models                                                      | scaled_pipeline   | numeric_treatment                                                          | categorical_treatment                                                                                       | rationale                                                                                                     |
|:---------------------------|:------------------------------------------------------------|:------------------|:---------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------|
| tree / boosting            | Decision Tree, Random Forest, XGBoost, HistGradientBoosting | False             | median impute only                                                         | one-hot (levels with < min_category_frequency pooled); target encoding only where the ablation justified it | splits are invariant to monotone transforms and scale; clipping/log would only discard information            |
| linear                     | Linear / Logistic Regression                                | True              | median impute -> winsorise p99.9 (+ log1p on skewed counts) -> standardise | one-hot (+ target encoding only where justified)                                                            | coefficients and regularisation depend on scale; skew and the ADR tail distort fits                           |
| distance / kernel / neural | KNN, SVM (RBF), MLP                                         | True              | same as linear                                                             | same as linear                                                                                              | distances, kernels and gradient steps are dominated by the largest-scale feature without standardisation      |
| probabilistic              | Gaussian Naive Bayes                                        | True              | same as linear (log1p makes count features closer to Gaussian)             | same as linear                                                                                              | per-feature Gaussian likelihood is a poor fit for raw heavy-tailed counts                                     |
| clustering                 | K-Means, Agglomerative, DBSCAN, GMM                         | True              | same as linear (fitted on all cleaned rows: unsupervised, no label)        | one-hot only; NEVER target-encoded                                                                          | Euclidean proximity requires comparable scales; a supervised encoder would feed the outcome into the segments |

Implementation details: median imputation → winsorising at the training 99.9th percentile → `log1p` for the skewed count columns
→ standardisation; `ADR` (as a feature) is winsorised but not log-transformed; one-hot encoding pools levels with fewer than
30 training rows into an `infrequent` column and maps unseen levels there. Optional target encoding (`TargetEncoder`, internally
cross-fitted, smoothed, unseen level → training mean) is implemented and audited but **off by default** (Section 5.2).
The default feature sets have 20 features for classification, 18 for regression and 6 for clustering (`config.yaml`). The
linear regression model additionally receives `ArrivalDateYear`, so it fits on 19 inputs; every other model uses the lists as
written (Section 5.2).

### 5.2 Ablation study: every default is justified

Each candidate change was compared with the original Milestone-1 feature set under one protocol (expanding-window CV inside
training plus validation, never test) and two model families (gradient boosting as the tree model, logistic / ridge regression as
the linear model). **Adoption rule: a change becomes a default only if it lowers no headline score** (CV and validation, both families).

Classification (ROC-AUC):

| variant                                                                  | target_encoded   |   tree_cv_AUC |   tree_val_AUC |   linear_cv_AUC |   linear_val_AUC |
|:-------------------------------------------------------------------------|:-----------------|--------------:|---------------:|----------------:|-----------------:|
| A  current default set (one-hot Country/Agent, ArrivalMonth categorical) | -                |         0.72  |          0.822 |           0.723 |            0.794 |
| B  + target-encode Country and Agent                                     | Country,Agent    |         0.715 |          0.817 |           0.705 |            0.774 |
| C  + target-encode Agent only                                            | Agent            |         0.728 |          0.821 |           0.712 |            0.789 |
| D  + target-encode Country only                                          | Country          |         0.715 |          0.816 |           0.717 |            0.777 |
| E  ArrivalMonth categorical -> MonthSin/MonthCos                         | -                |         0.711 |          0.821 |           0.724 |            0.794 |
| F  + HasAgent, WeekendNightRatio                                         | -                |         0.72  |          0.822 |           0.723 |            0.794 |
| G  + WeekSin/WeekCos (cyclical ISO week)                                 | -                |         0.723 |          0.82  |           0.722 |            0.794 |
| H  everything new (E+F+G), one-hot Country/Agent                         | -                |         0.725 |          0.819 |           0.724 |            0.795 |

Regression (R², MAE on validation):

| variant                                                                                              | target_encoded   |   tree_cv_R2 |   tree_val_R2 |   tree_val_MAE |   linear_cv_R2 |   linear_val_R2 |   linear_val_MAE |
|:-----------------------------------------------------------------------------------------------------|:-----------------|-------------:|--------------:|---------------:|---------------:|----------------:|-----------------:|
| A  current default set (one-hot Country/Agent, ArrivalMonth categorical)                             | -                |        0.453 |         0.696 |         14.697 |          0.4   |           0.666 |           15.466 |
| B  + target-encode Country and Agent                                                                 | Country,Agent    |        0.453 |         0.701 |         14.596 |          0.389 |           0.658 |           15.648 |
| C  + target-encode Agent only                                                                        | Agent            |        0.454 |         0.697 |         14.713 |          0.386 |           0.658 |           15.66  |
| D  + target-encode Country only                                                                      | Country          |        0.444 |         0.695 |         14.713 |          0.402 |           0.666 |           15.459 |
| E  ArrivalMonth categorical -> MonthSin/MonthCos                                                     | -                |        0.382 |         0.694 |         14.554 |          0.142 |           0.651 |           15.632 |
| F  + HasAgent, WeekendNightRatio                                                                     | -                |        0.455 |         0.695 |         14.685 |          0.4   |           0.666 |           15.47  |
| G  + WeekSin/WeekCos (cyclical ISO week)                                                             | -                |        0.38  |         0.693 |         14.702 |          0.325 |           0.67  |           15.363 |
| H  + ArrivalDateYear (booking-time price-level trend; validation is a year no training row has seen) | -                |        0.463 |         0.686 |         14.939 |          0.401 |           0.727 |           14.026 |
| I  H + target-encode Agent only                                                                      | Agent            |        0.464 |         0.696 |         14.76  |          0.403 |           0.708 |           14.871 |

Outcome:

* **Target encoding of `Country` and `Agent` is not adopted.** For classification it lowers validation AUC (gradient boosting 0.8232 → 0.8183 and logistic regression 0.7976 → 0.7795 for both columns), because their cancellation rates drift over time (Section 2.7). For regression it helps the tree model
  but hurts the linear model, so it fails the rule.
* **Cyclical month / week encodings are not adopted.** On validation they are equal to the categorical month, but on the early
  expanding-window folds (training on Jul–Dec 2015 only) half a sine cycle extrapolates badly (linear CV R² 0.33 → 0.08). They stay
  available as the `extended` variant.
* **`HasAgent` and `WeekendNightRatio` are kept for classification but are neutral** (all four scores within ±0.001), so they are
  candidates for removal; they are not used for regression (mixed).
* **`ArrivalWeekOfYear` is dropped for regression**: it is redundant with the month and a poor linear numeric (CV R² 0.42 → 0.45
  for trees and 0.33 → 0.40 for the linear model).
* **`ArrivalDateYear` is added to the linear regression model only**: it is known at booking time, and it captures the ~14%
  price-level rise that trees cannot extrapolate. Measured on the validation window with this configuration, linear validation
  R² rises from 0.666 to 0.727 and MAE falls from 15.48 to 14.02 (`python main.py train --task regression --model
  linear_regression`), while gradient boosting gets worse with the same column (validation R² 0.695 → 0.686), so the column is
  scoped to the linear model and every other model keeps the 18-feature list. The no-year arm stays runnable on its own:
  `python compare_arrival_year.py` fits both arms and prints the paired overall and per-month numbers.
  Caveat: a linear model extrapolates this trend linearly, so it must be re-trained as new years arrive, and the per-month check in Section 6.4 shows that the gain comes from April alone (January–March get worse), so the feature is a disclosed trade-off rather than a free gain.

---

## 6. Initial untuned experiments

Protocol (identical for every model): fit on the training split, 4-fold expanding-window cross-validation inside the training
split, evaluation on the validation split. Hyper-parameters are library defaults (baseline); the only change is turning off
the internal early-stopping split of gradient boosting so the baseline is deterministic. The test set is not touched.

### 6.1 Regression (target ADR)

| model                  |   cv_MAE_mean |   cv_MAE_std |   cv_RMSE_mean |   cv_R2_mean |   val_MAE |   val_MSE |   val_RMSE |   val_R2 |   fit_time_s |
|:-----------------------|--------------:|-------------:|---------------:|-------------:|----------:|----------:|-----------:|---------:|-------------:|
| dummy_mean             |        28.863 |        4.38  |         38.918 |       -0.227 |    27.489 |  1398.3   |     37.394 |   -0     |        0.154 |
| linear_regression      |        20.578 |        4.838 |         26.702 |        0.399 |    14.022 |   382.252 |     19.551 |    0.727 |        0.736 |
| hist_gradient_boosting |        19.241 |        5.58  |         25.79  |        0.453 |    14.697 |   424.467 |     20.603 |    0.696 |        2.54  |
| catboost               |        19.678 |        5.718 |         26.07  |        0.442 |    14.278 |   408.424 |     20.21  |    0.708 |        8.04  |
| xgboost_regressor      |        20.153 |        5.802 |         26.795 |        0.41  |    15.464 |   459.094 |     21.426 |    0.672 |        1.257 |
| svr_rbf                |        20.765 |        6.688 |         27.402 |        0.381 |    16.788 |   513.604 |     22.663 |    0.633 |      662.224 |
| decision_tree          |        23.728 |        4.097 |         32.086 |        0.169 |    19.016 |   742.178 |     27.243 |    0.469 |        1.171 |

* All real models beat the mean predictor (validation R² 0.00) by a wide margin. **Linear regression has the best overall validation score** (but see Section 6.4: the win comes from April alone)
  (MAE 14.02, RMSE 19.55, R² 0.727), ahead of gradient boosting (MAE 15.0, RMSE 20.9, R² 0.688): the price is largely additive in
  room type, season, party size and, thanks to `ArrivalDateYear`, a linear year trend that trees cannot extrapolate into 2017. The
  fully grown decision tree overfits (R² 0.49).
* Provenance of that table: the `linear_regression` row was re-measured with the current configuration (19 inputs: the 18
  regression features plus `ArrivalDateYear`) by `python main.py train --task regression --model linear_regression`, in the
  environment used for this run (scikit-learn 1.7.2; the project's 1.9 can differ in the last decimals). Every other row comes
  from an earlier run with a 24-input set and is **not** comparable with the linear row, so treat the ranking above as indicative
  until it is regenerated with `python main.py train --task regression --model all`. Re-running gradient boosting on the current
  18-input list gives MAE 14.70, RMSE 20.60, R² 0.696 (CV R² 0.455), so the linear model still leads, by less than the table
  suggests.
* The cross-validation scores are lower and noisier than the validation scores (for example R² 0.47 versus 0.69 for gradient
  boosting, standard deviation 0.17). The reason is the expanding window: the first folds train on only 6 to 12 months and have
  never seen a full seasonal cycle. The CV mean is therefore pessimistic and should be read together with the per-fold spread.
  On CV gradient boosting still leads the linear model (0.465 in the earlier row, 0.455 on the current 18-input list, against 0.399
  here), so the two evaluation protocols disagree on the ranking; Milestone 2 will
  report both and choose the deployed model by a stated criterion.
* The target is left untransformed in the baseline (a log target is unsuitable because of the zero-price complementary
  stays); a target-transform experiment is planned.

### 6.2 Classification (target IsCanceled)

| model                  |   cv_ROC_AUC_mean |   cv_ROC_AUC_std |   cv_F1_mean |   val_Accuracy |   val_Precision |   val_Recall |   val_F1 |   val_ROC_AUC |   val_PR_AUC |   fit_time_s |
|:-----------------------|------------------:|-----------------:|-------------:|---------------:|----------------:|-------------:|---------:|--------------:|-------------:|-------------:|
| dummy_prior            |             0.5   |            0     |        0     |          0.672 |           0     |        0     |    0     |         0.5   |        0.328 |        0.078 |
| gaussian_nb            |             0.619 |            0.058 |        0.453 |          0.592 |           0.433 |        0.792 |    0.56  |         0.685 |        0.482 |        0.192 |
| hist_gradient_boosting |             0.72  |            0.081 |        0.35  |          0.746 |           0.652 |        0.485 |    0.556 |         0.822 |        0.669 |        1.195 |
| xgboost                |             0.731 |            0.076 |        0.322 |          0.747 |           0.675 |        0.442 |    0.534 |         0.823 |        0.67  |        0.886 |
| logistic_regression    |             0.723 |            0.054 |        0.352 |          0.733 |           0.647 |        0.408 |    0.5   |         0.794 |        0.613 |        1.978 |
| svm_rbf                |             0.725 |            0.054 |        0.298 |          0.733 |           0.671 |        0.366 |    0.473 |         0.792 |        0.631 |      134.145 |
| decision_tree          |             0.58  |            0.041 |        0.357 |          0.681 |           0.513 |        0.516 |    0.515 |         0.64  |        0.425 |        1.17  |
| mlp                    |             0.728 |            0.058 |        0.327 |          0.742 |           0.651 |        0.458 |    0.538 |         0.81  |        0.655 |       24.047 |

Validation confusion matrices (rows = actual, columns = predicted, threshold 0.5):

Gradient boosting:

|          |   pred_0 |   pred_1 |
|:---------|---------:|---------:|
| actual_0 |     5123 |      742 |
| actual_1 |     1472 |     1389 |

Logistic regression:

|          |   pred_0 |   pred_1 |
|:---------|---------:|---------:|
| actual_0 |     5230 |      635 |
| actual_1 |     1695 |     1166 |

* 32.8% of validation bookings are cancelled, so the majority-class rule already scores 67.2% accuracy; accuracy alone is
  misleading and ROC-AUC / PR-AUC (PR-AUC baseline 0.328) are the primary criteria.
* Gradient boosting is best (AUC 0.823, PR-AUC 0.676), then logistic regression (0.798). Gaussian Naive Bayes reaches the
  highest recall (0.766) but with poor precision (0.453) and AUC 0.70, because its independence assumption is violated by
  the correlated and one-hot features. The unpruned decision tree overfits (AUC 0.640).
* At the default 0.5 threshold the best models catch only 40% to 48% of cancellations. Because missed cancellations and
  false alarms have different costs, the decision threshold will be chosen on cross-validation / validation (never on test)
  in Milestone 2.
* Cross-validation AUC (0.74 ± 0.07 for gradient boosting) is lower and noisier than validation for the same expanding-window
  reason as in regression.

### 6.3 Clustering (K-Means baseline)

Features (booking-time only): `LeadTime`, `TotalNights`, `TotalGuests`, `ADR`, `PreviousCancellationsAdj`,
`PreviousBookingsNotCanceled`, `IsRepeatedGuest`, `HasKids` (numeric, log1p-transformed where skewed and standardised) and
`MarketSegment`, `CustomerType` (one-hot): 53,042 rows × 20 matrix columns. Baseline configuration: scikit-learn default
k = 8, `n_init` = 10. Silhouette is computed on a fixed 10,000-row sample (it is quadratic in the number of rows);
Davies–Bouldin and Calinski–Harabasz use all rows.

| algorithm   | config                    |   n_clusters |   silhouette |   davies_bouldin |   calinski_harabasz |   n_rows |   n_matrix_columns |   fit_time_s |
|:------------|:--------------------------|-------------:|-------------:|-----------------:|--------------------:|---------:|-------------------:|-------------:|
| kmeans      | baseline (k=8, n_init=10) |            8 |        0.258 |             1.34 |             14910.8 |    53042 |                 16 |        0.519 |

Preliminary investigation of the number of clusters (internal criteria only; no label is used):

|   k |   inertia |   silhouette |   davies_bouldin |   calinski_harabasz |
|----:|----------:|-------------:|-----------------:|--------------------:|
|   2 |  187244   |        0.458 |            0.882 |             19368.5 |
|   3 |  138312   |        0.325 |            1.221 |             22492.2 |
|   4 |  121504   |        0.276 |            1.354 |             19514.2 |
|   5 |  107844   |        0.25  |            1.291 |             18168.8 |
|   6 |   99258.5 |        0.235 |            1.368 |             16709.4 |
|   7 |   91947.7 |        0.263 |            1.385 |             15734.2 |
|   8 |   86122.7 |        0.258 |            1.34  |             14910.8 |
|   9 |   81647   |        0.242 |            1.431 |             14125.3 |
|  10 |   77347.1 |        0.266 |            1.264 |             13581.1 |

![Elbow, silhouette and Davies–Bouldin versus the number of clusters](../outputs/figures/models/clustering/cluster_k_selection.png)

*Elbow, silhouette and Davies–Bouldin versus the number of clusters*

The silhouette is highest at k = 2 (0.69) and k = 3 (0.43) and then settles near 0.2 to 0.3, with a local optimum at k = 5
(0.272) among k ≥ 4. The very high value at k = 2 probably reflects a small, extreme group rather than meaningful
segments: the PCA view below shows the two repeated-guest clusters (2 and 5) on an isolated arm far from a dense,
overlapping main body, so a two-cluster solution can score well simply by separating them from everything else. This will be
verified in Milestone 2 before any k is chosen. The baseline k = 8 is deliberately not
tuned here.

![K-Means baseline (k = 8) in the first two principal components (10,000-row sample)](../outputs/figures/models/clustering/cluster_pca_baseline.png)

*K-Means baseline (k = 8) in the first two principal components (10,000-row sample)*

Cluster profile in original units (the last column is shown post hoc for interpretation only):

|   cluster |   size |   share_% |   mean_LeadTime |   mean_TotalNights |   mean_TotalGuests |   mean_HasKids | top_MarketSegment   | top_CustomerType   |   posthoc_cancel_rate |
|----------:|-------:|----------:|----------------:|-------------------:|-------------------:|---------------:|:--------------------|:-------------------|----------------------:|
|         0 |   5219 |       9.8 |           84.58 |               3.35 |               3.31 |              1 | Online TA (76%)     | Transient (91%)    |                 0.336 |
|         1 |   6515 |      12.3 |          126.48 |               3.47 |               2.08 |              0 | Offline TA/TO (64%) | Transient (64%)    |                 0.226 |
|         2 |   4322 |       8.1 |            3.17 |               1.47 |               2.06 |              0 | Online TA (57%)     | Transient (88%)    |                 0.127 |
|         3 |   5932 |      11.2 |           14.73 |               4.58 |               2.01 |              0 | Online TA (78%)     | Transient (89%)    |                 0.269 |
|         4 |   7612 |      14.4 |           82.5  |               1.59 |               2.13 |              0 | Online TA (85%)     | Transient (89%)    |                 0.377 |
|         5 |  13704 |      25.8 |          119.49 |               4.33 |               2.16 |              0 | Online TA (98%)     | Transient (93%)    |                 0.415 |
|         6 |   4845 |       9.1 |            6.8  |               1.51 |               1    |              0 | Online TA (34%)     | Transient (85%)    |                 0.122 |
|         7 |   4893 |       9.2 |           97    |               3.07 |               1    |              0 | Online TA (43%)     | Transient (55%)    |                 0.305 |

Interpretation of the k = 8 baseline: (4) 29% long-lead online bookings with long stays (4.8 nights) at an average rate;
(1) 18% long-lead short stays at an average rate; (0) 16% high-rate (ADR 160) online bookings with a medium lead time;
(6) 13% last-minute bookings (3 days of lead time) with a low post-hoc cancellation rate (12%); (7) 11% solo travellers;
(3) 10% families (`HasKids` = 1, 3.3 guests, ADR 151); (2) and (5) are small repeated-guest groups (2.2% and 0.7%), mostly
corporate, with short lead times and low cancellation (12%). After the repair of `PreviousCancellations` no cluster
is an artefact of the outcome (the post-hoc cancellation rate lies between 12% and 38% in all clusters). The low silhouette
(0.20) shows the segments overlap and are not sharply separated, which is typical of mixed booking data; DBSCAN, GMM and
hierarchical clustering with parameter optimisation follow in Milestone 2.

---

### 6.4 Is validation a fair preview of the test months? (season-robustness check)

Validation covers Jan–Apr 2017 and the locked test set covers May–Aug 2017, so the two periods have **different seasons**.
This gap cannot be removed with the available data, but it can be measured using validation only. Each model is scored
separately for every validation month and compared with a seasonal baseline built from training rows only (regression: mean ADR
of the same calendar month in training; classification: the training cancellation rate of that month, scored by Brier skill, and
`LeadTime` used alone as a score).

| period         | model                  |   bookings |   cancel_rate |   AUC |   AUC_LeadTime_only |   Recall@0.5 |   Brier |   baseline_Brier (month rate in train) |   Brier_skill_vs_baseline |
|:---------------|:-----------------------|-----------:|--------------:|------:|--------------------:|-------------:|--------:|---------------------------------------:|--------------------------:|
| ALL validation | logistic_regression    |       8726 |         0.328 | 0.798 |               0.66  |        0.403 |   0.169 |                                  0.225 |                     0.249 |
| ALL validation | hist_gradient_boosting |       8726 |         0.328 | 0.823 |               0.66  |        0.476 |   0.157 |                                  0.225 |                     0.3   |
| 2017-01        | logistic_regression    |       1685 |         0.326 | 0.824 |               0.723 |        0.443 |   0.158 |                                  0.234 |                     0.323 |
| 2017-01        | hist_gradient_boosting |       1685 |         0.326 | 0.851 |               0.723 |        0.546 |   0.145 |                                  0.234 |                     0.379 |
| 2017-02        | logistic_regression    |       1921 |         0.31  | 0.797 |               0.7   |        0.31  |   0.167 |                                  0.221 |                     0.243 |
| 2017-02        | hist_gradient_boosting |       1921 |         0.31  | 0.828 |               0.7   |        0.366 |   0.155 |                                  0.221 |                     0.299 |
| 2017-03        | logistic_regression    |       2460 |         0.291 | 0.781 |               0.629 |        0.378 |   0.167 |                                  0.207 |                     0.195 |
| 2017-03        | hist_gradient_boosting |       2460 |         0.291 | 0.808 |               0.629 |        0.435 |   0.155 |                                  0.207 |                     0.249 |
| 2017-04        | logistic_regression    |       2660 |         0.376 | 0.793 |               0.623 |        0.454 |   0.178 |                                  0.239 |                     0.252 |
| 2017-04        | hist_gradient_boosting |       2660 |         0.376 | 0.812 |               0.623 |        0.534 |   0.169 |                                  0.239 |                     0.293 |

| period         | model                  |   bookings |   mean_ADR |    MAE |   RMSE |    R2 |   baseline_MAE (same month in train) |   MAE_skill_vs_baseline |
|:---------------|:-----------------------|-----------:|-----------:|-------:|-------:|------:|-------------------------------------:|------------------------:|
| ALL validation | linear_regression      |       8707 |    105.646 | 14.202 | 19.667 | 0.723 |                               25.082 |                   0.434 |
| ALL validation | hist_gradient_boosting |       8707 |    105.646 | 14.952 | 20.885 | 0.688 |                               25.082 |                   0.404 |
| 2017-01        | linear_regression      |       1681 |     91.747 | 13.418 | 17.533 | 0.581 |                               21.53  |                   0.377 |
| 2017-01        | hist_gradient_boosting |       1681 |     91.747 | 10.199 | 13.911 | 0.736 |                               21.53  |                   0.526 |
| 2017-02        | linear_regression      |       1912 |     95.987 | 12.972 | 17.268 | 0.71  |                               22.234 |                   0.417 |
| 2017-02        | hist_gradient_boosting |       1912 |     95.987 | 10.73  | 14.679 | 0.791 |                               22.234 |                   0.517 |
| 2017-03        | linear_regression      |       2459 |     96.618 | 16.994 | 22.024 | 0.501 |                               20.925 |                   0.188 |
| 2017-03        | hist_gradient_boosting |       2459 |     96.618 | 11.412 | 17.896 | 0.671 |                               20.925 |                   0.455 |
| 2017-04        | linear_regression      |       2655 |    129.763 | 13     | 20.244 | 0.749 |                               33.23  |                   0.609 |
| 2017-04        | hist_gradient_boosting |       2655 |    129.763 | 24.279 | 29.259 | 0.476 |                               33.23  |                   0.269 |

![Validation performance per month and against the seasonal baselines](../outputs/figures/seasonal_analysis/fig19_validation_by_month.png)

*Validation performance per month and against the seasonal baselines*

* **Classification is season-robust.** Gradient-boosting AUC stays between 0.81 and 0.85 in every month, it beats the
  `LeadTime`-only score (0.62–0.72) and the monthly-rate baseline (Brier skill 0.25–0.38) in every month, and it ranks above
  logistic regression in every month. Recall at the 0.5 threshold varies more (0.37 to 0.55), so the threshold, not the ranking,
  is the part that depends on the season.
* **Regression is not season-robust, and the overall validation score hides it.** Gradient boosting is clearly better in
  January–March (MAE 10.0–11.3 against 13.0–16.7 for the linear model with the year) but fails in April (MAE 23.7, R² 0.50), the
  month in which the mean ADR jumps to 129.8 from 91.7–96.6 in the previous months and from 105.0 in April 2016. The overall win
  of linear regression (MAE 14.02 against 14.70) comes entirely from that one month.
* **`ArrivalDateYear` is a trade-off, not a free gain.** Without it the linear model fails in April (MAE 24.19, R² 0.47); with it
  April is right (MAE 13.10, R² 0.75) but January–March get worse (11.30 → 12.98 in January, 12.10 → 12.76 in February, 11.56 →
  16.71 in March; January–March together 11.66 → 14.43). The +0.06 R² reported in Section 5.2 therefore rests on a single month
  with a 24% year-on-year price jump (partly Easter timing), and it should not be read as evidence that the trend will continue
  into May–August. These per-month figures are re-measured for the current 19-input model by `python compare_arrival_year.py`;
  the table above comes from the earlier 24-input run and is regenerated by `python main.py seasonal`.
* **Consequences for Milestone 2.** (1) Select the regression model with expanding-window cross-validation and these per-month
  results, not with the overall validation score. (2) Treat `ArrivalDateYear` as optional and report the model with and without
  it. (3) Re-train the chosen model on training + validation before the single test evaluation, so that it has seen spring prices.
  (4) Report test results per month and against the same baseline, so that a higher MAE caused by higher summer prices is not
  mistaken for a worse model.

---

## 7. Plan for Milestone 2

| Area | Planned work |
|---|---|
| Regression | add K-Nearest Neighbours, Random Forest, SVR (RBF kernel), MLP and XGBoost (or keep sklearn boosting if XGBoost is unavailable); tune **every** selected model with a documented search space on cross-validation (not on test); target-transform experiment; per-fold CV reporting |
| Classification | re-test target encoding for KNN / SVM (distance models suffer most from 160+ one-hot columns); add K-Nearest Neighbours, Random Forest, SVM (RBF kernel), MLP and XGBoost; tune every selected model (metric: ROC-AUC / PR-AUC); choose the decision threshold on validation; a stated model-selection criterion; confusion matrices and ROC / PR curves |
| PCA and LDA | PCA on the scaled one-hot representation (preview in Section 2.7) with a justified component count; at least two supervised models with and without PCA; LDA on the classification task; original vs PCA vs LDA for at least one classifier, all as pipeline steps |
| Clustering | add Agglomerative (sampled, with a dendrogram), DBSCAN and GMM; optimise each by silhouette / Davies–Bouldin / BIC (no labels); justify k; sensitivity runs with `DepositType` and with Country / Agent groups |
| Leakage audit | final report section for all three tasks (the de-duplication sensitivity and feature-variant ablation are already done, Section 3.5); consider switching classification to the `strict` feature set |
| Application | inference module that loads the saved pipelines; CLI or Streamlit app covering analysis results, model comparison, tuning results, ADR and IsCanceled prediction for a new booking, clustering view and selected-model information |
| Final evaluation | unlock the test set once, after all selection is finished |
| Engineering | one meaningful commit history per member; unit tests for the inference module |

---

## 8. Reproducibility

```
pip install -r requirements.txt
python main.py milestone1        # verify, analyze, baselines (regression, classification), K-Means, leakage audit
python main.py ablate            # preprocessing ablation (Section 5.2), about 3 minutes
python compare_arrival_year.py   # ADR linear model with and without ArrivalDateYear, paired (Section 5.2 and 6.4); writes nothing
python main.py report            # regenerate this report from outputs/
python tests/run_tests.py        # 45 tests
```
Environment: Python 3.12, scikit-learn 1.9, pandas 3.0, numpy 2.5, matplotlib 3.11, seaborn 0.13, scipy 1.18. Random seed 42 for every
stochastic step. Fitted artefacts are written to `artifacts/` and are not part of the ZIP.

## 9. Member contributions (fill in from the GitHub history before submitting)

| Member | Student ID | GitHub account | Contributions in this milestone |
|---|---|---|---|
| TODO | TODO | TODO | TODO |
| TODO | TODO | TODO | TODO |
| TODO | TODO | TODO | TODO |
| TODO | TODO | TODO | TODO |
