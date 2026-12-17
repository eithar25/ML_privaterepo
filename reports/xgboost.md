## XGBoost Regressor — Baseline and Hyperparameter Tuning

### 1. Objective

The objective of this experiment is to predict the Average
Daily Rate (ADR) of hotel bookings using XGBoost Regression.

XGBoost is a gradient boosting algorithm that builds decision
trees sequentially, with each new tree contributing to the
correction of previous prediction errors.

### 2. Features and Preprocessing

The model used 18 input features available at the defined
booking-time prediction point.

These consisted of nine numerical features and nine
categorical features.

The preprocessing pipeline included:

- Median imputation for numerical missing values.
- One-hot encoding for categorical features.
- Grouping of infrequent categorical levels.
- Exclusion of leakage-prone features.

Feature scaling was unnecessary because tree-based models
make decisions using feature split thresholds.

After preprocessing, the training data contained 152
encoded features.

The preprocessing pipeline was fitted independently within
each cross-validation fold to prevent data leakage.

### 3. Data Splitting

A chronological splitting strategy was used to preserve
the temporal structure of hotel bookings.

| Dataset | Number of Bookings |
|---|---:|
| Training | 32,806 |
| Validation | 8,707 |
| Test | 11,266 |

Four-fold TimeSeriesSplit cross-validation was performed
within the training set.

The test set was excluded from hyperparameter selection.

### 4. Baseline Configuration

The baseline XGBoost Regressor used the following settings:

| Parameter | Value |
|---|---|
| Objective | reg:squarederror |
| Tree Method | hist |
| Random State | 42 |
| n_jobs | 2 |

The remaining hyperparameters used the library defaults.

### 5. Hyperparameter Optimization

GridSearchCV was used to systematically evaluate different
combinations of tree depth and number of estimators.

| Hyperparameter | Search Space |
|---|---|
| max_depth | 3, 6 |
| n_estimators | 100, 300 |

Four configurations were evaluated using four-fold
chronological cross-validation, resulting in 16 training
fits during the search, followed by a final refit.

Mean Absolute Error (MAE) was selected as the optimization
metric because it represents the average absolute prediction
error in the original price units.

The scoring parameter was set to neg_mean_absolute_error
because GridSearchCV maximizes its scoring function.

### 6. Cross-Validation Results

| Max Depth | Estimators | Mean Train MAE | Mean CV MAE | Std CV MAE | Rank |
|---:|---:|---:|---:|---:|---:|
| 3 | 100 | 11.405 | 19.636 | 5.508 | 1 |
| 3 | 300 | 9.770 | 20.098 | 5.837 | 2 |
| 6 | 100 | 7.959 | 20.153 | 5.802 | 3 |
| 6 | 300 | 5.440 | 20.825 | 5.759 | 4 |

The best configuration was:

- max_depth = 3
- n_estimators = 100
- Mean CV MAE = 19.636

Increasing the tree depth and number of estimators reduced
training error but increased cross-validation error.

This pattern is consistent with overfitting, as the more
complex configurations fitted the training data more closely
while performing worse on subsequent validation folds.

### 7. Baseline vs Tuned Validation Results

| Metric | Baseline | Tuned |
|---|---:|---:|
| MAE | 15.464 | 14.428 |
| MSE | 459.094 | 416.691 |
| RMSE | 21.426 | 20.413 |
| R² | 0.672 | 0.702 |

Hyperparameter tuning improved all four validation metrics.

The validation MAE decreased by approximately 6.7% relative
to the baseline.

The R² score increased from 0.672 to 0.702, indicating
improved predictive performance on the validation set.

### 8. Model Saving and Inference

The best fitted pipeline was saved using joblib to support
inference on new hotel bookings without retraining.

The saved pipeline contains the fitted preprocessing
transformations and the selected XGBoost Regressor.

Saved artifact:

    artifacts/regression_xgboost_regressor_tuned.joblib

The artifact can be regenerated using the following command:

    python main.py tune --task regression --model xgboost_regressor

### 9. Limitations and Conclusion

The tuned XGBoost Regressor achieved better validation
performance than the baseline.

The results suggest that controlling model complexity
improved generalization across the evaluated periods.

The variation in cross-validation scores also indicates
that prediction performance may differ across booking
periods.

The search space was limited to tree depth and the number
of estimators. Additional hyperparameters, such as learning
rate, subsampling and regularization, could be investigated
in future experiments.

### 10. Supporting Results

- [Baseline regression results](../outputs/tables/models/regression/baseline_regression_results.csv)
- [Hyperparameter tuning trials](../outputs/tables/models/regression/xgboost_tuning_trials.csv)
- [Tuned validation results](../outputs/tables/models/regression/xgboost_tuned_results.csv)