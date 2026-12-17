## Logistic Regression — Baseline and Hyperparameter Tuning

### 1. Objective

The objective of this experiment is to predict whether
a hotel booking will be canceled using Logistic Regression.

Logistic Regression is a supervised binary classification
algorithm that estimates the probability of an observation
belonging to a particular class using the sigmoid function.

The target variable is IsCanceled:

- 0: Not Canceled
- 1: Canceled

### 2. Features and Preprocessing

The model used 20 input features available at the defined
booking-time prediction point.

These consisted of 11 numerical features and 9 categorical
features.

The preprocessing pipeline included:

- Median imputation for numerical missing values.
- Winsorization of selected numerical features.
- Logarithmic transformation of selected skewed features.
- Standardization using StandardScaler.
- One-hot encoding of categorical features.
- Grouping of infrequent categorical levels.
- Exclusion of leakage-prone features.

After preprocessing, the training data contained 154
encoded features.

Standardization was particularly important because
Logistic Regression uses regularization, which is sensitive
to differences in feature scales.

All fitted preprocessing transformations were learned
independently within each cross-validation training fold
to prevent data leakage.

### 3. Data Splitting

A chronological splitting strategy was used to preserve
the temporal structure of hotel bookings.

| Dataset | Number of Bookings |
|---|---:|
| Training | 33,028 |
| Validation | 8,726 |
| Test | 11,288 |

Four-fold TimeSeriesSplit cross-validation was performed
within the training set.

The test set was excluded from hyperparameter selection.

### 4. Baseline Configuration

The baseline Logistic Regression model used the following
configuration:

| Parameter | Value |
|---|---|
| C | 1.0 |
| Regularization | L2 |
| Class Weight | None |
| Maximum Iterations | 2000 |
| Random State | 42 |
| Classification Threshold | 0.5 |

The classification threshold was fixed at 0.5 throughout
the experiments.

A booking was classified as canceled when its predicted
cancellation probability was greater than or equal to 0.5.

### 5. Hyperparameter Optimization

GridSearchCV was used to systematically evaluate the
following hyperparameters:

| Hyperparameter | Search Space |
|---|---|
| C | 0.01, 0.1, 1, 10 |
| class_weight | None, balanced |

The parameter C controls the inverse strength of
regularization. Smaller values impose stronger regularization,
while larger values allow greater flexibility.

The balanced class-weight option adjusts the contribution
of each class to the training loss according to its frequency.

Eight configurations were evaluated using four-fold
chronological cross-validation, resulting in 32 training
fits followed by a final refit.

ROC-AUC was selected as the optimization metric because
it evaluates the model's ability to distinguish canceled
from non-canceled bookings across decision thresholds.

The classification decision threshold remained fixed at
0.5 for validation predictions.

### 6. Best Hyperparameters

| Parameter | Selected Value |
|---|---|
| C | 1.0 |
| Class Weight | None |
| Mean CV ROC-AUC | 0.7231 |
| Classification Threshold | 0.5 |

The grid search selected the same hyperparameter
configuration as the baseline model.

### 7. Baseline vs Tuned Validation Results

| Metric | Baseline | Tuned |
|---|---:|---:|
| Accuracy | 0.7330 | 0.7330 |
| Precision | 0.6474 | 0.6474 |
| Recall | 0.4075 | 0.4075 |
| F1-Score | 0.5002 | 0.5002 |
| ROC-AUC | 0.7936 | 0.7936 |
| PR-AUC (Average Precision) | 0.6133 | 0.6133 |

Both configurations produced identical validation results
because the optimization process selected the original
baseline hyperparameters.

This indicates that none of the alternative configurations
achieved a higher mean cross-validation ROC-AUC within
the evaluated search space.

### 8. Confusion Matrix

| Actual / Predicted | Not Canceled | Canceled |
|---|---:|---:|
| Not Canceled | 5,230 | 635 |
| Canceled | 1,695 | 1,166 |

The validation results contained:

- True Negatives: 5,230
- False Positives: 635
- False Negatives: 1,695
- True Positives: 1,166

The model correctly classified 6,396 out of 8,726 bookings.

It correctly identified 1,166 out of 2,861 actual
cancellations, corresponding to a recall of approximately
40.75%.

The relatively high number of false negatives indicates
that detecting canceled bookings remains a limitation
of the model at the fixed classification threshold.

### 9. Dimensionality Reduction Comparison

Logistic Regression was also evaluated as part of the
project's dimensionality reduction experiments.

| Representation | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Original | 0.7330 | 0.6474 | 0.4075 | 0.5002 | 0.7936 |
| PCA (38) | 0.7197 | 0.6364 | 0.3383 | 0.4418 | 0.7842 |
| PCA (75) | 0.7344 | 0.6475 | 0.4166 | 0.5070 | 0.7947 |
| LDA (1) | 0.7275 | 0.6418 | 0.3820 | 0.4790 | 0.7912 |

PCA with 75 components retained approximately 99.01%
of the variance and achieved a small improvement in
several validation metrics.

PCA with 38 components achieved lower predictive
performance despite retaining approximately 95.11%
of the variance.

LDA produced one discriminant component because the
classification task contains two classes.

These results demonstrate that retaining a substantial
proportion of feature variance does not necessarily
guarantee improved classification performance.

### 10. Model Saving and Inference

The best fitted pipeline was saved using joblib to support
inference on new hotel bookings without retraining.

The saved pipeline contains the fitted preprocessing
transformations and the selected Logistic Regression model.

Saved artifact:

    artifacts/classification_logistic_regression_tuned.joblib

The artifact can be regenerated using the following command:

    python main.py tune --task classification --model logistic_regression

### 11. Limitations and Conclusion

Logistic Regression provided an interpretable probabilistic
classification model with a validation accuracy of 73.30%
and a ROC-AUC of approximately 0.794.

Hyperparameter optimization confirmed that the baseline
configuration achieved the highest mean cross-validation
ROC-AUC among the evaluated configurations.

However, the model demonstrated limited recall for
canceled bookings at the fixed classification threshold.

The linear relationship assumed between the input features
and the log-odds of cancellation may limit the model's
ability to capture complex nonlinear relationships.

### 12. Supporting Results

- [Baseline classification results](../outputs/tables/models/classification/baseline_classification_results.csv)
- [Tuning trials](../outputs/tables/models/classification/logistic_regression_tuning_trials.csv)
- [Tuned validation results](../outputs/tables/models/classification/logistic_regression_tuned_results.csv)
- [Confusion matrix](../outputs/tables/models/classification/confusion_matrix_val_logistic_regression_tuned.csv)
- [Dimensionality reduction comparison](../outputs/tables/dimensionality_reduction/dimred_comparison_classification.csv)