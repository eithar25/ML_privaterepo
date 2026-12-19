"""Multilayer Perceptron helpers shared by the baseline, the Optuna search and the final model.

`params_to_mlp_kwargs` turns the *searched* parameters (n_layers, first_units, shrink, ...) into the keyword
arguments of scikit-learn's MLPClassifier, so the search, the refit and the saved artifact all build the network
in exactly one place.

`SeedAveragedMLP` trains `n_seeds` identical networks that differ only in their random seed (initial weights,
batch order) and averages their probabilities. An MLP's result depends on its seed; averaging removes that
variance without touching the bias. With n_seeds=1 it is a plain MLPClassifier.
"""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier


def hidden_layers(n_layers, first_units, shrink):
    """Architecture from 3 numbers: width of layer 0, and a shrink factor applied per extra layer (1.0 = constant width)."""
    return tuple(max(16, int(round(first_units * (shrink ** i)))) for i in range(int(n_layers)))


def params_to_mlp_kwargs(p, max_iter=300):
    """Searched parameters (dict) -> MLPClassifier keyword arguments (everything except random_state)."""
    return dict(
        hidden_layer_sizes=hidden_layers(p["n_layers"], p["first_units"], p["shrink"]),
        activation=p["activation"], alpha=float(p["alpha"]),
        learning_rate_init=float(p["learning_rate_init"]), batch_size=int(p["batch_size"]),
        early_stopping=bool(p["early_stopping"]), n_iter_no_change=int(p["n_iter_no_change"]),
        max_iter=int(max_iter),
    )


class SeedAveragedMLP(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden_layer_sizes=(100,), activation="relu", alpha=1e-4, learning_rate_init=1e-3,
                 batch_size=256, early_stopping=True, n_iter_no_change=10, max_iter=300, n_seeds=1, random_state=42):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.batch_size = batch_size
        self.early_stopping = early_stopping
        self.n_iter_no_change = n_iter_no_change
        self.max_iter = max_iter
        self.n_seeds = n_seeds
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.estimators_ = []
        for k in range(self.n_seeds):
            m = MLPClassifier(
                hidden_layer_sizes=self.hidden_layer_sizes, activation=self.activation, solver="adam",
                alpha=self.alpha, learning_rate_init=self.learning_rate_init, batch_size=self.batch_size,
                early_stopping=self.early_stopping, n_iter_no_change=self.n_iter_no_change,
                max_iter=self.max_iter, random_state=self.random_state + k)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                m.fit(X, y)
            self.estimators_.append(m)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def decision_function(self, X):
        # sklearn's roc_auc / average_precision scorers take decision_function when it exists; without this they
        # hand predict_proba's 2-column output straight to roc_auc_score and every CV score comes back NaN.
        proba = self.predict_proba(X)
        return proba[:, 1] if getattr(proba, "ndim", 1) == 2 else proba

    @property
    def n_iter_(self):
        return [m.n_iter_ for m in self.estimators_]


# ----------------------------------------------------------------------------------------------- baseline entry
# Registered in src/classification/models.py the same way svm.py and decision_tree.py are, so the baseline row of
# the report comes from the ordinary runner (single seed = a plain MLPClassifier, nothing tuned).
CATALOG = {
    "mlp": (
        lambda s: SeedAveragedMLP(n_seeds=1, random_state=s),
        True,
        "Multilayer perceptron (one hidden layer of 100, relu, Adam, early stopping on the internal hold-out), "
        "single seed, scaled inputs; the tuned and seed-averaged versions are in src/tuning/mlp_tuning.py",
    ),
}
