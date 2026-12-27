"""Baseline Naive Bayes classifier for multi-label projection prediction.

Implements Binary Relevance with Gaussian Naive Bayes:
one independent GaussianNB estimator is trained per projection target,
replicating the classification approach described in Xu et al. (eLife 2024).
"""

from __future__ import annotations

import logging

import numpy as np
from sklearn.naive_bayes import GaussianNB

logger = logging.getLogger(__name__)


class MultiLabelGaussianNB:
    """Binary Relevance wrapper around scikit-learn's GaussianNB.

    Trains one independent GaussianNB classifier per projection target,
    matching the Binary Relevance strategy from Xu et al. (eLife 2024).

    Parameters
    ----------
    var_smoothing : float, default=1e-9
        Variance smoothing parameter added to all feature variances for numerical
        stability. Passed directly to ``sklearn.naive_bayes.GaussianNB``.
        Increase (e.g., 1e-3) if you observe degenerate predictions on highly
        sparse or zero-variance features.
    random_state : int | None, default=42
        Unused (Gaussian NB is deterministic), included for API consistency
        with other estimators in this project.

    Attributes
    ----------
    estimators_ : list[GaussianNB]
        Fitted GaussianNB estimator for each target. Only populated after
        calling ``fit()``.
    target_names_ : list[str]
        Names of projection targets corresponding to each estimator.
    n_targets_ : int
        Number of projection targets (columns of y).
    classes_ : list[np.ndarray]
        Class arrays for each target, e.g. ``[array([0, 1]), ...]``.
    """

    def __init__(
        self,
        var_smoothing: float = 1e-9,
        random_state: int | None = 42,
    ) -> None:
        self.var_smoothing = var_smoothing
        self.random_state = random_state

        # Populated by fit()
        self.estimators_: list[GaussianNB] = []
        self.target_names_: list[str] = []
        self.n_targets_: int = 0
        self.classes_: list[np.ndarray] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        target_names: list[str] | None = None,
    ) -> MultiLabelGaussianNB:
        """Fit one GaussianNB per projection target.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_cells, n_features).
        y : np.ndarray
            Binary multi-label target matrix of shape (n_cells, n_targets).
        target_names : list[str] | None, default=None
            Names of each target corresponding to columns of ``y``.
            If None, defaults to ``['T0', 'T1', ..., 'Tk']``.

        Returns
        -------
        self : MultiLabelGaussianNB
            Fitted estimator.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}.")
        if y.ndim != 2:
            raise ValueError(f"y must be 2-D (n_cells, n_targets), got shape {y.shape}.")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must have the same number of rows: {X.shape[0]} vs {y.shape[0]}."
            )

        self.n_targets_ = y.shape[1]
        self.target_names_ = (
            list(target_names)
            if target_names is not None
            else [f"T{i}" for i in range(self.n_targets_)]
        )
        if len(self.target_names_) != self.n_targets_:
            raise ValueError(
                f"target_names length {len(self.target_names_)} != n_targets {self.n_targets_}"
            )

        self.estimators_ = []
        self.classes_ = []

        for i, name in enumerate(self.target_names_):
            y_i = y[:, i]
            n_pos = int(y_i.sum())
            n_neg = int((y_i == 0).sum())

            if n_pos == 0:
                logger.warning(
                    "Target '%s': zero positive examples in training set. "
                    "GaussianNB will predict all-negative for this target.",
                    name,
                )
            if n_neg == 0:
                logger.warning(
                    "Target '%s': zero negative examples in training set. "
                    "GaussianNB will predict all-positive for this target.",
                    name,
                )

            clf = GaussianNB(var_smoothing=self.var_smoothing)
            clf.fit(X, y_i)

            self.estimators_.append(clf)
            self.classes_.append(clf.classes_)
            logger.debug(
                "Fit GaussianNB for target '%s': %d pos, %d neg, %d features.",
                name,
                n_pos,
                n_neg,
                X.shape[1],
            )

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for each target.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_cells, n_features).

        Returns
        -------
        proba : np.ndarray
            Probability matrix of shape (n_cells, n_targets).
            Each entry is the estimated P(label=1 | X) for that target.
        """
        self._check_is_fitted()
        X = np.asarray(X, dtype=np.float64)
        n_cells = X.shape[0]
        proba = np.zeros((n_cells, self.n_targets_), dtype=np.float64)

        for i, (clf, classes) in enumerate(zip(self.estimators_, self.classes_, strict=True)):
            raw = clf.predict_proba(X)
            # Find the column index corresponding to class label 1
            if 1 in classes:
                pos_col = int(np.where(classes == 1)[0][0])
                proba[:, i] = raw[:, pos_col]
            else:
                # Only class 0 seen in training — predict 0 probability for positive
                proba[:, i] = 0.0

        return proba

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels for each target.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix of shape (n_cells, n_features).
        threshold : float, default=0.5
            Decision boundary applied to predicted probabilities.

        Returns
        -------
        y_pred : np.ndarray
            Binary prediction matrix of shape (n_cells, n_targets).
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

    def _check_is_fitted(self) -> None:
        """Raise RuntimeError if the model has not been fitted yet."""
        if not self.estimators_:
            raise RuntimeError(
                "MultiLabelGaussianNB is not fitted. Call fit() before predict_proba()."
            )
