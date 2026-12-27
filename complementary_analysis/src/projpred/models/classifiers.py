"""Multi-label classifiers for projection prediction: Elastic-Net, XGBoost, and Cell-Type baseline."""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


class _ConstantBinaryPredictor:
    """Fallback predictor when a training fold contains only a single class."""

    def __init__(self, constant_prob: float) -> None:
        self.constant_prob = float(constant_prob)
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = np.full(len(X), self.constant_prob, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])


def _validate_inputs(
    X: np.ndarray,
    y: np.ndarray,
    target_names: list[str] | None,
    allow_object_x: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Validate shapes and target metadata for multi-label classifiers."""
    X_arr = np.asarray(X) if allow_object_x else np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y)

    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X_arr.shape}.")
    if y_arr.ndim != 2:
        raise ValueError(f"y must be 2-D (n_cells, n_targets), got shape {y_arr.shape}.")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"X and y must have the same number of rows: {X_arr.shape[0]} vs {y_arr.shape[0]}."
        )

    n_targets = y_arr.shape[1]
    names = list(target_names) if target_names is not None else [f"T{i}" for i in range(n_targets)]
    if len(names) != n_targets:
        raise ValueError(f"target_names length {len(names)} != n_targets {n_targets}")

    return X_arr, y_arr, names


class _BaseBinaryRelevanceClassifier:
    """Shared Binary Relevance scaffold for per-target multi-label classifiers."""

    def __init__(self) -> None:
        self.estimators_: list[object] = []
        self.target_names_: list[str] = []
        self.n_targets_: int = 0

    def _fit_target(self, X: np.ndarray, y_i: np.ndarray, name: str) -> object:
        raise NotImplementedError

    def _transform_X_predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        target_names: list[str] | None = None,
    ) -> _BaseBinaryRelevanceClassifier:
        """Fit one independent binary estimator per projection target."""
        allow_obj = getattr(self, "_allow_object_x", False)
        X_arr, y_arr, names = _validate_inputs(
            X, y, target_names=target_names, allow_object_x=allow_obj
        )
        X_proc = self._prepare_X_fit(X_arr)

        self.n_targets_ = y_arr.shape[1]
        self.target_names_ = names
        self.estimators_ = []

        for i, name in enumerate(self.target_names_):
            y_i = y_arr[:, i]
            n_pos = int(y_i.sum())
            n_neg = int((y_i == 0).sum())
            if n_pos == 0:
                logger.warning("Target '%s': zero positives in training fold.", name)
                self.estimators_.append(_ConstantBinaryPredictor(0.0))
            elif n_neg == 0:
                logger.warning("Target '%s': zero negatives in training fold.", name)
                self.estimators_.append(_ConstantBinaryPredictor(1.0))
            else:
                self.estimators_.append(self._fit_target(X_proc, y_i, name))

        return self

    def _prepare_X_fit(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict positive-class probabilities of shape (n_cells, n_targets)."""
        if not self.estimators_:
            raise RuntimeError(
                f"{self.__class__.__name__} is not fitted. Call fit() before predict_proba()."
            )
        X_proc = self._transform_X_predict(X)
        proba = np.zeros((X_proc.shape[0], self.n_targets_), dtype=np.float64)

        for i, clf in enumerate(self.estimators_):
            raw = clf.predict_proba(X_proc)
            classes = getattr(clf, "classes_", np.array([0, 1]))
            if 1 in classes:
                pos_col = int(np.where(classes == 1)[0][0])
                proba[:, i] = raw[:, pos_col]
            else:
                proba[:, i] = 0.0

        return proba

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels at the given probability threshold."""
        return (self.predict_proba(X) >= threshold).astype(int)


class MultiLabelElasticNet(_BaseBinaryRelevanceClassifier):
    """Binary Relevance Elastic-Net regularized logistic regression classifier.

    Standardizes gene features inside each training fold and fits an L1+L2
    regularized logistic regression model per projection target.

    Parameters
    ----------
    C : float, default=0.1
        Inverse regularization strength (smaller values specify stronger regularization).
    l1_ratio : float, default=0.5
        Elastic-Net mixing parameter in [0, 1] (0 = L2 Ridge, 1 = L1 Lasso).
    class_weight : str | dict | None, default='balanced'
        Class weighting passed to ``LogisticRegression``.
    max_iter : int, default=2000
        Maximum iterations for the SAGA solver.
    random_state : int, default=42
        Random seed for solver reproducibility.
    """

    def __init__(
        self,
        C: float = 0.1,
        l1_ratio: float = 0.5,
        class_weight: str | dict | None = "balanced",
        max_iter: int = 500,
        tol: float = 1e-3,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        self.C = C
        self.l1_ratio = l1_ratio
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _fit_target(self, X: np.ndarray, y_i: np.ndarray, name: str) -> Pipeline:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=self.C,
                        l1_ratio=self.l1_ratio,
                        solver="saga",
                        class_weight=self.class_weight,
                        max_iter=self.max_iter,
                        tol=self.tol,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        pipe.fit(X, y_i)
        return pipe


class MultiLabelXGBoost(_BaseBinaryRelevanceClassifier):
    """Binary Relevance gradient-boosted trees classifier using XGBoost.

    Parameters
    ----------
    n_estimators : int, default=200
        Number of boosting trees per target.
    max_depth : int, default=3
        Maximum tree depth. Shallow trees mitigate overfitting on modest cell counts.
    learning_rate : float, default=0.05
        Boosting step size shrinkage.
    subsample : float, default=0.8
        Row subsampling ratio per tree.
    colsample_bytree : float, default=0.8
        Feature subsampling ratio per tree.
    reg_lambda : float, default=1.0
        L2 regularization on leaf weights.
    reg_alpha : float, default=0.0
        L1 regularization on leaf weights.
    auto_scale_pos_weight : bool, default=True
        If True, sets ``scale_pos_weight = n_neg / n_pos`` per target on each training fold.
    random_state : int, default=42
        Random seed for reproducibility.
    n_jobs : int, default=-1
        Number of parallel threads for XGBoost.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        reg_alpha: float = 0.0,
        auto_scale_pos_weight: bool = True,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        super().__init__()
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.auto_scale_pos_weight = auto_scale_pos_weight
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _fit_target(self, X: np.ndarray, y_i: np.ndarray, name: str) -> xgb.XGBClassifier:
        n_pos = int(y_i.sum())
        n_neg = int((y_i == 0).sum())
        spw = (n_neg / max(n_pos, 1)) if self.auto_scale_pos_weight else 1.0
        clf = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        clf.fit(X, y_i)
        return clf


class MultiLabelCellTypeBaseline(_BaseBinaryRelevanceClassifier):
    """Biological baseline predicting projections solely from transcriptomic cell type.

    Tests how much projection predictability comes from broad cortical cell-class
    proportions (e.g., IT vs. ET/PT vs. L6 CT) rather than within-class genes.

    Parameters
    ----------
    C : float, default=10.0
        Inverse regularization strength for logistic regression on one-hot cell types.
    class_weight : str | dict | None, default=None
        Optional class weighting; None preserves empirical cell-type prevalences.
    random_state : int, default=42
        Random seed.
    """

    _allow_object_x = True

    def __init__(
        self,
        C: float = 10.0,
        class_weight: str | dict | None = None,
        random_state: int = 42,
    ) -> None:
        super().__init__()
        self.C = C
        self.class_weight = class_weight
        self.random_state = random_state
        self.encoder_: OneHotEncoder | None = None

    def _prepare_X_fit(self, X: np.ndarray) -> np.ndarray:
        if np.issubdtype(X.dtype, np.number):
            self.encoder_ = None
            return np.asarray(X, dtype=np.float64)
        self.encoder_ = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        return self.encoder_.fit_transform(X.astype(str))

    def _transform_X_predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X)
        if self.encoder_ is None:
            return np.asarray(X_arr, dtype=np.float64)
        return self.encoder_.transform(X_arr.astype(str))

    def _fit_target(self, X: np.ndarray, y_i: np.ndarray, name: str) -> LogisticRegression:
        clf = LogisticRegression(
            C=self.C,
            l1_ratio=0.0,
            solver="lbfgs",
            class_weight=self.class_weight,
            max_iter=1000,
            random_state=self.random_state,
        )
        clf.fit(X, y_i)
        return clf


class MultiLabelFeaturePipeline:
    """Optional in-fold PCA and probability calibration wrapper for multi-label models.

    Wraps any multi-label estimator implementing ``fit(X, y, target_names=...)`` and
    ``predict_proba(X)``. Both ``StandardScaler`` + ``PCA`` (if enabled) and per-target
    probability calibration (Platt ``sigmoid`` or ``isotonic`` via internal training-fold
    out-of-fold predictions) are fit strictly on training cells to prevent leakage.

    Parameters
    ----------
    base_factory : callable
        Callable returning an untrained multi-label classifier given ``**base_params``.
    base_params : dict[str, Any] | None, default=None
        Keyword arguments passed to ``base_factory``.
    n_pca_components : int | None, default=None
        If provided, fits ``StandardScaler`` (optional) and ``PCA`` strictly on training
        features and transforms inputs before fitting/predicting.
    scale_before_pca : bool, default=True
        Whether to standardize features prior to PCA.
    calibration_method : {'sigmoid', 'isotonic'} | None, default=None
        Optional per-target out-of-fold probability calibration inside ``fit()``.
    calibration_cv : int, default=3
        Number of internal folds used to fit calibrators when ``calibration_method`` is set.
    random_state : int, default=42
        Random seed for PCA and internal calibration splits.
    """

    def __init__(
        self,
        base_factory: callable,
        base_params: dict[str, Any] | None = None,
        n_pca_components: int | None = None,
        scale_before_pca: bool = True,
        calibration_method: Literal["sigmoid", "isotonic"] | None = None,
        calibration_cv: int = 3,
        random_state: int = 42,
    ) -> None:
        if calibration_method not in {None, "sigmoid", "isotonic"}:
            raise ValueError(f"Unsupported calibration_method: {calibration_method}")
        self.base_factory = base_factory
        self.base_params = dict(base_params or {})
        self.n_pca_components = n_pca_components
        self.scale_before_pca = scale_before_pca
        self.calibration_method = calibration_method
        self.calibration_cv = calibration_cv
        self.random_state = random_state

        self.scaler_: StandardScaler | None = None
        self.pca_: PCA | None = None
        self.base_estimator_: object | None = None
        self.calibrators_: list[object | None] = []
        self.target_names_: list[str] = []
        self.n_targets_: int = 0

    def _fit_transform_features(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if self.n_pca_components is None:
            self.scaler_ = None
            self.pca_ = None
            return X_arr

        if self.scale_before_pca:
            self.scaler_ = StandardScaler()
            X_scaled = self.scaler_.fit_transform(X_arr)
        else:
            self.scaler_ = None
            X_scaled = X_arr

        n_comp = min(int(self.n_pca_components), X_scaled.shape[0], X_scaled.shape[1])
        self.pca_ = PCA(n_components=n_comp, random_state=self.random_state)
        return self.pca_.fit_transform(X_scaled)

    def _transform_features(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if self.pca_ is None:
            return X_arr
        X_scaled = self.scaler_.transform(X_arr) if self.scaler_ is not None else X_arr
        return self.pca_.transform(X_scaled)

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        target_names: list[str] | None = None,
    ) -> MultiLabelFeaturePipeline:
        """Fit optional PCA, optional per-target OOF calibrators, and base estimator."""
        X_proc = self._fit_transform_features(X)
        y_arr = np.asarray(y)
        self.n_targets_ = y_arr.shape[1]
        self.target_names_ = (
            list(target_names)
            if target_names is not None
            else [f"T{i}" for i in range(self.n_targets_)]
        )
        self.calibrators_ = [None] * self.n_targets_

        if self.calibration_method is not None and len(X_proc) >= self.calibration_cv * 2:
            oof_raw = np.zeros_like(y_arr, dtype=np.float64)
            kf = KFold(n_splits=self.calibration_cv, shuffle=True, random_state=self.random_state)
            for tr_idx, val_idx in kf.split(X_proc):
                fold_clf = self.base_factory(**self.base_params)
                fold_clf.fit(X_proc[tr_idx], y_arr[tr_idx], target_names=self.target_names_)
                oof_raw[val_idx] = fold_clf.predict_proba(X_proc[val_idx])

            for j in range(self.n_targets_):
                y_j = y_arr[:, j]
                if len(np.unique(y_j)) < 2 or int(y_j.sum()) < 2:
                    continue
                if self.calibration_method == "sigmoid":
                    cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
                    cal.fit(self._to_logit(oof_raw[:, j]), y_j)
                    self.calibrators_[j] = cal
                else:
                    cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                    cal.fit(oof_raw[:, j], y_j)
                    self.calibrators_[j] = cal

        self.base_estimator_ = self.base_factory(**self.base_params)
        self.base_estimator_.fit(X_proc, y_arr, target_names=self.target_names_)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Transform features and return (optionally calibrated) probabilities."""
        if self.base_estimator_ is None:
            raise RuntimeError("MultiLabelFeaturePipeline is not fitted. Call fit() first.")
        X_proc = self._transform_features(X)
        raw_proba = self.base_estimator_.predict_proba(X_proc)
        if self.calibration_method is None:
            return raw_proba

        cal_proba = raw_proba.copy()
        for j, cal in enumerate(self.calibrators_):
            if cal is None:
                continue
            if self.calibration_method == "sigmoid":
                cal_proba[:, j] = cal.predict_proba(self._to_logit(raw_proba[:, j]))[:, 1]
            else:
                cal_proba[:, j] = cal.predict(raw_proba[:, j])
        return np.clip(cal_proba, 0.0, 1.0)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels at the given probability threshold."""
        return (self.predict_proba(X) >= threshold).astype(int)
