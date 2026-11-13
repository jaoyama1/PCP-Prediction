"""Multi-label classification metrics for PCP-Prediction evaluation.

Computes per-target and aggregated AUROC, PR-AUC (Average Precision),
F1, Precision, and Recall across all 5 forebrain projection targets.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

# Default threshold for converting predicted probabilities to binary predictions
DEFAULT_THRESHOLD = 0.5


@dataclass
class TargetMetrics:
    """Metrics for a single projection target.

    Parameters
    ----------
    target : str
        Name of the projection target (e.g., 'AI', 'DMS').
    n_positive : int
        Number of positive cells in this evaluation split.
    n_total : int
        Total number of cells in this evaluation split.
    auroc : float
        Area Under the Receiver Operating Characteristic Curve.
    pr_auc : float
        Area Under the Precision-Recall Curve (Average Precision).
    f1 : float
        F1 Score (harmonic mean of Precision and Recall) at ``threshold``.
    precision : float
        Precision at ``threshold``.
    recall : float
        Recall at ``threshold``.
    balanced_accuracy : float
        Balanced accuracy (mean of sensitivity and specificity) at ``threshold``.
    threshold : float
        Decision threshold used for binary predictions.
    """

    target: str
    n_positive: int
    n_total: int
    auroc: float
    pr_auc: float
    f1: float
    precision: float
    recall: float
    balanced_accuracy: float
    threshold: float = DEFAULT_THRESHOLD

    def to_dict(self) -> dict[str, object]:
        """Serialize to a flat dictionary for DataFrame construction."""
        return {
            "target": self.target,
            "n_positive": self.n_positive,
            "n_total": self.n_total,
            "prevalence": self.n_positive / max(self.n_total, 1),
            "auroc": self.auroc,
            "pr_auc": self.pr_auc,
            "f1": self.f1,
            "precision": self.precision,
            "recall": self.recall,
            "balanced_accuracy": self.balanced_accuracy,
            "threshold": self.threshold,
        }


@dataclass
class MultiLabelMetrics:
    """Aggregated multi-label evaluation metrics across all projection targets.

    Parameters
    ----------
    per_target : list[TargetMetrics]
        Per-target metric objects.
    macro_auroc : float
        Unweighted mean AUROC across all targets.
    macro_pr_auc : float
        Unweighted mean PR-AUC across all targets.
    macro_f1 : float
        Unweighted mean F1 across all targets.
    micro_auroc : float
        AUROC computed on all targets jointly (global pooled).
    micro_pr_auc : float
        PR-AUC computed on all targets jointly (global pooled).
    micro_f1 : float
        F1 computed by pooling all TP/FP/FN across targets.
    """

    per_target: list[TargetMetrics] = field(default_factory=list)
    macro_auroc: float = float("nan")
    macro_pr_auc: float = float("nan")
    macro_f1: float = float("nan")
    micro_auroc: float = float("nan")
    micro_pr_auc: float = float("nan")
    micro_f1: float = float("nan")

    def to_dataframe(self) -> pd.DataFrame:
        """Return per-target metrics as a pandas DataFrame."""
        rows = [t.to_dict() for t in self.per_target]
        # Append aggregate rows
        rows.append(
            {
                "target": "macro_avg",
                "n_positive": sum(t.n_positive for t in self.per_target),
                "n_total": self.per_target[0].n_total if self.per_target else 0,
                "prevalence": float("nan"),
                "auroc": self.macro_auroc,
                "pr_auc": self.macro_pr_auc,
                "f1": self.macro_f1,
                "precision": float("nan"),
                "recall": float("nan"),
                "balanced_accuracy": float("nan"),
                "threshold": DEFAULT_THRESHOLD,
            }
        )
        rows.append(
            {
                "target": "micro_avg",
                "n_positive": sum(t.n_positive for t in self.per_target),
                "n_total": self.per_target[0].n_total if self.per_target else 0,
                "prevalence": float("nan"),
                "auroc": self.micro_auroc,
                "pr_auc": self.micro_pr_auc,
                "f1": self.micro_f1,
                "precision": float("nan"),
                "recall": float("nan"),
                "balanced_accuracy": float("nan"),
                "threshold": DEFAULT_THRESHOLD,
            }
        )
        return pd.DataFrame(rows)

    def summary_string(self) -> str:
        """Return a compact human-readable summary of key metrics."""
        lines = ["Multi-Label Metrics Summary", "=" * 50]
        for t in self.per_target:
            lines.append(
                f"  {t.target:<6} | AUROC: {t.auroc:.3f}  PR-AUC: {t.pr_auc:.3f}"
                f"  F1: {t.f1:.3f}  (n_pos={t.n_positive}/{t.n_total})"
            )
        lines.append("-" * 50)
        lines.append(
            f"  MACRO  | AUROC: {self.macro_auroc:.3f}  PR-AUC: {self.macro_pr_auc:.3f}"
            f"  F1: {self.macro_f1:.3f}"
        )
        lines.append(
            f"  MICRO  | AUROC: {self.micro_auroc:.3f}  PR-AUC: {self.micro_pr_auc:.3f}"
            f"  F1: {self.micro_f1:.3f}"
        )
        return "\n".join(lines)


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    target_names: list[str],
    threshold: float = DEFAULT_THRESHOLD,
) -> MultiLabelMetrics:
    """Compute per-target and aggregated metrics for multi-label predictions.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth matrix of shape (n_cells, n_targets).
    y_pred_proba : np.ndarray
        Predicted probability matrix of shape (n_cells, n_targets).
        Each column is the estimated probability of a positive label for that target.
    target_names : list[str]
        Names of each target corresponding to columns of ``y_true`` and ``y_pred_proba``.
    threshold : float, default=0.5
        Decision threshold applied to ``y_pred_proba`` to generate binary predictions.

    Returns
    -------
    MultiLabelMetrics
        Fully populated metrics object including per-target and aggregate metrics.
    """
    n_cells, n_targets = y_true.shape
    if y_pred_proba.shape != y_true.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred_proba {y_pred_proba.shape}"
        )
    if len(target_names) != n_targets:
        raise ValueError(f"target_names length {len(target_names)} != n_targets {n_targets}")

    y_pred_binary = (y_pred_proba >= threshold).astype(int)
    per_target_metrics: list[TargetMetrics] = []

    for i, target in enumerate(target_names):
        y_t = y_true[:, i]
        y_p = y_pred_proba[:, i]
        y_b = y_pred_binary[:, i]

        n_positive = int(y_t.sum())
        n_total = len(y_t)

        # --- AUROC ---
        if n_positive == 0 or n_positive == n_total:
            logger.warning(
                "Target '%s': only one class in y_true (%d positives / %d total). "
                "AUROC is undefined — returning NaN.",
                target,
                n_positive,
                n_total,
            )
            auroc = float("nan")
        else:
            auroc = float(roc_auc_score(y_t, y_p))

        # --- PR-AUC (Average Precision) ---
        if n_positive == 0:
            logger.warning("Target '%s': zero positives — PR-AUC undefined, returning NaN.", target)
            pr_auc = float("nan")
        else:
            pr_auc = float(average_precision_score(y_t, y_p))

        # --- Thresholded metrics ---
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f1 = float(f1_score(y_t, y_b, zero_division=0))
            precision = float(precision_score(y_t, y_b, zero_division=0))
            recall = float(recall_score(y_t, y_b, zero_division=0))
            bal_acc = float(balanced_accuracy_score(y_t, y_b))

        per_target_metrics.append(
            TargetMetrics(
                target=target,
                n_positive=n_positive,
                n_total=n_total,
                auroc=auroc,
                pr_auc=pr_auc,
                f1=f1,
                precision=precision,
                recall=recall,
                balanced_accuracy=bal_acc,
                threshold=threshold,
            )
        )

    # --- Macro averages (ignore NaN targets in mean) ---
    valid_aurocs = [t.auroc for t in per_target_metrics if not np.isnan(t.auroc)]
    valid_pr_aucs = [t.pr_auc for t in per_target_metrics if not np.isnan(t.pr_auc)]
    valid_f1s = [t.f1 for t in per_target_metrics if not np.isnan(t.f1)]

    macro_auroc = float(np.mean(valid_aurocs)) if valid_aurocs else float("nan")
    macro_pr_auc = float(np.mean(valid_pr_aucs)) if valid_pr_aucs else float("nan")
    macro_f1 = float(np.mean(valid_f1s)) if valid_f1s else float("nan")

    # --- Micro averages (pool all columns) ---
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            micro_auroc = float(roc_auc_score(y_true, y_pred_proba, average="micro"))
        except ValueError:
            micro_auroc = float("nan")

        try:
            micro_pr_auc = float(average_precision_score(y_true, y_pred_proba, average="micro"))
        except ValueError:
            micro_pr_auc = float("nan")

        micro_f1 = float(f1_score(y_true, y_pred_binary, average="micro", zero_division=0))

    return MultiLabelMetrics(
        per_target=per_target_metrics,
        macro_auroc=macro_auroc,
        macro_pr_auc=macro_pr_auc,
        macro_f1=macro_f1,
        micro_auroc=micro_auroc,
        micro_pr_auc=micro_pr_auc,
        micro_f1=micro_f1,
    )
