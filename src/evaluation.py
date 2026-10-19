"""Binary evaluation and group-aware validation shared by training methods.

Threshold selection uses balanced accuracy; ties keep the lowest observed score.
Ranking metrics require both classes. Invalid scores are excluded as in the
original implementation, and undefined ratios remain NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict


def _summarize_predictions(y_valid, score_valid, pred, classification_threshold):
    """Compute confusion counts and ranking metrics on already filtered rows."""
    tn, fp, fn, tp = confusion_matrix(y_valid, pred, labels=[0, 1]).ravel()
    sensitivity = _safe_divide(tp, tp + fn)
    specificity = _safe_divide(tn, tn + fp)
    precision = _safe_divide(tp, tp + fp)
    f1 = _safe_divide(2 * precision * sensitivity, precision + sensitivity) if np.isfinite(precision) and np.isfinite(sensitivity) else np.nan
    if len(np.unique(y_valid)) < 2:
        roc_auc = np.nan
        pr_auc = np.nan
        balanced = np.nan
    else:
        roc_auc = float(roc_auc_score(y_valid, score_valid))
        pr_auc = float(average_precision_score(y_valid, score_valid))
        balanced = float(balanced_accuracy_score(y_valid, pred))

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": float(accuracy_score(y_valid, pred)),
        "balanced_accuracy": balanced,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "classification_threshold": float(classification_threshold),
    }


def _safe_divide(numerator: float, denominator: float) -> float:
    """Return a ratio or NaN when the denominator is zero."""
    return float(numerator / denominator) if denominator else np.nan


def _classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    classification_threshold: float = 0.5,
) -> dict:
    """Threshold finite scores, then compute binary confusion and ranking metrics."""
    valid = np.isfinite(scores)
    y_valid = y_true[valid]
    score_valid = scores[valid]
    if len(y_valid) == 0:
        return {
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "sensitivity": np.nan,
            "specificity": np.nan,
            "precision": np.nan,
            "f1": np.nan,
            "confusion_matrix": [[0, 0], [0, 0]],
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
            "classification_threshold": float(classification_threshold),
        }

    pred = (score_valid >= classification_threshold).astype(int)
    return _summarize_predictions(y_valid, score_valid, pred, classification_threshold)


def _classification_metrics_from_predictions(
    y_true: np.ndarray,
    ranking_scores: np.ndarray,
    predictions: np.ndarray,
    classification_threshold: float = 0.5,
) -> dict:
    """Evaluate supplied fold-specific decisions using finite prediction/score pairs."""
    valid = np.isfinite(ranking_scores) & np.isfinite(predictions)
    y_valid = y_true[valid]
    score_valid = ranking_scores[valid]
    pred = predictions[valid].astype(int)
    if len(y_valid) == 0:
        return _classification_metrics(y_true, ranking_scores, classification_threshold)

    return _summarize_predictions(y_valid, score_valid, pred, classification_threshold)


def _best_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
    """Scan observed scores for maximum balanced accuracy, keeping the first threshold on ties."""
    valid = np.isfinite(scores)
    y_true = y_true[valid]
    scores = scores[valid]
    if len(np.unique(y_true)) < 2 or len(scores) == 0:
        return 0.5, _classification_metrics(y_true, scores, 0.5)
    thresholds = np.unique(scores)
    best = thresholds[0]
    best_balanced = -np.inf
    for threshold in thresholds:
        pred = (scores >= threshold).astype(int)
        bal = balanced_accuracy_score(y_true, pred)
        if bal > best_balanced:
            best_balanced = bal
            best = threshold
    return float(best), _classification_metrics(y_true, scores, float(best))


def _evaluate_probabilities(y_true: np.ndarray, proba: np.ndarray) -> dict:
    """Evaluate classifier probabilities using the fixed 0.5 binary threshold."""
    return _classification_metrics(y_true, proba, 0.5)


def _score_threshold_model(
    y: np.ndarray,
    values: pd.Series,
    score_column: str,
    model_label: str,
    groups: np.ndarray | None = None,
    group_col: str = "strip_uid",
) -> dict:
    """Fit a score cutoff and, when groups exist, refit that cutoff separately in each training fold."""
    scores = pd.to_numeric(values, errors="coerce").to_numpy()
    threshold, training_metrics = _best_threshold(y, scores)
    metrics = training_metrics
    validation_method = "training_set_threshold"
    cv_thresholds: list[float] = []

    if groups is not None and len(np.unique(groups)) >= 2:
        predictions = np.full(len(y), np.nan)
        cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
        for train_idx, test_idx in cv.split(scores.reshape(-1, 1), y, groups):
            fold_threshold, _ = _best_threshold(y[train_idx], scores[train_idx])
            cv_thresholds.append(float(fold_threshold))
            test_scores = scores[test_idx]
            predictions[test_idx] = np.where(np.isfinite(test_scores), (test_scores >= fold_threshold).astype(float), np.nan)
        metrics = _classification_metrics_from_predictions(y, scores, predictions, threshold)
        validation_method = f"grouped_threshold_refit_by_{group_col}"

    return {
        "model_label": model_label,
        "score_column": score_column,
        "threshold": threshold,
        "positive_direction": "score >= threshold",
        "validation_method": validation_method,
        "cv_thresholds": cv_thresholds,
        "training_set_metrics": training_metrics,
        **metrics,
    }


def _cross_validated_proba(model, x: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, str]:
    """Obtain held-out probabilities with up to five GroupKFold splits; report failures as NaN scores plus a note."""
    n_groups = len(np.unique(groups))
    cv = GroupKFold(n_splits=min(5, n_groups))
    try:
        proba = cross_val_predict(model, x, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
        return proba, ""
    except Exception as exc:
        return np.full(len(y), np.nan), f"Grouped validation failed: {exc}"
