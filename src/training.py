from __future__ import annotations

import html
import json
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.composite_scoring import COMPOSITE_DERIVED_COLUMNS, apply_composite_score, fit_composite_score_spec
from src.mask_scoring import MASK_DIAGNOSTIC_FEATURES


MASK_REDUCED_FEATURE_COLUMNS = [
    "valid_liquid_blue_density",
    "liquid_B_ratio",
    "liquid_blue_area_fraction",
    "liquid_blue_p90",
    "log_release_retention_ratio",
    "liquid_blue_fraction",
    "area_matched_liquid_hydrogel_blue_ratio",
    "deltaE_area_matched_liquid_vs_hydrogel",
]


MASK_LOGISTIC_TOP_FEATURE_POOL = list(MASK_DIAGNOSTIC_FEATURES)


TRAINING_EXCLUDED_ROLES = {
    "Clinical Sample",
    "Exclude",
}


NON_FEATURE_COLUMNS = {
    "sample_id",
    "strip_uid",
    "date",
    "group_id",
    "set_id",
    "strip_id",
    "tube_position",
    "raw_image_path",
    "corrected_image_path",
    "crop_image_path",
    "roi_overlay_path",
    "roi_template_id",
    "ntc_mean_raw_score",
    "strong_positive_mean_raw_score",
    "role",
    "sample_name",
    "concentration_label",
    "concentration_M",
    "target_label",
    "reaction_time_min",
    "reference_used",
    "reference_roi",
    "qc_status",
    "notes",
    "score_qc_flags",
    "score_normalization",
    "tube_body_mask_used",
    "mask_feature_created_at",
    "mask_qc_flags",
    "qc_flags_json",
    "effective_liquid_area",
    "effective_pellet_area",
    "effective_liquid_area_fraction",
    "effective_pellet_area_fraction",
    "tube_body_area",
    "hydrogel_area",
    "valid_liquid_area",
    "upper_candidate_area",
    "lower_candidate_area",
    "valid_upper_area",
    "valid_lower_area",
    "final_upper_area",
    "final_lower_area",
    "upper_scoring_area",
    "lower_scoring_area",
    "hydrogel_area_fraction",
    "valid_liquid_area_fraction",
    "area_balance_scale",
    "insufficient_area_flag",
    "upper_blue_signal",
    "lower_blue_signal",
    "balanced_upper_blue_signal",
    "balanced_lower_blue_signal",
    "valid_liquid_blue_signal",
    "hydrogel_blue_signal",
    "upper_blue_density",
    "lower_blue_density",
    "balanced_upper_blue_density",
    "balanced_lower_blue_density",
    "mask_based_release_score",
    "area_balanced_release_score",
    "upper_lower_density_ratio",
    "hydrogel_centroid_x",
    "hydrogel_centroid_y",
    "hydrogel_vertical_extent",
    "hydrogel_horizontal_extent",
    "hydrogel_compactness",
    "hydrogel_perimeter",
    "hydrogel_eccentricity",
    "hydrogel_solidity",
    "mask_composite_normalization",
    *COMPOSITE_DERIVED_COLUMNS,
}


def merge_feature_score_tables(features_df: pd.DataFrame, scores_df: pd.DataFrame) -> pd.DataFrame:
    if features_df.empty:
        return pd.DataFrame()
    merge_columns = [
        "sample_id",
        "raw_score",
        "secondary_raw_score",
        "ntc_normalized_score",
        "normalized_score",
        "normalized_score_clipped",
        "score_normalization",
        "score_qc_flags",
    ]
    merge_columns = [column for column in merge_columns if column in scores_df.columns]
    if scores_df.empty or merge_columns == ["sample_id"]:
        return features_df.copy()
    return features_df.merge(scores_df[merge_columns], on="sample_id", how="left")


def labeled_training_rows(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return table
    df = table.copy()
    if "role" in df.columns:
        roles = df["role"].fillna("").astype(str).str.strip()
        df = df[~roles.isin(TRAINING_EXCLUDED_ROLES)].copy()
    if "qc_status" in df.columns:
        df = df[df["qc_status"].fillna("").astype(str).str.lower() != "exclude"]
    df["target_label"] = pd.to_numeric(df["target_label"], errors="coerce")
    return df[df["target_label"].isin([0, 1])].copy()


def candidate_feature_columns(table: pd.DataFrame, preferred_columns: list[str] | None = None) -> list[str]:
    columns = []
    source_columns = preferred_columns if preferred_columns is not None else list(table.columns)
    seen = set()
    for column in source_columns:
        if column in seen:
            continue
        seen.add(column)
        if column not in table.columns:
            continue
        if preferred_columns is None and column in NON_FEATURE_COLUMNS:
            continue
        values = pd.to_numeric(table[column], errors="coerce")
        if values.notna().any():
            columns.append(column)
    return columns


def unavailable_feature_columns(table: pd.DataFrame, preferred_columns: list[str] | None = None) -> list[str]:
    if preferred_columns is None:
        return []
    available = set(candidate_feature_columns(table, preferred_columns))
    return [column for column in preferred_columns if column not in available]


def all_candidate_feature_columns(table: pd.DataFrame) -> list[str]:
    columns = []
    for column in table.columns:
        if column in NON_FEATURE_COLUMNS:
            continue
        values = pd.to_numeric(table[column], errors="coerce")
        if values.notna().any():
            columns.append(column)
    return columns


def training_readiness(
    table: pd.DataFrame,
    group_col: str = "strip_uid",
    min_groups: int = 3,
    min_per_class: int = 3,
) -> tuple[bool, list[str]]:
    messages = []
    labeled = labeled_training_rows(table)
    if labeled.empty:
        return False, ["No labeled non-clinical controls or calibration rows found."]
    counts = labeled["target_label"].value_counts()
    for label in [0, 1]:
        if counts.get(label, 0) < min_per_class:
            messages.append(f"Need at least {min_per_class} labeled samples for class {label}.")
    if group_col not in labeled.columns:
        messages.append(f"Grouping column {group_col!r} is missing.")
    else:
        n_groups = labeled[group_col].nunique()
        if n_groups < min_groups:
            messages.append(f"Need at least {min_groups} independent {group_col} groups; found {n_groups}.")
    if not candidate_feature_columns(labeled):
        messages.append("No numeric image feature columns are available.")
    return not messages, messages


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else np.nan


def _timestamp() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _make_training_run_dir(output_dir: Path) -> tuple[Path, str]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parent = output_dir / "training_runs"
    parent.mkdir(parents=True, exist_ok=True)
    run_dir = parent / timestamp
    suffix = 1
    while run_dir.exists():
        run_dir = parent / f"{timestamp}_{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, run_dir.name


def _copy_to_active(path: str | Path, output_dir: Path) -> Path:
    source = Path(path)
    destination = output_dir / source.name
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
    return destination


def _classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    classification_threshold: float = 0.5,
) -> dict:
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


def _classification_metrics_from_predictions(
    y_true: np.ndarray,
    ranking_scores: np.ndarray,
    predictions: np.ndarray,
    classification_threshold: float = 0.5,
) -> dict:
    valid = np.isfinite(ranking_scores) & np.isfinite(predictions)
    y_valid = y_true[valid]
    score_valid = ranking_scores[valid]
    pred = predictions[valid].astype(int)
    if len(y_valid) == 0:
        return _classification_metrics(y_true, ranking_scores, classification_threshold)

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


def _best_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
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
    return _classification_metrics(y_true, proba, 0.5)


def _score_threshold_model(
    y: np.ndarray,
    values: pd.Series,
    score_column: str,
    model_label: str,
    groups: np.ndarray | None = None,
    group_col: str = "strip_uid",
) -> dict:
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


def _learned_composite_spec_from_logistic(
    logistic_model: Pipeline,
    feature_columns: list[str],
    composite_spec: dict,
) -> dict:
    learned_spec = json.loads(json.dumps(composite_spec))
    learned_spec["score_column"] = "composite_score_learned"
    learned_spec["weight_source"] = "logistic_regression"

    classifier = logistic_model.named_steps.get("classifier")
    scaler = logistic_model.named_steps.get("scaler")
    if classifier is None or not hasattr(classifier, "coef_"):
        learned_spec["weight_source"] = "equal_weight_fallback"
        return learned_spec

    coefficients = np.asarray(classifier.coef_[0], dtype=float)
    scales = np.asarray(getattr(scaler, "scale_", np.ones_like(coefficients)), dtype=float)
    scales = np.where(scales == 0, 1.0, scales)
    raw_coefficients = coefficients / scales
    coefficient_by_column = dict(zip(feature_columns, raw_coefficients))

    effects: list[float] = []
    for feature_spec in learned_spec.get("features", []):
        feature = feature_spec.get("feature", "")
        denominator = float(feature_spec.get("denominator", np.nan))
        source_column = feature
        dx_per_normalized_unit = denominator
        if feature == "inverse_bottom_retention":
            source_column = next(
                (
                    column
                    for column in ["bottom_retention_score", "secondary_raw_score"]
                    if column in coefficient_by_column
                ),
                "",
            )
            dx_per_normalized_unit = -denominator

        raw_coefficient = coefficient_by_column.get(source_column, np.nan)
        effect = raw_coefficient * dx_per_normalized_unit
        feature_spec["learned_source_column"] = source_column
        feature_spec["learned_logistic_effect"] = float(effect) if np.isfinite(effect) else np.nan
        effects.append(float(effect) if np.isfinite(effect) else np.nan)

    positive_strengths = [max(0.0, effect) if np.isfinite(effect) else 0.0 for effect in effects]
    total_strength = sum(positive_strengths)
    if total_strength <= 0:
        positive_strengths = [abs(effect) if np.isfinite(effect) else 0.0 for effect in effects]
        total_strength = sum(positive_strengths)
        learned_spec["weight_source"] = "logistic_regression_absolute_fallback" if total_strength > 0 else "equal_weight_fallback"

    if total_strength > 0:
        for feature_spec, strength in zip(learned_spec.get("features", []), positive_strengths):
            feature_spec["weight"] = float(strength / total_strength)

    return learned_spec


def _cross_validated_proba(model, x: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, str]:
    n_groups = len(np.unique(groups))
    cv = GroupKFold(n_splits=min(5, n_groups))
    try:
        proba = cross_val_predict(model, x, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
        return proba, ""
    except Exception as exc:
        return np.full(len(y), np.nan), f"Grouped validation failed: {exc}"


def _save_training_plots(y: np.ndarray, best_proba: np.ndarray, output_dir: Path) -> dict:
    paths: dict[str, str] = {}
    valid = np.isfinite(best_proba)
    if valid.sum() == 0 or len(np.unique(y[valid])) < 2:
        return paths

    fpr, tpr, _ = roc_curve(y[valid], best_proba[valid])
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    RocCurveDisplay(fpr=fpr, tpr=tpr).plot(ax=ax)
    ax.set_title("Grouped Validation ROC")
    fig.tight_layout()
    path = output_dir / "roc_curve.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths["roc_curve"] = str(path)

    precision, recall, _ = precision_recall_curve(y[valid], best_proba[valid])
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    PrecisionRecallDisplay(precision=precision, recall=recall).plot(ax=ax)
    ax.set_title("Grouped Validation PR Curve")
    fig.tight_layout()
    path = output_dir / "pr_curve.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths["pr_curve"] = str(path)

    cm = confusion_matrix(y[valid], (best_proba[valid] >= 0.5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"]).plot(ax=ax, colorbar=False)
    ax.set_title("Confusion Matrix at 0.5")
    fig.tight_layout()
    path = output_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths["confusion_matrix"] = str(path)
    return paths


def _save_feature_importance(model, feature_columns: list[str], output_dir: Path) -> dict:
    if not hasattr(model, "feature_importances_"):
        return {}
    importance = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    csv_path = output_dir / "feature_importance.csv"
    importance.to_csv(csv_path, index=False)

    top = importance.head(25).sort_values("importance", ascending=True)
    fig_height = max(4.5, min(10, 0.35 * len(top) + 1.8))
    fig, ax = plt.subplots(figsize=(8.2, fig_height))
    ax.barh(top["feature"], top["importance"], color="#2878b5")
    ax.set_xlabel("Random forest feature importance")
    ax.set_title("Top Random Forest Feature Importances")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    png_path = output_dir / "feature_importance.png"
    fig.savefig(png_path, dpi=180)
    plt.close(fig)
    return {"feature_importance_csv": str(csv_path), "feature_importance_png": str(png_path)}


def _save_composite_score_table(df: pd.DataFrame, output_dir: Path) -> tuple[Path, pd.DataFrame]:
    preferred_columns = [
        "sample_id",
        "date",
        "set_id",
        "strip_id",
        "tube_position",
        "role",
        "sample_name",
        "target_label",
        "concentration_label",
        "concentration_M",
        "blue_release_score",
        "bottom_retention_score",
        "inverse_bottom_retention",
        "blue_centroid_height",
        "blue_area_fraction",
        "ntc_normalized_score",
        "normalized_score",
        "liquid_B_ratio",
        "valid_liquid_blue_density",
        "liquid_blue_area_fraction",
        "liquid_deltaE_vs_NTC",
        "liquid_blue_p50",
        "liquid_blue_p75",
        "liquid_blue_p90",
        "hydrogel_blue_density",
        "release_retention_ratio",
        "log_release_retention_ratio",
        "liquid_blue_fraction",
        "area_matched_liquid_blue_density",
        "area_matched_liquid_hydrogel_blue_ratio",
        "area_matched_liquid_B_ratio",
        "hydrogel_B_ratio",
        "area_matched_liquid_minus_hydrogel_B_ratio",
        "deltaE_area_matched_liquid_vs_hydrogel",
        "liquid_only_composite_score",
        "hydrogel_referenced_release_score",
        "combined_liquid_release_score",
        "composite_score",
        "composite_score_learned",
        "qc_status",
    ]
    columns = [column for column in preferred_columns if column in df.columns]
    table = df[columns].copy()
    path = output_dir / "composite_scores.csv"
    table.to_csv(path, index=False)
    return path, table


def _save_logistic_explanation(
    logistic_model: Pipeline,
    feature_columns: list[str],
    output_dir: Path,
) -> tuple[dict[str, str], pd.DataFrame]:
    table = _logistic_coefficients_table(logistic_model, feature_columns)
    if table.empty:
        return {}, pd.DataFrame()

    csv_path = output_dir / "logistic_regression_coefficients.csv"
    table.to_csv(csv_path, index=False)

    top = table.head(25).sort_values("standardized_coefficient", ascending=True)
    fig_height = max(4.5, min(10, 0.35 * len(top) + 1.8))
    fig, ax = plt.subplots(figsize=(8.8, fig_height))
    colors = ["#2474a6" if value >= 0 else "#b44d4d" for value in top["standardized_coefficient"]]
    ax.barh(top["feature"], top["standardized_coefficient"], color=colors)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("Logistic regression coefficient after feature scaling")
    ax.set_title("Logistic Regression Feature Direction")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    png_path = output_dir / "logistic_regression_coefficients.png"
    fig.savefig(png_path, dpi=180)
    plt.close(fig)

    return {
        "logistic_coefficients_csv": str(csv_path),
        "logistic_coefficients_png": str(png_path),
    }, table


def _logistic_coefficients_table(logistic_model: Pipeline, feature_columns: list[str]) -> pd.DataFrame:
    classifier = logistic_model.named_steps.get("classifier")
    scaler = logistic_model.named_steps.get("scaler")
    if classifier is None or not hasattr(classifier, "coef_"):
        return pd.DataFrame()

    coefficients = np.asarray(classifier.coef_[0], dtype=float)
    scales = np.asarray(getattr(scaler, "scale_", np.ones_like(coefficients)), dtype=float)
    means = np.asarray(getattr(scaler, "mean_", np.zeros_like(coefficients)), dtype=float)
    scales = np.where(scales == 0, 1.0, scales)
    table = pd.DataFrame(
        {
            "feature": feature_columns,
            "standardized_coefficient": coefficients,
            "raw_unit_coefficient_estimate": coefficients / scales,
            "training_feature_mean": means,
            "training_feature_scale": scales,
        }
    )
    table["absolute_standardized_coefficient"] = table["standardized_coefficient"].abs()
    table["direction"] = np.where(
        table["standardized_coefficient"] > 0,
        "higher feature value pushes Target/Positive",
        np.where(table["standardized_coefficient"] < 0, "higher feature value pushes No target/Negative", "no linear effect"),
    )
    table = table.sort_values("absolute_standardized_coefficient", ascending=False)
    return table


def _logistic_model() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )


def _save_composite_weight_table(
    composite_spec: dict,
    learned_composite_spec: dict,
    output_dir: Path,
) -> tuple[Path, pd.DataFrame]:
    learned_by_feature = {
        item.get("feature", ""): item
        for item in learned_composite_spec.get("features", [])
    }
    rows = []
    for item in composite_spec.get("features", []):
        feature = item.get("feature", "")
        learned = learned_by_feature.get(feature, {})
        denominator = float(item.get("denominator", np.nan))
        rows.append(
            {
                "feature": feature,
                "ntc_mean": item.get("ntc_mean"),
                "target_mean": item.get("target_mean"),
                "target_minus_ntc": denominator,
                "raw_feature_direction": (
                    "higher raw value is Target-like"
                    if denominator > 0
                    else "lower raw value is Target-like"
                    if denominator < 0
                    else "no observed NTC/Target separation"
                ),
                "equal_weight": item.get("weight"),
                "learned_weight_from_logistic": learned.get("weight"),
                "learned_logistic_effect": learned.get("learned_logistic_effect"),
                "learned_source_column": learned.get("learned_source_column", feature),
                "normalization": "(feature - mean_NTC) / (mean_Target - mean_NTC)",
            }
        )
    table = pd.DataFrame(rows)
    path = output_dir / "composite_feature_weights.csv"
    table.to_csv(path, index=False)
    return path, table


def _write_learning_log(
    output_dir: Path,
    log_entries: list[dict],
) -> dict[str, str]:
    json_path = output_dir / "learning_log.json"
    txt_path = output_dir / "learning_log.txt"
    json_path.write_text(json.dumps(log_entries, indent=2), encoding="utf-8")
    lines = []
    for entry in log_entries:
        timestamp = entry.get("time", "")
        event = entry.get("event", "")
        details = entry.get("details", {})
        lines.append(f"[{timestamp}] {event}")
        if details:
            lines.append(json.dumps(details, indent=2))
    txt_path.write_text("\n\n".join(lines), encoding="utf-8")
    return {"learning_log_json": str(json_path), "learning_log_txt": str(txt_path)}


def train_feature_models(
    table: pd.DataFrame,
    selected_sample_ids: list[str],
    group_col: str,
    output_dir: str | Path,
    lower_probability_threshold: float = 0.4,
    upper_probability_threshold: float = 0.6,
    random_forest_max_depth: int | None = None,
    workflow_type: str = "mask_based",
    feature_columns: list[str] | None = None,
    feature_set_name: str | None = None,
    logistic_top_feature_count: int | None = None,
    force_logistic_regression: bool = False,
    logistic_only: bool = False,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir, run_id = _make_training_run_dir(output_dir)
    log_entries = [
        {
            "time": _timestamp(),
            "event": "training_started",
            "details": {
                "run_id": run_id,
                "run_directory": str(run_dir),
                "group_column": group_col,
                "selected_sample_count": len(selected_sample_ids),
            },
        }
    ]
    df = labeled_training_rows(table)
    df = df[df["sample_id"].isin(selected_sample_ids)].copy()
    if df.empty:
        raise ValueError("No selected labeled samples are available for training.")

    composite_spec = fit_composite_score_spec(df)
    df, composite_spec = apply_composite_score(df, composite_spec)

    requested_feature_columns = list(feature_columns or [])
    selected_feature_columns = candidate_feature_columns(df, requested_feature_columns or None)
    missing_feature_columns = unavailable_feature_columns(df, requested_feature_columns)
    resolved_feature_set_name = feature_set_name or (
        "custom_selected_features" if requested_feature_columns else "all_eligible_numeric_features"
    )
    if not selected_feature_columns:
        raise ValueError("No numeric feature columns are available for training.")

    y = df["target_label"].astype(int).to_numpy()
    groups = df[group_col].astype(str).to_numpy()
    class_counts = df["target_label"].astype(int).value_counts().to_dict()
    feature_selection_paths: dict[str, str] = {}
    feature_selection_candidate_columns = list(selected_feature_columns)
    selected_by_logistic_coefficients = False
    if logistic_top_feature_count is not None:
        top_count = int(np.clip(int(logistic_top_feature_count), 1, len(selected_feature_columns)))
        selection_x = df[selected_feature_columns].apply(pd.to_numeric, errors="coerce")
        selection_medians = selection_x.median(numeric_only=True).fillna(0.0)
        selection_x = selection_x.fillna(selection_medians).fillna(0.0)
        selection_model = _logistic_model()
        selection_model.fit(selection_x, y)
        selection_table = _logistic_coefficients_table(selection_model, selected_feature_columns).reset_index(drop=True)
        selection_table.insert(0, "impact_rank", np.arange(1, len(selection_table) + 1))
        selected_feature_columns = selection_table.head(top_count)["feature"].astype(str).tolist()
        selection_table["selected_for_final_model"] = selection_table["feature"].isin(selected_feature_columns)
        selection_csv = run_dir / "logistic_feature_selection_coefficients.csv"
        selection_table.to_csv(selection_csv, index=False)
        feature_selection_paths["logistic_feature_selection_coefficients_csv"] = str(selection_csv)
        selected_by_logistic_coefficients = True

    x = df[selected_feature_columns].apply(pd.to_numeric, errors="coerce")
    medians = x.median(numeric_only=True).fillna(0.0)
    x = x.fillna(medians)
    log_entries.append(
        {
            "time": _timestamp(),
            "event": "training_table_prepared",
            "details": {
                "n_samples": int(len(df)),
                "class_counts": {str(key): int(value) for key, value in class_counts.items()},
                "n_groups": int(df[group_col].nunique()),
                "feature_set_name": resolved_feature_set_name,
                "feature_count": len(selected_feature_columns),
                "feature_columns": selected_feature_columns,
                "requested_feature_columns": requested_feature_columns,
                "unavailable_feature_columns": missing_feature_columns,
                "feature_selection_method": (
                    "top_abs_standardized_logistic_coefficients"
                    if selected_by_logistic_coefficients
                    else "explicit_or_all_available_features"
                ),
                "feature_selection_candidate_columns": feature_selection_candidate_columns,
                "logistic_top_feature_count": logistic_top_feature_count,
                "excluded_metadata_columns": sorted(NON_FEATURE_COLUMNS),
            },
        }
    )

    blue_release_score_col = next((column for column in ["blue_release_score", "raw_score"] if column in df.columns), None)
    if blue_release_score_col:
        blue_release_threshold = _score_threshold_model(
            y,
            df[blue_release_score_col],
            blue_release_score_col,
            "Blue-release-only threshold",
            groups,
            group_col,
        )
    else:
        blue_release_threshold = {
            "model_label": "Blue-release-only threshold",
            "score_column": "blue_release_score",
            "threshold": np.nan,
            "positive_direction": "score >= threshold",
            **_classification_metrics(y, np.full(len(y), np.nan), 0.5),
        }
    if "composite_score" in df.columns and pd.to_numeric(df["composite_score"], errors="coerce").notna().any():
        composite_threshold = _score_threshold_model(
            y,
            df["composite_score"],
            "composite_score",
            "Composite image score threshold",
            groups,
            group_col,
        )
    else:
        composite_threshold = {
            "model_label": "Composite image score threshold",
            "score_column": "composite_score",
            "threshold": np.nan,
            "positive_direction": "score >= threshold",
            **_classification_metrics(y, np.full(len(y), np.nan), 0.5),
        }
    def _threshold_for_column(column: str, label: str) -> dict:
        if column in df.columns and pd.to_numeric(df[column], errors="coerce").notna().any():
            return _score_threshold_model(y, df[column], column, label, groups, group_col)
        return {
            "model_label": label,
            "score_column": column,
            "threshold": np.nan,
            "positive_direction": "score >= threshold",
            **_classification_metrics(y, np.full(len(y), np.nan), 0.5),
        }

    mask_release_threshold = _threshold_for_column(
        "mask_based_release_score",
        "Mask-based release threshold",
    )
    liquid_only_threshold = _threshold_for_column(
        "liquid_only_composite_score",
        "Liquid-only composite threshold",
    )
    hydrogel_referenced_threshold = _threshold_for_column(
        "hydrogel_referenced_release_score",
        "Hydrogel-referenced release threshold",
    )
    combined_liquid_release_threshold = _threshold_for_column(
        "combined_liquid_release_score",
        "Combined liquid-release threshold",
    )
    log_entries.append(
        {
            "time": _timestamp(),
            "event": "threshold_models_fit",
            "details": {
                "blue_release_threshold": {
                    "score_column": blue_release_threshold.get("score_column"),
                    "threshold": blue_release_threshold.get("threshold"),
                    "positive_direction": blue_release_threshold.get("positive_direction"),
                },
                "composite_score_threshold": {
                    "score_column": composite_threshold.get("score_column"),
                    "threshold": composite_threshold.get("threshold"),
                    "positive_direction": composite_threshold.get("positive_direction"),
                },
                "mask_based_release_threshold": {
                    "score_column": mask_release_threshold.get("score_column"),
                    "threshold": mask_release_threshold.get("threshold"),
                    "positive_direction": mask_release_threshold.get("positive_direction"),
                },
                "liquid_only_composite_score_threshold": {
                    "score_column": liquid_only_threshold.get("score_column"),
                    "threshold": liquid_only_threshold.get("threshold"),
                    "positive_direction": liquid_only_threshold.get("positive_direction"),
                },
                "hydrogel_referenced_release_score_threshold": {
                    "score_column": hydrogel_referenced_threshold.get("score_column"),
                    "threshold": hydrogel_referenced_threshold.get("threshold"),
                    "positive_direction": hydrogel_referenced_threshold.get("positive_direction"),
                },
                "combined_liquid_release_score_threshold": {
                    "score_column": combined_liquid_release_threshold.get("score_column"),
                    "threshold": combined_liquid_release_threshold.get("threshold"),
                    "positive_direction": combined_liquid_release_threshold.get("positive_direction"),
                },
            },
        }
    )

    models = {"logistic_regression": _logistic_model()}
    if not logistic_only:
        models.update(
            {
                "random_forest": RandomForestClassifier(
                    n_estimators=300,
                    max_depth=random_forest_max_depth,
                    random_state=42,
                    class_weight="balanced",
                    min_samples_leaf=2,
                ),
                "svm": Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("classifier", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
                    ]
                ),
            }
        )

    if workflow_type == "legacy_manual_roi":
        metrics = {
            "blue_release_threshold": blue_release_threshold,
            "composite_score_threshold": composite_threshold,
            "mask_based_release_threshold": mask_release_threshold,
        }
        model_prediction_modes = ["logistic_regression"] if logistic_only else ["logistic_regression", "random_forest", "svm"]
        available_prediction_modes = [
            "blue_release_threshold",
            "composite_score_threshold",
            "mask_based_release_threshold",
            *model_prediction_modes,
        ]
    else:
        metrics = {
            "liquid_only_composite_score_threshold": liquid_only_threshold,
            "hydrogel_referenced_release_score_threshold": hydrogel_referenced_threshold,
            "combined_liquid_release_score_threshold": combined_liquid_release_threshold,
        }
        model_prediction_modes = ["logistic_regression"] if logistic_only else ["logistic_regression", "random_forest", "svm"]
        available_prediction_modes = [
            "liquid_only_composite_score_threshold",
            "hydrogel_referenced_release_score_threshold",
            "combined_liquid_release_score_threshold",
            *model_prediction_modes,
        ]
    validation_notes = []
    cv_probas: dict[str, np.ndarray] = {}
    for name, model in models.items():
        proba, note = _cross_validated_proba(model, x, y, groups)
        if note:
            validation_notes.append(f"{name}: {note}")
        cv_probas[name] = proba
        metrics[name] = _evaluate_probabilities(y, proba)
        model.fit(x, y)

    log_entries.append(
        {
            "time": _timestamp(),
            "event": "feature_based_ml_models_fit",
            "details": {
                "models": {
                    **{
                        "logistic_regression": "StandardScaler + LogisticRegression(max_iter=2000, class_weight='balanced')"
                    },
                    **(
                        {
                            "random_forest": (
                                "RandomForestClassifier(n_estimators=300, "
                                f"max_depth={random_forest_max_depth}, class_weight='balanced', min_samples_leaf=2)"
                            ),
                            "svm": "StandardScaler + SVC(kernel='rbf', probability=True, class_weight='balanced')",
                        }
                        if not logistic_only
                        else {}
                    ),
                },
                "validation_method": f"GroupKFold by {group_col}",
            },
        }
    )

    learned_composite_spec = _learned_composite_spec_from_logistic(
        models["logistic_regression"],
        selected_feature_columns,
        composite_spec,
    )
    df, learned_composite_spec = apply_composite_score(df, learned_composite_spec)

    if force_logistic_regression or logistic_only:
        best_model_name = "logistic_regression"
    else:
        best_model_name = max(
            models,
            key=lambda name: -1 if np.isnan(metrics[name].get("roc_auc", np.nan)) else metrics[name]["roc_auc"],
        )
    best_proba = cv_probas[best_model_name]
    plot_paths = _save_training_plots(y, best_proba, run_dir)
    feature_importance_paths = (
        _save_feature_importance(models["random_forest"], selected_feature_columns, run_dir)
        if "random_forest" in models
        else {}
    )
    plot_paths.update({key: value for key, value in feature_importance_paths.items() if key.endswith("_png")})
    logistic_explanation_paths, logistic_coefficients_table = _save_logistic_explanation(
        models["logistic_regression"],
        selected_feature_columns,
        run_dir,
    )
    composite_weights_path, composite_weights_table = _save_composite_weight_table(
        composite_spec,
        learned_composite_spec,
        run_dir,
    )
    composite_scores_path, composite_scores_table = _save_composite_score_table(df, run_dir)

    selected_features_path = run_dir / "selected_features.json"
    selected_features_path.write_text(json.dumps(selected_feature_columns, indent=2), encoding="utf-8")

    scaler = StandardScaler().fit(x)
    scaler_path = run_dir / "scaler.joblib"
    joblib.dump({"scaler": scaler, "feature_columns": selected_feature_columns, "medians": medians.to_dict()}, scaler_path)

    default_threshold = combined_liquid_release_threshold if workflow_type == "mask_based" else blue_release_threshold

    bundle = {
        "version": 1,
        "model_type": "feature-based ML",
        "best_model_name": best_model_name,
        "workflow_type": workflow_type,
        "feature_set_name": resolved_feature_set_name,
        "available_prediction_modes": available_prediction_modes,
        "models": models,
        "feature_columns": selected_feature_columns,
        "requested_feature_columns": requested_feature_columns,
        "unavailable_feature_columns": missing_feature_columns,
        "feature_selection_method": (
            "top_abs_standardized_logistic_coefficients"
            if selected_by_logistic_coefficients
            else "explicit_or_all_available_features"
        ),
        "feature_selection_candidate_columns": feature_selection_candidate_columns,
        "logistic_top_feature_count": logistic_top_feature_count,
        "feature_selection_paths": feature_selection_paths,
        "feature_medians": medians.to_dict(),
        "threshold_model": {
            "score_column": default_threshold["score_column"],
            "threshold": default_threshold["threshold"],
            "positive_direction": "score >= threshold",
        },
        "blue_release_threshold": {
            "score_column": blue_release_threshold["score_column"],
            "threshold": blue_release_threshold["threshold"],
            "positive_direction": "score >= threshold",
        },
        "composite_score": composite_spec,
        "composite_score_learned": learned_composite_spec,
        "composite_score_threshold": {
            "score_column": "composite_score",
            "threshold": composite_threshold["threshold"],
            "positive_direction": "score >= threshold",
        },
        "mask_based_release_threshold": {
            "score_column": "mask_based_release_score",
            "threshold": mask_release_threshold["threshold"],
            "positive_direction": "score >= threshold",
        },
        "liquid_only_composite_score_threshold": {
            "score_column": "liquid_only_composite_score",
            "threshold": liquid_only_threshold["threshold"],
            "positive_direction": "score >= threshold",
        },
        "hydrogel_referenced_release_score_threshold": {
            "score_column": "hydrogel_referenced_release_score",
            "threshold": hydrogel_referenced_threshold["threshold"],
            "positive_direction": "score >= threshold",
        },
        "combined_liquid_release_score_threshold": {
            "score_column": "combined_liquid_release_score",
            "threshold": combined_liquid_release_threshold["threshold"],
            "positive_direction": "score >= threshold",
        },
        "lower_probability_threshold": lower_probability_threshold,
        "upper_probability_threshold": upper_probability_threshold,
    }
    model_path = run_dir / "model.joblib"
    joblib.dump(bundle, model_path)
    active_model_path = output_dir / "model.joblib"
    joblib.dump(bundle, active_model_path)

    for path in [
        selected_features_path,
        scaler_path,
        composite_scores_path,
        composite_weights_path,
        *[Path(path) for path in feature_selection_paths.values()],
        *[Path(path) for path in plot_paths.values()],
        *[Path(path) for path in feature_importance_paths.values()],
        *[Path(path) for path in logistic_explanation_paths.values()],
    ]:
        if Path(path).exists():
            _copy_to_active(path, output_dir)

    log_entries.append(
        {
            "time": _timestamp(),
            "event": "model_explanation_artifacts_saved",
            "details": {
                "logistic_coefficients": logistic_explanation_paths,
                "logistic_feature_selection": feature_selection_paths,
                "random_forest_feature_importance": feature_importance_paths,
                "composite_feature_weights": str(composite_weights_path),
                "per_sample_composite_scores": str(composite_scores_path),
                "active_model_path": str(active_model_path),
                "archived_model_path": str(model_path),
            },
        }
    )
    completed_at = _timestamp()
    log_entries.append(
        {
            "time": completed_at,
            "event": "training_completed",
            "details": {
                "best_model_name": best_model_name,
                "run_directory": str(run_dir),
            },
        }
    )
    learning_log_paths = _write_learning_log(run_dir, log_entries)
    for path in learning_log_paths.values():
        _copy_to_active(path, output_dir)

    report = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "training_started_at": log_entries[0]["time"],
        "training_completed_at": completed_at,
        "best_model_name": best_model_name,
        "metrics": metrics,
        "validation_notes": validation_notes,
        "n_samples": int(len(df)),
        "n_groups": int(df[group_col].nunique()),
        "group_col": group_col,
        "feature_set_name": resolved_feature_set_name,
        "feature_columns": selected_feature_columns,
        "requested_feature_columns": requested_feature_columns,
        "unavailable_feature_columns": missing_feature_columns,
        "feature_selection_method": (
            "top_abs_standardized_logistic_coefficients"
            if selected_by_logistic_coefficients
            else "explicit_or_all_available_features"
        ),
        "feature_selection_candidate_columns": feature_selection_candidate_columns,
        "logistic_top_feature_count": logistic_top_feature_count,
        "feature_selection_paths": feature_selection_paths,
        "composite_score": composite_spec,
        "composite_score_learned": learned_composite_spec,
        "plot_paths": plot_paths,
        "feature_importance_paths": feature_importance_paths,
        "logistic_explanation_paths": logistic_explanation_paths,
        "composite_weights_path": str(composite_weights_path),
        "composite_scores_path": str(composite_scores_path),
        "model_path": str(model_path),
        "active_model_path": str(active_model_path),
        "scaler_path": str(scaler_path),
        "selected_features_path": str(selected_features_path),
        "learning_log_paths": learning_log_paths,
    }
    report_path = run_dir / "training_report.json"

    html_parts = [
        "<html><body><h1>Feature-Based ML Training Report</h1>",
        f"<p>Training run: <strong>{html.escape(run_id)}</strong></p>",
        f"<p>Best model: <strong>{best_model_name}</strong></p>",
        f"<p>Samples: {len(df)}; groups ({group_col}): {df[group_col].nunique()}</p>",
        "<h2>Metrics</h2><pre>",
        html.escape(json.dumps(metrics, indent=2)),
        "</pre>",
    ]
    html_parts.extend(
        [
            "<h2>Model Explanation</h2>",
            "<p>Logistic regression uses one coefficient per scaled feature. Positive coefficients push the sample toward Target/Positive; negative coefficients push it toward No target/Negative.</p>",
        ]
    )
    if not logistic_only:
        html_parts.extend(
            [
                "<p>Random forest uses tree splits, so it does not have simple linear weights. Its feature importance table shows which image-derived features were most useful overall.</p>",
                "<p>SVM uses an RBF kernel here, so it is useful for comparison but is not directly weight-interpretable.</p>",
            ]
        )
    if feature_selection_paths:
        html_parts.extend(
            [
                "<h3>Logistic Coefficient Feature Selection</h3>",
                "<p>Candidate features were ranked by absolute standardized logistic-regression coefficient; the selected top features were used to fit the final active logistic model.</p>",
                f"<p>CSV: {html.escape(feature_selection_paths.get('logistic_feature_selection_coefficients_csv', ''))}</p>",
            ]
        )
    if not logistic_coefficients_table.empty:
        html_parts.extend(
            [
                "<h3>Logistic Regression Coefficients</h3>",
                f"<p>CSV: {html.escape(logistic_explanation_paths.get('logistic_coefficients_csv', ''))}</p>",
                logistic_coefficients_table.to_html(index=False, border=0),
            ]
        )
    if not composite_weights_table.empty:
        html_parts.extend(
            [
                "<h3>Composite Score Feature Weights</h3>",
                f"<p>CSV: {html.escape(str(composite_weights_path))}</p>",
                composite_weights_table.to_html(index=False, border=0),
            ]
        )
    if validation_notes:
        html_parts.extend(["<h2>Validation Notes</h2><ul>"] + [f"<li>{html.escape(note)}</li>" for note in validation_notes] + ["</ul>"])
    if feature_importance_paths:
        html_parts.extend(
            [
                "<h2>Random Forest Feature Importance</h2>",
                "<ul>",
                *[f"<li>{html.escape(key)}: {html.escape(path)}</li>" for key, path in feature_importance_paths.items()],
                "</ul>",
            ]
        )
    if not composite_scores_table.empty:
        html_parts.extend(
            [
                "<h2>Per-Sample Composite Scores</h2>",
                f"<p>CSV: {html.escape(str(composite_scores_path))}</p>",
                composite_scores_table.to_html(index=False, border=0),
            ]
        )
    html_parts.extend(
        [
            "<h2>Learning Log</h2>",
            f"<p>Text log: {html.escape(learning_log_paths.get('learning_log_txt', ''))}</p>",
            "<pre>",
            html.escape(json.dumps(log_entries, indent=2)),
            "</pre>",
        ]
    )
    html_parts.append("</body></html>")
    html_path = run_dir / "training_report.html"
    html_path.write_text("\n".join(html_parts), encoding="utf-8")
    report["training_report_html"] = str(html_path)
    report["training_report_json"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _copy_to_active(report_path, output_dir)
    _copy_to_active(html_path, output_dir)
    return report
