from __future__ import annotations

import json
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


NON_FEATURE_COLUMNS = {
    "sample_id",
    "date",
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
    df = df[df["role"] != "Exclude"]
    if "qc_status" in df.columns:
        df = df[df["qc_status"].fillna("").astype(str).str.lower() != "exclude"]
    df["target_label"] = pd.to_numeric(df["target_label"], errors="coerce")
    return df[df["target_label"].isin([0, 1])].copy()


def candidate_feature_columns(table: pd.DataFrame) -> list[str]:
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
    group_col: str = "strip_id",
    min_groups: int = 3,
    min_per_class: int = 3,
) -> tuple[bool, list[str]]:
    messages = []
    labeled = labeled_training_rows(table)
    if labeled.empty:
        return False, ["No labeled NTC, Strong Positive Control, or Standard / Calibration rows found."]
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


def train_feature_models(
    table: pd.DataFrame,
    selected_sample_ids: list[str],
    group_col: str,
    output_dir: str | Path,
    lower_probability_threshold: float = 0.4,
    upper_probability_threshold: float = 0.6,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = labeled_training_rows(table)
    df = df[df["sample_id"].isin(selected_sample_ids)].copy()
    if df.empty:
        raise ValueError("No selected labeled samples are available for training.")

    feature_columns = candidate_feature_columns(df)
    if not feature_columns:
        raise ValueError("No numeric feature columns are available for training.")

    x = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    medians = x.median(numeric_only=True).fillna(0.0)
    x = x.fillna(medians)
    y = df["target_label"].astype(int).to_numpy()
    groups = df[group_col].astype(str).to_numpy()

    threshold_score_col = next(
        (column for column in ["normalized_score", "ntc_normalized_score", "blue_release_score", "raw_score"] if column in x),
        x.columns[0],
    )
    threshold_value, threshold_metrics = _best_threshold(y, x[threshold_score_col].to_numpy())
    models = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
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

    metrics = {
        "threshold_model": {
            "score_column": threshold_score_col,
            "threshold": threshold_value,
            **threshold_metrics,
        }
    }
    validation_notes = []
    cv_probas: dict[str, np.ndarray] = {}
    for name, model in models.items():
        proba, note = _cross_validated_proba(model, x, y, groups)
        if note:
            validation_notes.append(f"{name}: {note}")
        cv_probas[name] = proba
        metrics[name] = _evaluate_probabilities(y, proba)
        model.fit(x, y)

    best_model_name = max(
        models,
        key=lambda name: -1 if np.isnan(metrics[name].get("roc_auc", np.nan)) else metrics[name]["roc_auc"],
    )
    best_proba = cv_probas[best_model_name]
    plot_paths = _save_training_plots(y, best_proba, output_dir)
    feature_importance_paths = _save_feature_importance(models["random_forest"], feature_columns, output_dir)
    plot_paths.update({key: value for key, value in feature_importance_paths.items() if key.endswith("_png")})

    selected_features_path = output_dir / "selected_features.json"
    selected_features_path.write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")

    scaler = StandardScaler().fit(x)
    scaler_path = output_dir / "scaler.joblib"
    joblib.dump({"scaler": scaler, "feature_columns": feature_columns, "medians": medians.to_dict()}, scaler_path)

    bundle = {
        "version": 1,
        "model_type": "feature-based ML",
        "best_model_name": best_model_name,
        "available_prediction_modes": ["threshold_model", "logistic_regression", "random_forest", "svm"],
        "models": models,
        "feature_columns": feature_columns,
        "feature_medians": medians.to_dict(),
        "threshold_model": {"score_column": threshold_score_col, "threshold": threshold_value},
        "lower_probability_threshold": lower_probability_threshold,
        "upper_probability_threshold": upper_probability_threshold,
    }
    model_path = output_dir / "model.joblib"
    joblib.dump(bundle, model_path)

    report = {
        "best_model_name": best_model_name,
        "metrics": metrics,
        "validation_notes": validation_notes,
        "n_samples": int(len(df)),
        "n_groups": int(df[group_col].nunique()),
        "group_col": group_col,
        "feature_columns": feature_columns,
        "plot_paths": plot_paths,
        "feature_importance_paths": feature_importance_paths,
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "selected_features_path": str(selected_features_path),
    }
    report_path = output_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    html = [
        "<html><body><h1>Feature-Based ML Training Report</h1>",
        f"<p>Best model: <strong>{best_model_name}</strong></p>",
        f"<p>Samples: {len(df)}; groups ({group_col}): {df[group_col].nunique()}</p>",
        "<h2>Metrics</h2><pre>",
        json.dumps(metrics, indent=2),
        "</pre>",
    ]
    if validation_notes:
        html.extend(["<h2>Validation Notes</h2><ul>"] + [f"<li>{note}</li>" for note in validation_notes] + ["</ul>"])
    if feature_importance_paths:
        html.extend(
            [
                "<h2>Random Forest Feature Importance</h2>",
                "<ul>",
                *[f"<li>{key}: {path}</li>" for key, path in feature_importance_paths.items()],
                "</ul>",
            ]
        )
    html.append("</body></html>")
    html_path = output_dir / "training_report.html"
    html_path.write_text("\n".join(html), encoding="utf-8")
    report["training_report_html"] = str(html_path)
    return report
