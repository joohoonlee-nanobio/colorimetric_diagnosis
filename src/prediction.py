"""Apply a saved model bundle to a feature table.

Feature columns are reordered and missing values use saved training medians.
Classifier probabilities or explicit score thresholds produce decisions;
probability bounds map them to tube-level Positive, Negative, or Indeterminate interpretations."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.composite_scoring import apply_composite_score


MASK_THRESHOLD_MODES = [
    "combined_liquid_release_score_threshold",
    "hydrogel_referenced_release_score_threshold",
    "liquid_only_composite_score_threshold",
    "mask_based_release_threshold",
]


MASK_SCORE_COLUMNS = {
    "mask_based_release_score",
    "liquid_only_composite_score",
    "hydrogel_referenced_release_score",
    "combined_liquid_release_score",
}


def load_model_bundle(model_path: str | Path) -> dict:
    """Deserialize the stored feature-model bundle from its joblib file."""
    return joblib.load(model_path)


def _normalize_prediction_mode(model_bundle: dict, prediction_mode: str) -> str:
    """Map legacy or alternate mode names to a mode supported by the saved bundle."""
    if prediction_mode != "threshold_model" or model_bundle.get("workflow_type") != "mask_based":
        return prediction_mode
    for mode in MASK_THRESHOLD_MODES:
        if mode in model_bundle:
            return mode
    return prediction_mode


def available_prediction_modes(model_bundle: dict) -> list[str]:
    """List the classifier and threshold modes present in a model bundle."""
    preferred_order = [
        "mask_based_release_threshold",
        "liquid_only_composite_score_threshold",
        "hydrogel_referenced_release_score_threshold",
        "combined_liquid_release_score_threshold",
        "logistic_regression",
        "random_forest",
        "svm",
        "blue_release_threshold",
        "composite_score_threshold",
    ]
    declared_modes = model_bundle.get("available_prediction_modes")
    bundled_modes = declared_modes or preferred_order
    trained_models = set(model_bundle.get("models", {}).keys())
    modes = []
    for mode in preferred_order:
        if declared_modes is not None and mode not in bundled_modes:
            continue
        if mode in {
            "blue_release_threshold",
            "composite_score_threshold",
            "mask_based_release_threshold",
            "liquid_only_composite_score_threshold",
            "hydrogel_referenced_release_score_threshold",
            "combined_liquid_release_score_threshold",
        }:
            if mode in bundled_modes or mode in model_bundle:
                modes.append(mode)
        elif mode in bundled_modes and mode in trained_models:
            modes.append(mode)
    if not modes and model_bundle.get("workflow_type") != "mask_based" and ("threshold_model" in bundled_modes or "threshold_model" in model_bundle):
        modes.append("threshold_model")
    return modes or [model_bundle.get("best_model_name", "logistic_regression")]


def final_call(probability: float, lower: float = 0.4, upper: float = 0.6) -> str:
    """Interpret a finite probability; both boundary values belong to Indeterminate."""
    if pd.isna(probability) or not np.isfinite(probability) or not 0 <= probability <= 1:
        return "Invalid"
    if probability < lower:
        return "Negative"
    if probability > upper:
        return "Positive"
    return "Indeterminate"


def predict_with_model(
    table: pd.DataFrame,
    model_bundle: dict,
    lower_probability_threshold: float | None = None,
    upper_probability_threshold: float | None = None,
    prediction_mode: str | None = None,
) -> pd.DataFrame:
    """Align features to the saved schema, impute training medians, and return per-tube decisions."""
    if table.empty:
        return pd.DataFrame()

    lower = (
        float(lower_probability_threshold)
        if lower_probability_threshold is not None
        else float(model_bundle.get("lower_probability_threshold", 0.4))
    )
    upper = (
        float(upper_probability_threshold)
        if upper_probability_threshold is not None
        else float(model_bundle.get("upper_probability_threshold", 0.6))
    )
    requested_mode = _normalize_prediction_mode(
        model_bundle,
        prediction_mode or model_bundle.get("best_model_name", "logistic_regression"),
    )
    models = model_bundle.get("models", {})
    decision_score_column = ""
    decision_score = pd.Series(np.nan, index=table.index, dtype="float64")
    decision_threshold = np.nan
    if requested_mode in {
        "threshold_model",
        "blue_release_threshold",
        "composite_score_threshold",
        "mask_based_release_threshold",
        "liquid_only_composite_score_threshold",
        "hydrogel_referenced_release_score_threshold",
        "combined_liquid_release_score_threshold",
    }:
        if requested_mode == "composite_score_threshold" and "composite_score" not in table.columns:
            table, _ = apply_composite_score(table, model_bundle.get("composite_score"))
        threshold_key = requested_mode if requested_mode in model_bundle else "threshold_model"
        threshold_info = model_bundle.get(threshold_key, model_bundle.get("threshold_model", {}))
        score_column = threshold_info.get("score_column", "normalized_score")
        threshold = float(threshold_info.get("threshold", 0.5))
        if model_bundle.get("workflow_type") == "mask_based" and score_column in {"blue_release_score", "normalized_score", "ntc_normalized_score"}:
            raise ValueError(
                f"Refusing to use legacy score column `{score_column}` for a mask-based prediction bundle."
            )
        scores = pd.to_numeric(
            table[score_column] if score_column in table.columns else pd.Series(np.nan, index=table.index),
            errors="coerce",
        )
        decision_score_column = score_column
        decision_score = scores
        decision_threshold = threshold
        if np.isfinite(threshold):
            probabilities = np.where(scores.notna(), (scores >= threshold).astype(float), np.nan)
        else:
            probabilities = np.full(len(scores), np.nan)
        model_name = requested_mode if requested_mode in model_bundle else "threshold_model"
    else:
        model_name = requested_mode if requested_mode in models else model_bundle.get("best_model_name", "logistic_regression")
        feature_columns = model_bundle["feature_columns"]
        medians = pd.Series(model_bundle.get("feature_medians", {}), dtype="float64")

        x = table.reindex(columns=feature_columns).apply(pd.to_numeric, errors="coerce")
        for column in feature_columns:
            if column not in medians:
                medians[column] = 0.0
        x = x.fillna(medians[feature_columns]).fillna(0.0)

        model = models[model_name]
        if hasattr(model, "predict_proba"):
            positive = np.flatnonzero(np.asarray(model.classes_) == 1)
            if len(positive) != 1:
                raise ValueError("The model must identify exactly one positive class labelled 1.")
            probabilities = model.predict_proba(x)[:, positive[0]]
            decision_score_column = "positive_probability"
            decision_score = pd.Series(probabilities, index=table.index, dtype="float64")
        else:
            score_column = model_bundle.get("threshold_model", {}).get("score_column", "normalized_score")
            threshold = float(model_bundle.get("threshold_model", {}).get("threshold", 0.5))
            if model_bundle.get("workflow_type") == "mask_based" and score_column in {"blue_release_score", "normalized_score", "ntc_normalized_score"}:
                raise ValueError(
                    f"Refusing to use legacy score column `{score_column}` for a mask-based prediction bundle."
                )
            scores = pd.to_numeric(
                table[score_column] if score_column in table.columns else pd.Series(np.nan, index=table.index),
                errors="coerce",
            )
            decision_score_column = score_column
            decision_score = scores
            decision_threshold = threshold
            probabilities = np.where(scores.notna(), (scores >= threshold).astype(float), np.nan)
            model_name = "threshold_model"

    result = table.copy()
    result["prediction_mode"] = model_name
    result["decision_score_column"] = decision_score_column
    result["decision_score"] = decision_score
    result["decision_threshold"] = decision_threshold
    result["positive_probability"] = probabilities
    result["logistic_regression_score"] = probabilities if model_name == "logistic_regression" else np.nan
    result["ML_score"] = probabilities if model_name in models else np.nan
    result["final_call"] = [final_call(prob, lower, upper) for prob in probabilities]
    columns = [
        "sample_id",
        "tube_position",
        "sample_name",
        "logistic_regression_score",
        "final_call",
        "positive_probability",
        "prediction_mode",
        "decision_score_column",
        "decision_score",
        "decision_threshold",
        "ML_score",
        "combined_liquid_release_score",
        "hydrogel_referenced_release_score",
        "liquid_only_composite_score",
        "mask_based_release_score",
        "qc_status",
        "score_qc_flags",
        "notes",
        "raw_score",
        "blue_release_score",
        "normalized_score",
        "composite_score",
    ]
    for column in columns:
        if column not in result.columns:
            result[column] = ""
    return result[columns]
