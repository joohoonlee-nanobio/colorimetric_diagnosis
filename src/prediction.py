from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.composite_scoring import apply_composite_score


def load_model_bundle(model_path: str | Path) -> dict:
    return joblib.load(model_path)


def available_prediction_modes(model_bundle: dict) -> list[str]:
    preferred_order = [
        "blue_release_threshold",
        "composite_score_threshold",
        "logistic_regression",
        "random_forest",
        "svm",
    ]
    bundled_modes = model_bundle.get("available_prediction_modes", preferred_order)
    trained_models = set(model_bundle.get("models", {}).keys())
    modes = []
    for mode in preferred_order:
        if mode in {"blue_release_threshold", "composite_score_threshold"}:
            if mode in bundled_modes or mode in model_bundle:
                modes.append(mode)
        elif mode in bundled_modes and mode in trained_models:
            modes.append(mode)
    if not modes and ("threshold_model" in bundled_modes or "threshold_model" in model_bundle):
        modes.append("threshold_model")
    return modes or [model_bundle.get("best_model_name", "logistic_regression")]


def final_call(probability: float, lower: float = 0.4, upper: float = 0.6) -> str:
    if pd.isna(probability):
        return "Borderline"
    if probability <= lower:
        return "Negative"
    if probability >= upper:
        return "Positive"
    return "Borderline"


def predict_with_model(
    table: pd.DataFrame,
    model_bundle: dict,
    lower_probability_threshold: float | None = None,
    upper_probability_threshold: float | None = None,
    prediction_mode: str | None = None,
) -> pd.DataFrame:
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
    requested_mode = prediction_mode or model_bundle.get("best_model_name", "logistic_regression")
    models = model_bundle.get("models", {})
    if requested_mode in {"threshold_model", "blue_release_threshold", "composite_score_threshold"}:
        if requested_mode == "composite_score_threshold" and "composite_score" not in table.columns:
            table, _ = apply_composite_score(table, model_bundle.get("composite_score"))
        threshold_key = requested_mode if requested_mode in model_bundle else "threshold_model"
        threshold_info = model_bundle.get(threshold_key, model_bundle.get("threshold_model", {}))
        score_column = threshold_info.get("score_column", "normalized_score")
        threshold = float(threshold_info.get("threshold", 0.5))
        scores = pd.to_numeric(
            table[score_column] if score_column in table.columns else pd.Series(np.nan, index=table.index),
            errors="coerce",
        )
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
            probabilities = model.predict_proba(x)[:, 1]
        else:
            score_column = model_bundle.get("threshold_model", {}).get("score_column", "normalized_score")
            threshold = float(model_bundle.get("threshold_model", {}).get("threshold", 0.5))
            scores = pd.to_numeric(
                table[score_column] if score_column in table.columns else pd.Series(np.nan, index=table.index),
                errors="coerce",
            )
            probabilities = np.where(scores.notna(), (scores >= threshold).astype(float), np.nan)
            model_name = "threshold_model"

    result = table.copy()
    result["prediction_mode"] = model_name
    result["positive_probability"] = probabilities
    result["ML_score"] = probabilities if model_name in models else np.nan
    result["final_call"] = [final_call(prob, lower, upper) for prob in probabilities]
    columns = [
        "sample_id",
        "tube_position",
        "sample_name",
        "raw_score",
        "blue_release_score",
        "normalized_score",
        "composite_score",
        "prediction_mode",
        "ML_score",
        "positive_probability",
        "final_call",
        "qc_status",
        "score_qc_flags",
        "notes",
    ]
    for column in columns:
        if column not in result.columns:
            result[column] = ""
    return result[columns]
