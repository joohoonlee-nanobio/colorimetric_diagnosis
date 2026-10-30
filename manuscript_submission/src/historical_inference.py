"""Frozen Model A preprocessing shared by prospective and retrospective inference.

Only explicitly assigned, same-strip NTCs define the baseline. Diagnostic truth,
positive controls and previously cached normalized scores are never inputs to it.
"""

import numpy as np
import pandas as pd

from src.mask_scoring import apply_mask_composite_scores, MASK_DIAGNOSTIC_FEATURES, MASK_COMPOSITE_COLUMNS
from src.inference_validation import measurement_issues, validate_control_measurements
from src.prediction import predict_with_model, final_call

PIPELINE_VERSION = "historical_lr_ntc_centered_41_v1"
# Alphabetical order is the order stored by the historical training run.
HISTORICAL_FEATURES = sorted(
    MASK_DIAGNOSTIC_FEATURES
    + [name + "_mask_norm" for name in MASK_DIAGNOSTIC_FEATURES]
    + ["liquid_LAB_L_mean", "liquid_LAB_A_mean", "liquid_LAB_B_mean", "mask_valid_blue_area_fraction"]
    + MASK_COMPOSITE_COLUMNS
)


def normalize_with_assigned_controls(table: pd.DataFrame) -> pd.DataFrame:
    """Recompute all derived LR inputs from raw measurements and explicit NTC roles."""
    if table.empty:
        return table.copy()
    for column in ["strip_uid", "role", "sample_id"]:
        if column not in table or table[column].isna().any() or table[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Explicit nonempty {column} is required for inference.")
    if not table.index.is_unique or table.sample_id.duplicated().any():
        raise ValueError("Inference requires unique row indices and sample identifiers.")
    for uid, group in table.groupby("strip_uid", dropna=False):
        if not group.role.eq("NTC").any():
            raise ValueError(f"{uid}: missing explicitly assigned same-strip NTC.")
    source = table.copy()
    labels = source.get("target_label")
    source["target_label"] = np.where(source.role.eq("NTC"), 0.0, np.nan)
    # Clear every derived column so an old cache cannot supply a stale component.
    derived = [c + "_mask_norm" for c in MASK_DIAGNOSTIC_FEATURES] + MASK_COMPOSITE_COLUMNS
    source = source.drop(columns=derived + ["normalization_fallback_features"], errors="ignore")
    result = apply_mask_composite_scores(source, use_strong_positive=False)
    if labels is not None:
        result["target_label"] = labels
    else:
        result = result.drop(columns="target_label")
    result["inference_pipeline"] = PIPELINE_VERSION
    return result


def validate_bundle(bundle: dict) -> None:
    """Reject a different schema or interpretation rule rather than silently substitute it."""
    if list(bundle.get("feature_columns", [])) != HISTORICAL_FEATURES:
        raise ValueError("The bundle does not have the historical ordered 41-feature schema.")
    if "logistic_regression" not in bundle.get("models", {}):
        raise ValueError("The frozen logistic regression estimator is required.")
    if (float(bundle.get("lower_probability_threshold", .4)), float(bundle.get("upper_probability_threshold", .6))) != (.4, .6):
        raise ValueError("Historical probability bounds must remain 0.40 and 0.60.")


def classify_samples(table: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Perform actual frozen inference; never consume cached probabilities or diagnostic labels."""
    validate_bundle(bundle)
    required = [c for c in HISTORICAL_FEATURES if not c.endswith("_mask_norm")
                and c not in MASK_COMPOSITE_COLUMNS and c != "liquid_deltaE_vs_NTC"]
    missing = sorted(set(required) - set(table.columns))
    if missing:
        raise ValueError("Incompatible raw input schema; missing columns: " + ", ".join(missing))
    normalized = normalize_with_assigned_controls(table)
    issues = measurement_issues(normalized, bundle["feature_columns"])
    validate_control_measurements(normalized, issues)
    clinical = normalized[normalized.role.eq("Clinical Sample")]
    if clinical.empty:
        return pd.DataFrame()
    eligible = clinical[issues.loc[clinical.index].eq("")]
    predictions = predict_with_model(eligible, bundle, prediction_mode="logistic_regression").reindex(clinical.index)
    for column in ["sample_id", "tube_position", "sample_name"]:
        if column in clinical:
            predictions[column] = clinical[column]
    for column, default in [("positive_probability", np.nan), ("final_call", "Invalid")]:
        if column not in predictions:
            predictions[column] = default
    predictions.loc[issues.loc[clinical.index].ne(""), "final_call"] = "Invalid"
    predictions["inference_issue"] = issues.loc[clinical.index]
    predictions["inference_pipeline"] = PIPELINE_VERSION
    return predictions


def aggregate_specimens(reactions: pd.DataFrame) -> pd.DataFrame:
    """Average exactly three distinct, valid reaction probabilities per mapped specimen."""
    if reactions.sample_id.duplicated().any():
        raise ValueError("A reaction cannot contribute more than once.")
    rows = []
    for specimen, group in reactions.groupby("specimen_id", sort=False):
        p = pd.to_numeric(group.positive_probability, errors="coerce")
        if len(group) != 3 or not np.isfinite(p).all() or not p.between(0, 1).all():
            raise ValueError(f"{specimen}: exactly three valid reactions are required.")
        mean = float(p.mean())
        rows.append({"specimen_id": specimen, "mean_probability": mean, "final_call": final_call(mean)})
    return pd.DataFrame(rows)
