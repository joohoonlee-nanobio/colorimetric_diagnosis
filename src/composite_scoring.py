"""Fit and apply interpretable feature-normalization specifications.

Each usable component is (value - NTC mean) / (target mean - NTC mean).
Specifications preserve anchors and weights for reuse. A row is averaged over
its available components, dividing by the sum of absolute available weights."""

from __future__ import annotations

import numpy as np
import pandas as pd


COMPOSITE_FEATURES = [
    "blue_release_score",
    "inverse_bottom_retention",
    "blue_centroid_height",
    "blue_area_fraction",
    "ntc_normalized_score",
    "liquid_B_ratio",
    "mask_based_release_score",
    "area_balanced_release_score",
    "valid_liquid_blue_density",
    "liquid_blue_area_fraction",
    "liquid_blue_p75",
    "liquid_blue_p90",
    "release_retention_ratio",
    "log_release_retention_ratio",
    "liquid_blue_fraction",
    "area_matched_liquid_hydrogel_blue_ratio",
    "area_matched_liquid_minus_hydrogel_B_ratio",
    "liquid_only_composite_score",
    "hydrogel_referenced_release_score",
    "combined_liquid_release_score",
]

COMPOSITE_DERIVED_COLUMNS = {
    "inverse_bottom_retention",
    "composite_score",
    "composite_score_learned",
    *[f"{name}_norm" for name in COMPOSITE_FEATURES],
}


def add_composite_source_features(table: pd.DataFrame) -> pd.DataFrame:
    """Express bottom retention as its inverse so it can contribute to a release-oriented score."""
    df = table.copy()
    if "bottom_retention_score" in df.columns:
        df["inverse_bottom_retention"] = 1.0 - pd.to_numeric(df["bottom_retention_score"], errors="coerce")
    elif "secondary_raw_score" in df.columns:
        df["inverse_bottom_retention"] = 1.0 - pd.to_numeric(df["secondary_raw_score"], errors="coerce")
    return df


def _mean_for_mask(df: pd.DataFrame, column: str, mask: pd.Series) -> float:
    """Calculate a feature's mean over anchor rows after numeric coercion."""
    values = pd.to_numeric(df.loc[mask, column], errors="coerce").dropna()
    return float(values.mean()) if not values.empty else np.nan


def _anchor_masks(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Resolve NTC and target anchors from binary labels and assay-role fallbacks."""
    index = df.index
    ntc_mask = pd.Series(False, index=index)
    target_mask = pd.Series(False, index=index)

    if "target_label" in df.columns:
        labels = pd.to_numeric(df["target_label"], errors="coerce")
        ntc_mask = labels == 0
        target_mask = labels == 1

    if "role" in df.columns:
        roles = df["role"].fillna("").astype(str)
        ntc_mask = ntc_mask | roles.eq("NTC")
        if not target_mask.any():
            strong_positive = roles.eq("Strong Positive Control")
            if strong_positive.any():
                target_mask = strong_positive
            else:
                target_mask = roles.eq("Standard / Calibration")

    return ntc_mask, target_mask


def fit_composite_score_spec(
    table: pd.DataFrame,
    feature_names: list[str] | None = None,
) -> dict:
    """Fit per-feature NTC/target anchors, reject degenerate ranges, and assign equal initial weights."""
    df = add_composite_source_features(table)
    ntc_mask, target_mask = _anchor_masks(df)
    feature_names = feature_names or COMPOSITE_FEATURES
    feature_specs = []

    for feature in feature_names:
        if feature not in df.columns:
            continue
        ntc_mean = _mean_for_mask(df, feature, ntc_mask)
        target_mean = _mean_for_mask(df, feature, target_mask)
        denom = target_mean - ntc_mean
        if not np.isfinite(ntc_mean) or not np.isfinite(target_mean) or abs(denom) <= 1e-12:
            continue
        feature_specs.append(
            {
                "feature": feature,
                "ntc_mean": ntc_mean,
                "target_mean": target_mean,
                "denominator": denom,
                "weight": 1.0,
            }
        )

    if feature_specs:
        equal_weight = 1.0 / len(feature_specs)
        for spec in feature_specs:
            spec["weight"] = equal_weight

    return {
        "version": 1,
        "normalization": "(feature - mean_NTC) / (mean_Target - mean_NTC)",
        "features": feature_specs,
        "score_column": "composite_score",
    }


def apply_composite_score(
    table: pd.DataFrame,
    composite_spec: dict | None = None,
    prefer_table_anchors: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Apply saved anchors and combine available normalized values using their absolute weight sum."""
    df = add_composite_source_features(table)
    spec = fit_composite_score_spec(df) if composite_spec is None or prefer_table_anchors else composite_spec
    feature_specs = spec.get("features", [])
    score_column = spec.get("score_column", "composite_score")

    usable = []
    for feature_spec in feature_specs:
        feature = feature_spec.get("feature", "")
        if feature not in df.columns:
            continue
        ntc_mean = float(feature_spec.get("ntc_mean", np.nan))
        denom = float(feature_spec.get("denominator", np.nan))
        if not np.isfinite(ntc_mean) or not np.isfinite(denom) or abs(denom) <= 1e-12:
            continue
        norm_col = f"{feature}_norm"
        df[norm_col] = (pd.to_numeric(df[feature], errors="coerce") - ntc_mean) / denom
        usable.append((norm_col, float(feature_spec.get("weight", 1.0))))

    if usable:
        score = pd.Series(0.0, index=df.index)
        weight_sum = pd.Series(0.0, index=df.index)
        for norm_col, weight in usable:
            values = pd.to_numeric(df[norm_col], errors="coerce")
            present = values.notna()
            score.loc[present] += values.loc[present] * weight
            weight_sum.loc[present] += abs(weight)
        df[score_column] = score / weight_sum.replace(0.0, np.nan)
    else:
        df[score_column] = np.nan

    return df, spec
