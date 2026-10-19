"""Normalize mask-derived color features within each strip.

NTC means center each feature. A usable strong-positive control additionally
scales its dynamic range; degenerate anchors fall back to centering. Available
components are averaged into liquid-only and hydrogel-referenced scores."""

from __future__ import annotations

import numpy as np
import pandas as pd


LIQUID_ONLY_FEATURES = [
    "valid_liquid_blue_density",
    "liquid_B_ratio",
    "liquid_blue_area_fraction",
    "liquid_deltaE_vs_NTC",
    "liquid_blue_p50",
    "liquid_blue_p75",
    "liquid_blue_p90",
]

HYDROGEL_REFERENCED_FEATURES = [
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
]

MASK_DIAGNOSTIC_FEATURES = LIQUID_ONLY_FEATURES + HYDROGEL_REFERENCED_FEATURES
MASK_COMPOSITE_COLUMNS = [
    "liquid_only_composite_score",
    "hydrogel_referenced_release_score",
    "combined_liquid_release_score",
]


def _role_mask(df: pd.DataFrame, role: str) -> pd.Series:
    """Select a named assay role, returning an all-false mask when the role column is absent."""
    if "role" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["role"].fillna("").astype(str).eq(role)


def _target_mask(df: pd.DataFrame, target: int) -> pd.Series:
    """Coerce target labels to numbers and select the requested binary class."""
    if "target_label" not in df.columns:
        return pd.Series(False, index=df.index)
    return pd.to_numeric(df["target_label"], errors="coerce").eq(target)


def _mean(df: pd.DataFrame, mask: pd.Series, column: str) -> float:
    """Compute a numeric feature mean over selected rows, returning NaN if unavailable."""
    if column not in df.columns:
        return np.nan
    values = pd.to_numeric(df.loc[mask, column], errors="coerce").dropna()
    return float(values.mean()) if not values.empty else np.nan


def _delta_e_to_anchor(df: pd.DataFrame, anchor_l: float, anchor_a: float, anchor_b: float) -> pd.Series:
    """Measure each liquid Lab vector's Euclidean distance from the NTC mean vector."""
    cols = ["liquid_LAB_L_mean", "liquid_LAB_A_mean", "liquid_LAB_B_mean"]
    if not all(column in df.columns for column in cols) or not np.isfinite([anchor_l, anchor_a, anchor_b]).all():
        return pd.Series(np.nan, index=df.index)
    values = df[cols].apply(pd.to_numeric, errors="coerce")
    anchor = np.asarray([anchor_l, anchor_a, anchor_b], dtype=float)
    distance = ((values - anchor) ** 2).sum(axis=1, min_count=3) ** 0.5
    return distance.where(np.isfinite(values).all(axis=1))


def apply_mask_composite_scores(table: pd.DataFrame, use_strong_positive: bool = True) -> pd.DataFrame:
    """Center each strip on its NTCs, optionally scale by strong positives, and average available features."""
    if table.empty:
        return table.copy()
    df = table.copy()
    if "strip_uid" not in df.columns:
        df["strip_uid"] = "single_strip"
    for column in MASK_COMPOSITE_COLUMNS:
        df[column] = np.nan
    df["mask_composite_normalization"] = ""

    for strip_uid, group in df.groupby(df["strip_uid"].fillna("").astype(str), dropna=False):
        idx = group.index
        # Controls are resolved within a strip, never pooled across strip IDs here.
        ntc = _role_mask(group, "NTC") | _target_mask(group, 0)
        if not ntc.any():
            continue
        ntc_l = _mean(group, ntc, "liquid_LAB_L_mean")
        ntc_a = _mean(group, ntc, "liquid_LAB_A_mean")
        ntc_b = _mean(group, ntc, "liquid_LAB_B_mean")
        df.loc[idx, "liquid_deltaE_vs_NTC"] = _delta_e_to_anchor(group, ntc_l, ntc_a, ntc_b)
        group = df.loc[idx].copy()

        strong_positive = _role_mask(group, "Strong Positive Control")
        use_sp = bool(use_strong_positive and strong_positive.any())
        anchor_target = strong_positive if use_sp else pd.Series(False, index=group.index)

        component_norms: dict[str, pd.Series] = {}
        for feature in MASK_DIAGNOSTIC_FEATURES:
            if feature not in group.columns:
                continue
            values = pd.to_numeric(group[feature], errors="coerce")
            ntc_mean = _mean(group, ntc.reindex(group.index, fill_value=False), feature)
            if not np.isfinite(ntc_mean):
                continue
            if use_sp:
                target_mean = _mean(group, anchor_target, feature)
                denom = target_mean - ntc_mean
                if np.isfinite(target_mean) and abs(denom) > 1e-12:
                    norm = (values - ntc_mean) / denom
                    df.loc[idx, f"{feature}_mask_norm"] = norm
                    component_norms[feature] = norm
                    continue
            # A missing or zero control range falls back to an unscaled NTC delta.
            norm = values - ntc_mean
            df.loc[idx, f"{feature}_mask_norm"] = norm
            component_norms[feature] = norm

        df.loc[idx, "mask_composite_normalization"] = "NTC_to_StrongPositive" if use_sp else "NTC_centered"

        def _average(features: list[str]) -> pd.Series:
            columns = [component_norms[feature] for feature in features if feature in component_norms]
            if not columns:
                return pd.Series(np.nan, index=idx)
            return pd.concat(columns, axis=1).mean(axis=1, skipna=True)

        liquid_score = _average(LIQUID_ONLY_FEATURES)
        ref_score = _average(HYDROGEL_REFERENCED_FEATURES)
        df.loc[idx, "liquid_only_composite_score"] = liquid_score
        df.loc[idx, "hydrogel_referenced_release_score"] = ref_score
        df.loc[idx, "combined_liquid_release_score"] = pd.concat([liquid_score, ref_score], axis=1).mean(axis=1, skipna=True)

    return df
