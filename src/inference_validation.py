"""Check measurement availability without fitting or changing scientific features.

These are structural checks, not newly estimated clinical acceptance thresholds.
Advisory upper/lower-band geometry flags do not automatically invalidate a tube.
"""

import numpy as np
import pandas as pd

from src.mask_scoring import MASK_DIAGNOSTIC_FEATURES


def measurement_issues(table: pd.DataFrame, feature_columns: list[str]) -> pd.Series:
    """Return a reason per unusable tube; empty strings identify eligible rows."""
    issues = pd.Series("", index=table.index, dtype=object)
    for column in ["tube_body_area", "hydrogel_area", "valid_liquid_area"]:
        values = pd.to_numeric(table.get(column, pd.Series(np.nan, index=table.index)), errors="coerce")
        issues.loc[~np.isfinite(values) | values.le(0)] += f"Missing or empty {column}; "
    required = ["liquid_LAB_L_mean", "liquid_LAB_A_mean", "liquid_LAB_B_mean",
                "valid_liquid_blue_density", "hydrogel_blue_density"]
    values = table.reindex(columns=required).apply(pd.to_numeric, errors="coerce")
    issues.loc[~np.isfinite(values).all(axis=1)] += "Required primary measurement is unavailable; "
    inputs = table.reindex(columns=feature_columns).apply(pd.to_numeric, errors="coerce")
    issues.loc[np.isinf(inputs).any(axis=1)] += "Non-finite model input; "
    return issues.str.rstrip("; ")


def validate_control_measurements(table: pd.DataFrame, issues: pd.Series) -> None:
    """Require measured same-strip anchors; retain the existing per-feature zero-range fallback."""
    for _, group in table.groupby("strip_uid", dropna=False):
        anchors = []
        for role in ["NTC", "Strong Positive Control"]:
            controls = group[group["role"].eq(role)]
            if controls.empty:
                raise ValueError(f"Missing required control: {role}.")
            if issues.loc[controls.index].ne("").any():
                raise ValueError(f"Invalid {role} measurements; correct masks or exclude/reassign the control.")
            values = controls.reindex(columns=MASK_DIAGNOSTIC_FEATURES).apply(pd.to_numeric, errors="coerce")
            if not np.isfinite(values).all().all():
                raise ValueError(f"Unavailable normalization component in {role}; inference blocked.")
            anchors.append(values.mean())
        if (anchors[1] - anchors[0]).abs().le(1e-12).all():
            raise ValueError("Controls have no measurable contrast in any normalization component.")
