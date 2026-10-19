"""Convert existing ROI records for storage compatibility.

These adapters allow old local tables to be synchronized without exposing a
separate rectangular-ROI analysis screen."""

from __future__ import annotations

from src.roi_manager import template_to_tube_body_mask_spec
import pandas as pd


def roi_rect_dict(row: pd.Series | dict, prefix: str) -> dict | None:
    """Serialize a named template rectangle into the dictionary expected by database storage."""
    data = row.to_dict() if isinstance(row, pd.Series) else row
    fields = [f"{prefix}_x1_frac", f"{prefix}_y1_frac", f"{prefix}_x2_frac", f"{prefix}_y2_frac"]
    values = []
    for field in fields:
        try:
            values.append(float(data.get(field)))
        except (TypeError, ValueError):
            return None
    if values[2] <= values[0] or values[3] <= values[1]:
        return None
    return {"x1_frac": values[0], "y1_frac": values[1], "x2_frac": values[2], "y2_frac": values[3]}


def tube_body_mask_dict(row: pd.Series | dict) -> dict | None:
    """Serialize the current tube-body specification for database persistence."""
    spec = template_to_tube_body_mask_spec(row)
    if spec is None:
        return None
    return spec
