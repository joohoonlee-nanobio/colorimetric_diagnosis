"""Store and edit rectangular ROIs and tube-body polygons.

Fractional coordinates make templates reusable across crop dimensions. Tube
overrides take precedence over strip templates when resolving an effective ROI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from src.metadata_manager import roi_template_id_for_strip, roi_template_id_for_tube


ROI_TEMPLATE_COLUMNS = [
    "roi_template_id",
    "strip_uid",
    "date",
    "group_id",
    "set_id",
    "strip_id",
    "tube_position",
    "scope",
    "liquid_x1_frac",
    "liquid_y1_frac",
    "liquid_x2_frac",
    "liquid_y2_frac",
    "pellet_x1_frac",
    "pellet_y1_frac",
    "pellet_x2_frac",
    "pellet_y2_frac",
    "background_x1_frac",
    "background_y1_frac",
    "background_x2_frac",
    "background_y2_frac",
    "mask_type",
    "mask_coordinates_json",
    "tube_body_top_y_frac",
    "tube_body_bottom_y_frac",
    "tube_body_top_width_frac",
    "tube_body_bottom_width_frac",
    "tube_body_center_x_frac",
    "source_crop_image_path",
]

REQUIRED_ROI_FIELDS = [
    "liquid_x1_frac",
    "liquid_y1_frac",
    "liquid_x2_frac",
    "liquid_y2_frac",
    "pellet_x1_frac",
    "pellet_y1_frac",
    "pellet_x2_frac",
    "pellet_y2_frac",
]

ROI_FIELD_PREFIXES = {
    "Liquid ROI": "liquid",
    "Pellet ROI": "pellet",
    "Background ROI": "background",
}


def load_roi_templates(path: str | Path) -> pd.DataFrame:
    """Read template rows and add fields required for older schema versions."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=ROI_TEMPLATE_COLUMNS)
    df = pd.read_csv(path, dtype={"tube_position": "object"})
    for column in ROI_TEMPLATE_COLUMNS:
        if column not in df.columns:
            df[column] = ""
    return df[ROI_TEMPLATE_COLUMNS]


def save_roi_templates(df: pd.DataFrame, path: str | Path) -> None:
    """Write reusable ROI templates to CSV after ensuring the parent directory exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = df.copy()
    for column in ROI_TEMPLATE_COLUMNS:
        if column not in output.columns:
            output[column] = ""
    output[ROI_TEMPLATE_COLUMNS].to_csv(path, index=False)


def _to_float(value) -> float | None:
    """Convert an optional value to a float with the caller's fallback."""
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def has_required_rois(template: dict | pd.Series | None) -> bool:
    """Check that the template contains usable liquid and pellet rectangles."""
    if template is None:
        return False
    data = template.to_dict() if isinstance(template, pd.Series) else template
    for field in REQUIRED_ROI_FIELDS:
        value = _to_float(data.get(field))
        if value is None:
            return False
    return True


def strip_template_id(date_value, set_id: str, strip_id: str, group_id: str = "", strip_uid: str = "") -> str:
    """Construct the default ROI-template identifier for one strip."""
    return roi_template_id_for_strip(date_value, set_id, strip_id, group_id=group_id, strip_uid=strip_uid)


def tube_template_id(
    date_value,
    set_id: str,
    strip_id: str,
    tube_position: int,
    group_id: str = "",
    strip_uid: str = "",
) -> str:
    """Construct an ROI override identifier for one tube."""
    return roi_template_id_for_tube(
        date_value,
        set_id,
        strip_id,
        tube_position,
        group_id=group_id,
        strip_uid=strip_uid,
    )


def blank_template(
    date_value,
    set_id: str,
    strip_id: str,
    crop_image_path: str = "",
    group_id: str = "",
    strip_uid: str = "",
) -> dict:
    """Initialize a template record with identity metadata and empty ROI fields."""
    return {
        "roi_template_id": strip_template_id(date_value, set_id, strip_id, group_id=group_id, strip_uid=strip_uid),
        "strip_uid": strip_uid,
        "date": str(date_value),
        "group_id": group_id,
        "set_id": set_id,
        "strip_id": strip_id,
        "tube_position": "",
        "scope": "strip",
        "liquid_x1_frac": "",
        "liquid_y1_frac": "",
        "liquid_x2_frac": "",
        "liquid_y2_frac": "",
        "pellet_x1_frac": "",
        "pellet_y1_frac": "",
        "pellet_x2_frac": "",
        "pellet_y2_frac": "",
        "background_x1_frac": "",
        "background_y1_frac": "",
        "background_x2_frac": "",
        "background_y2_frac": "",
        "mask_type": "",
        "mask_coordinates_json": "",
        "tube_body_top_y_frac": "",
        "tube_body_bottom_y_frac": "",
        "tube_body_top_width_frac": "",
        "tube_body_bottom_width_frac": "",
        "tube_body_center_x_frac": "",
        "source_crop_image_path": crop_image_path,
    }


def get_template_by_id(templates_df: pd.DataFrame, roi_template_id: str) -> dict | None:
    """Find a template row by its stable identifier, or return None."""
    if templates_df.empty or not roi_template_id:
        return None
    matched = templates_df[templates_df["roi_template_id"].astype(str) == str(roi_template_id)]
    if matched.empty:
        return None
    return matched.iloc[-1].to_dict()


def get_strip_template(
    templates_df: pd.DataFrame,
    date_value,
    set_id: str,
    strip_id: str,
    group_id: str = "",
    strip_uid: str = "",
) -> dict | None:
    """Resolve a strip-level template using current and legacy identifier rules."""
    return get_template_by_id(
        templates_df,
        strip_template_id(date_value, set_id, strip_id, group_id=group_id, strip_uid=strip_uid),
    )


def get_effective_template(templates_df: pd.DataFrame, manifest_row: pd.Series | dict) -> dict | None:
    """Prefer a tube override, otherwise use its matching strip template."""
    data = manifest_row.to_dict() if isinstance(manifest_row, pd.Series) else manifest_row
    group_id = str(data.get("group_id", ""))
    strip_uid = str(data.get("strip_uid", ""))
    try:
        position = int(data.get("tube_position", 0))
    except (TypeError, ValueError):
        position = 0
    if position:
        tube_template = get_template_by_id(
            templates_df,
            tube_template_id(
                data.get("date", ""),
                data.get("set_id", ""),
                data.get("strip_id", ""),
                position,
                group_id=group_id,
                strip_uid=strip_uid,
            ),
        )
        if has_required_rois(tube_template):
            return tube_template
    template_id = str(data.get("roi_template_id", ""))
    template = get_template_by_id(templates_df, template_id)
    if has_required_rois(template):
        return template
    return get_strip_template(
        templates_df,
        data.get("date", ""),
        data.get("set_id", ""),
        data.get("strip_id", ""),
        group_id=group_id,
        strip_uid=strip_uid,
    )


def upsert_template(templates_df: pd.DataFrame, template: dict) -> pd.DataFrame:
    """Replace an existing template identifier or append a new row."""
    output = templates_df.copy()
    for column in ROI_TEMPLATE_COLUMNS:
        if column not in output.columns:
            output[column] = ""
        if column not in template:
            template[column] = ""
    output = output[output["roi_template_id"].astype(str) != str(template["roi_template_id"])]
    output = pd.concat([output, pd.DataFrame([template])[ROI_TEMPLATE_COLUMNS]], ignore_index=True)
    return output[ROI_TEMPLATE_COLUMNS]


def rect_from_canvas_json(canvas_json: dict | None, canvas_width: int, canvas_height: int) -> tuple[float, float, float, float] | None:
    """Convert a drawable-canvas rectangle into clipped fractional ROI coordinates."""
    if not canvas_json:
        return None
    objects = canvas_json.get("objects", [])
    rects = [obj for obj in objects if obj.get("type") == "rect"]
    if not rects:
        return None
    obj = rects[-1]
    left = float(obj.get("left", 0.0))
    top = float(obj.get("top", 0.0))
    width = float(obj.get("width", 0.0)) * float(obj.get("scaleX", 1.0))
    height = float(obj.get("height", 0.0)) * float(obj.get("scaleY", 1.0))
    x1 = max(0.0, min(1.0, left / canvas_width))
    y1 = max(0.0, min(1.0, top / canvas_height))
    x2 = max(0.0, min(1.0, (left + width) / canvas_width))
    y2 = max(0.0, min(1.0, (top + height) / canvas_height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def polygon_from_canvas_json(canvas_json: dict | None, canvas_width: int, canvas_height: int) -> list[dict] | None:
    """Read a canvas polygon and convert its vertices to normalized coordinates."""
    if not canvas_json:
        return None
    objects = canvas_json.get("objects", [])
    polygons = [obj for obj in objects if obj.get("type") == "polygon"]
    if not polygons:
        return None
    obj = polygons[-1]
    raw_points = obj.get("points", [])
    if len(raw_points) < 3:
        return None

    def _clamp_point(x_value: float, y_value: float) -> dict:
        return {
            "x_frac": max(0.0, min(1.0, x_value / max(canvas_width, 1))),
            "y_frac": max(0.0, min(1.0, y_value / max(canvas_height, 1))),
        }

    try:
        raw_xy = [(float(point["x"]), float(point["y"])) for point in raw_points]
    except (TypeError, KeyError, ValueError):
        return None

    if all(0 <= x <= canvas_width and 0 <= y <= canvas_height for x, y in raw_xy):
        return [_clamp_point(x, y) for x, y in raw_xy]

    left = float(obj.get("left", 0.0))
    top = float(obj.get("top", 0.0))
    width = float(obj.get("width", 0.0))
    height = float(obj.get("height", 0.0))
    scale_x = float(obj.get("scaleX", 1.0))
    scale_y = float(obj.get("scaleY", 1.0))
    path_offset = obj.get("pathOffset", {}) or {}
    offset_x = float(path_offset.get("x", min(x for x, _ in raw_xy) + width / 2.0))
    offset_y = float(path_offset.get("y", min(y for _, y in raw_xy) + height / 2.0))
    min_x = offset_x - width / 2.0
    min_y = offset_y - height / 2.0
    points = []
    for x_raw, y_raw in raw_xy:
        x = left + (x_raw - min_x) * scale_x
        y = top + (y_raw - min_y) * scale_y
        points.append(_clamp_point(x, y))
    return points


def point_markers_from_canvas_json(canvas_json: dict | None, canvas_width: int, canvas_height: int) -> list[dict] | None:
    """Extract point-marker centers from drawable-canvas objects."""
    if not canvas_json:
        return None
    objects = canvas_json.get("objects", [])
    points = []

    def _clamp_point(x_value: float, y_value: float) -> dict:
        return {
            "x_frac": max(0.0, min(1.0, x_value / max(canvas_width, 1))),
            "y_frac": max(0.0, min(1.0, y_value / max(canvas_height, 1))),
        }

    for obj in objects:
        obj_type = obj.get("type")
        if obj_type not in {"circle", "ellipse"}:
            continue
        try:
            left = float(obj.get("left", 0.0))
            top = float(obj.get("top", 0.0))
            scale_x = float(obj.get("scaleX", 1.0))
            scale_y = float(obj.get("scaleY", 1.0))
            if obj_type == "circle":
                width = 2.0 * float(obj.get("radius", 0.0)) * scale_x
                height = 2.0 * float(obj.get("radius", 0.0)) * scale_y
            else:
                width = 2.0 * float(obj.get("rx", 0.0)) * scale_x
                height = 2.0 * float(obj.get("ry", 0.0)) * scale_y
        except (TypeError, ValueError):
            continue
        if width <= 0 or height <= 0:
            continue
        origin_x = str(obj.get("originX", "left")).lower()
        origin_y = str(obj.get("originY", "top")).lower()
        x = left if origin_x == "center" else left + width / 2.0
        y = top if origin_y == "center" else top + height / 2.0
        points.append(_clamp_point(x, y))
    return points or None


def mask_points_from_canvas_json(canvas_json: dict | None, canvas_width: int, canvas_height: int) -> list[dict] | None:
    """Read usable mask vertices from supported polygon or point canvas objects."""
    return polygon_from_canvas_json(canvas_json, canvas_width, canvas_height) or point_markers_from_canvas_json(
        canvas_json,
        canvas_width,
        canvas_height,
    )


def sort_polygon_points_clockwise(points: list[dict]) -> list[dict]:
    """Order polygon vertices by angle around their centroid."""
    if len(points) < 3:
        return points
    center_x = sum(float(point["x_frac"]) for point in points) / len(points)
    center_y = sum(float(point["y_frac"]) for point in points) / len(points)
    return sorted(
        points,
        key=lambda point: math.atan2(float(point["y_frac"]) - center_y, float(point["x_frac"]) - center_x),
    )


def set_roi_rect(template: dict, roi_name: str, rect: tuple[float, float, float, float]) -> dict:
    """Update one named ROI's normalized rectangle fields in a template record."""
    prefix = ROI_FIELD_PREFIXES[roi_name]
    x1, y1, x2, y2 = rect
    template[f"{prefix}_x1_frac"] = x1
    template[f"{prefix}_y1_frac"] = y1
    template[f"{prefix}_x2_frac"] = x2
    template[f"{prefix}_y2_frac"] = y2
    return template


def set_tube_body_polygon(template: dict, points: list[dict]) -> dict:
    """Serialize reviewed polygon points into the template's tube-mask fields."""
    template["mask_type"] = "polygon"
    template["tube_body_top_y_frac"] = ""
    template["tube_body_bottom_y_frac"] = ""
    template["tube_body_top_width_frac"] = ""
    template["tube_body_bottom_width_frac"] = ""
    template["tube_body_center_x_frac"] = ""
    template["mask_coordinates_json"] = json.dumps(
        {
            "mask_type": "polygon",
            "points": [
                {
                    "x_frac": float(point["x_frac"]),
                    "y_frac": float(point["y_frac"]),
                }
                for point in points
            ],
        },
        sort_keys=True,
    )
    return template


def template_to_fraction_rect(template: dict | pd.Series, prefix: str) -> tuple[float, float, float, float] | None:
    """Read a named rectangle from a template as normalized coordinates."""
    data = template.to_dict() if isinstance(template, pd.Series) else template
    fields = [f"{prefix}_x1_frac", f"{prefix}_y1_frac", f"{prefix}_x2_frac", f"{prefix}_y2_frac"]
    values = [_to_float(data.get(field)) for field in fields]
    if any(value is None for value in values):
        return None
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def set_tube_body_trapezoid(
    template: dict,
    *,
    top_y_frac: float,
    bottom_y_frac: float,
    top_width_frac: float,
    bottom_width_frac: float,
    center_x_frac: float,
) -> dict:
    """Build a trapezoidal tube-body specification from its geometric controls."""
    template["mask_type"] = "trapezoid"
    template["tube_body_top_y_frac"] = float(top_y_frac)
    template["tube_body_bottom_y_frac"] = float(bottom_y_frac)
    template["tube_body_top_width_frac"] = float(top_width_frac)
    template["tube_body_bottom_width_frac"] = float(bottom_width_frac)
    template["tube_body_center_x_frac"] = float(center_x_frac)
    coordinates = {
        "top_y_frac": float(top_y_frac),
        "bottom_y_frac": float(bottom_y_frac),
        "top_width_fraction": float(top_width_frac),
        "bottom_width_fraction": float(bottom_width_frac),
        "center_x_frac": float(center_x_frac),
    }
    template["mask_coordinates_json"] = json.dumps(coordinates, sort_keys=True)
    return template


def clear_tube_body_mask(template: dict) -> dict:
    """Remove stored tube-body geometry from the supplied template."""
    for column in [
        "mask_type",
        "mask_coordinates_json",
        "tube_body_top_y_frac",
        "tube_body_bottom_y_frac",
        "tube_body_top_width_frac",
        "tube_body_bottom_width_frac",
        "tube_body_center_x_frac",
    ]:
        template[column] = ""
    return template


def template_to_tube_body_mask_spec(template: dict | pd.Series | None) -> dict | None:
    """Decode a template's polygon or trapezoid into a mask-generation specification."""
    if template is None:
        return None
    data = template.to_dict() if isinstance(template, pd.Series) else template
    mask_type = str(data.get("mask_type", "")).strip().lower()
    coordinates_text = str(data.get("mask_coordinates_json", "") or "").strip()

    if coordinates_text:
        try:
            coordinates = json.loads(coordinates_text)
        except json.JSONDecodeError:
            coordinates = {}
        if not mask_type:
            mask_type = str(coordinates.get("mask_type", "trapezoid")).strip().lower()
        if mask_type == "trapezoid":
            return {
                "mask_type": "trapezoid",
                "top_y_frac": _to_float(coordinates.get("top_y_frac")),
                "bottom_y_frac": _to_float(coordinates.get("bottom_y_frac")),
                "top_width_fraction": _to_float(coordinates.get("top_width_fraction")),
                "bottom_width_fraction": _to_float(coordinates.get("bottom_width_fraction")),
                "center_x_frac": _to_float(coordinates.get("center_x_frac")),
            }
        if mask_type == "polygon":
            return {
                "mask_type": "polygon",
                "points": coordinates.get("points", []),
            }

    if mask_type != "trapezoid":
        return None
    spec = {
        "mask_type": "trapezoid",
        "top_y_frac": _to_float(data.get("tube_body_top_y_frac")),
        "bottom_y_frac": _to_float(data.get("tube_body_bottom_y_frac")),
        "top_width_fraction": _to_float(data.get("tube_body_top_width_frac")),
        "bottom_width_fraction": _to_float(data.get("tube_body_bottom_width_frac")),
        "center_x_frac": _to_float(data.get("tube_body_center_x_frac")),
    }
    if any(value is None for key, value in spec.items() if key != "mask_type"):
        return None
    return spec
