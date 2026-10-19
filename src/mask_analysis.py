"""Derive liquid scoring regions and interpretable features from masks.

Boolean masks share the resized RGB crop coordinates. The dilated hydrogel
mask is excluded from the tube body before liquid measurements. Area-balanced
and area-matched regions reduce differences in the number of sampled pixels.
Geometry measurements are retained for QC and context."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ANALYSIS_SIZE = (256, 512)  # width, height
MASK_TYPES = [
    "tube_body",
    "hydrogel",
    "hydrogel_exclusion",
    "valid_liquid",
    "central_scoring",
    "upper_candidate",
    "lower_candidate",
    "upper_scoring",
    "lower_scoring",
    "balanced_upper_scoring",
    "balanced_lower_scoring",
]


def ensure_mask_dirs(project_root: str | Path) -> dict[str, Path]:
    """Create folders for resized crops, mask types, and overlays under the given project."""
    root = Path(project_root)
    assets = root / "assets"
    dirs = {
        "analysis_crops": assets / "analysis_crops",
        "mask_overlays": assets / "mask_overlays",
        "masks": assets / "masks",
    }
    for mask_type in MASK_TYPES:
        dirs[mask_type] = assets / "masks" / mask_type
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def analysis_crop_path(project_root: str | Path, sample_id: str) -> Path:
    """Build the standardized analysis-crop filename for one sample."""
    return Path(project_root) / "assets" / "analysis_crops" / f"{sample_id}_analysis.png"


def mask_path(project_root: str | Path, sample_id: str, mask_type: str) -> Path:
    """Build the PNG path for a sample and named mask type."""
    return Path(project_root) / "assets" / "masks" / mask_type / f"{sample_id}_{mask_type}.png"


def overlay_path(project_root: str | Path, sample_id: str) -> Path:
    """Build the mask-overlay filename for one sample."""
    return Path(project_root) / "assets" / "mask_overlays" / f"{sample_id}_mask_overlay.png"


def relative_project_path(path: str | Path, project_root: str | Path) -> str:
    """Store paths relative to the project when possible, preserving external paths otherwise."""
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(project_root).resolve()).as_posix()
    except (OSError, ValueError):
        return path.as_posix()


def resolve_project_path(value: Any, project_root: str | Path) -> Path:
    """Resolve a stored relative path against the supplied project directory."""
    path = Path(str(value))
    return path if path.is_absolute() else Path(project_root) / path


def prepare_analysis_crop(crop_image_path: str | Path, project_root: str | Path, sample_id: str) -> tuple[Path, np.ndarray]:
    """Read and resize a crop, save its analysis PNG, and return the path and RGB array."""
    ensure_mask_dirs(project_root)
    output_path = analysis_crop_path(project_root, sample_id)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(crop_image_path) as image:
        analysis_image = image.convert("RGB").resize(ANALYSIS_SIZE, Image.Resampling.LANCZOS)
    analysis_image.save(output_path)
    return output_path, np.asarray(analysis_image, dtype=np.uint8)


def save_analysis_crop(crop_image_path: str | Path, project_root: str | Path, sample_id: str) -> Path:
    """Write the resized RGB crop used by segmentation and scoring."""
    output_path, _ = prepare_analysis_crop(crop_image_path, project_root, sample_id)
    return output_path


def read_analysis_rgb(path: str | Path) -> np.ndarray:
    """Read an existing analysis image as uint8 RGB without changing its dimensions."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def save_mask_png(mask: np.ndarray, path: str | Path) -> Path:
    """Encode a Boolean mask as a binary grayscale PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(path)
    return path


def load_mask_png(path: str | Path) -> np.ndarray:
    """Decode a saved grayscale mask into a Boolean pixel array."""
    return np.asarray(Image.open(path).convert("L")) > 0


def _cv2():
    """Import OpenCV only when an image-processing operation is requested."""
    import cv2

    return cv2


def _blue_excess(image_rgb: np.ndarray) -> np.ndarray:
    """Compute nonnegative blue excess as max(0, B - (R + G) / 2)."""
    image = image_rgb.astype(np.float32)
    r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    return np.maximum(0.0, b - (r + g) / 2.0)


def _relative_blue_maps(image_rgb: np.ndarray, context_mask: np.ndarray) -> dict[str, np.ndarray | float]:
    """Normalize blue excess by RGB intensity and standardize it against the context median and spread."""
    image = image_rgb.astype(np.float32)
    r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    total_rgb = np.maximum(r + g + b, 1.0)
    blue_excess = np.maximum(0.0, b - (r + g) / 2.0)
    blue_excess_ratio = blue_excess / total_rgb
    b_ratio = b / total_rgb
    context = context_mask & np.isfinite(blue_excess_ratio)
    if not context.any():
        context = np.isfinite(blue_excess_ratio)
    values = blue_excess_ratio[context]
    if values.size:
        median = float(np.median(values))
        q25, q75 = np.percentile(values, [25, 75])
        scale = float((q75 - q25) / 1.349)
        if not np.isfinite(scale) or scale < 1e-6:
            scale = float(np.std(values))
    else:
        median = 0.0
        scale = 1.0
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    relative_blue_z = (blue_excess_ratio - median) / scale
    return {
        "blue_excess": blue_excess,
        "blue_excess_ratio": blue_excess_ratio,
        "B_ratio": b_ratio,
        "relative_blue_z": relative_blue_z.astype(np.float32),
        "context_median_blue_excess_ratio": median,
        "context_scale_blue_excess_ratio": scale,
    }


def _safe_density(values: np.ndarray, mask: np.ndarray) -> float:
    """Divide integrated signal by pixel count with protection against an empty area."""
    return float(values[mask].sum() / max(int(mask.sum()), 1)) if mask.any() else np.nan


def _mean_rgb(image_rgb: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    """Average RGB channels over the selected image pixels."""
    if not mask.any():
        return np.nan, np.nan, np.nan
    values = image_rgb[mask].astype(np.float32)
    return tuple(float(value) for value in values.mean(axis=0))


def _b_ratio(image_rgb: np.ndarray, mask: np.ndarray) -> float:
    """Compute the blue-channel share of total RGB intensity."""
    r, g, b = _mean_rgb(image_rgb, mask)
    total = r + g + b
    return float(b / total) if np.isfinite(total) and total > 0 else np.nan


def _mean_lab(image_rgb: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    """Convert RGB pixels to OpenCV Lab and summarize the selected region."""
    lab = _cv2().cvtColor(image_rgb, _cv2().COLOR_RGB2LAB).astype(np.float32)
    return _mean_lab_values(lab, mask)


def _mean_lab_values(lab: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    """Average selected Lab pixels, using NaN values for an empty selection."""
    if not mask.any():
        return np.nan, np.nan, np.nan
    values = lab[mask]
    return tuple(float(value) for value in values.mean(axis=0))


def _delta_e(lab_a: tuple[float, float, float], lab_b: tuple[float, float, float]) -> float:
    """Compute Euclidean distance in the stored OpenCV Lab encoding, without rescaling its channels."""
    a = np.asarray(lab_a, dtype=np.float32)
    b = np.asarray(lab_b, dtype=np.float32)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return np.nan
    return float(np.linalg.norm(a - b))


def _default_tube_body_mask(shape: tuple[int, int]) -> np.ndarray:
    """Construct a geometric tube-body fallback in analysis-image coordinates."""
    h, w = shape
    polygon = np.array(
        [
            [int(w * 0.12), int(h * 0.02)],
            [int(w * 0.88), int(h * 0.02)],
            [int(w * 0.68), int(h * 0.98)],
            [int(w * 0.32), int(h * 0.98)],
        ],
        dtype=np.int32,
    )
    mask = np.zeros(shape, dtype=np.uint8)
    _cv2().fillPoly(mask, [polygon], 1)
    return mask.astype(bool)


def tube_body_mask_from_spec(shape: tuple[int, int], spec: dict | None) -> np.ndarray:
    """Rasterize a supplied tube-body geometry or use the default shape."""
    if not spec:
        return _default_tube_body_mask(shape)
    h, w = shape
    cv2 = _cv2()
    mask_type = str(spec.get("mask_type", "")).lower()
    mask = np.zeros(shape, dtype=np.uint8)
    if mask_type == "polygon":
        points = spec.get("points", [])
        if len(points) >= 3:
            polygon = np.array(
                [
                    [
                        int(np.clip(float(point["x_frac"]) * w, 0, w - 1)),
                        int(np.clip(float(point["y_frac"]) * h, 0, h - 1)),
                    ]
                    for point in points
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [polygon], 1)
            return mask.astype(bool)
    top_y = float(spec.get("top_y_frac", 0.02))
    bottom_y = float(spec.get("bottom_y_frac", 0.98))
    top_width = float(spec.get("top_width_fraction", 0.82))
    bottom_width = float(spec.get("bottom_width_fraction", 0.34))
    center_x = float(spec.get("center_x_frac", 0.50))
    y_top = int(np.clip(top_y * h, 0, h - 1))
    y_bottom = int(np.clip(bottom_y * h, y_top + 1, h - 1))
    x_center = center_x * w
    top_half = top_width * w / 2.0
    bottom_half = bottom_width * w / 2.0
    polygon = np.array(
        [
            [int(np.clip(x_center - top_half, 0, w - 1)), y_top],
            [int(np.clip(x_center + top_half, 0, w - 1)), y_top],
            [int(np.clip(x_center + bottom_half, 0, w - 1)), y_bottom],
            [int(np.clip(x_center - bottom_half, 0, w - 1)), y_bottom],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [polygon], 1)
    return mask.astype(bool)


def polygon_points_to_mask(shape: tuple[int, int], points: list[dict]) -> np.ndarray:
    """Fill a polygon into a Boolean image mask after coordinate conversion."""
    if len(points) < 3:
        return np.zeros(shape, dtype=bool)
    h, w = shape
    polygon = np.array(
        [
            [
                int(np.clip(float(point["x_frac"]) * w, 0, w - 1)),
                int(np.clip(float(point["y_frac"]) * h, 0, h - 1)),
            ]
            for point in points
        ],
        dtype=np.int32,
    )
    mask = np.zeros(shape, dtype=np.uint8)
    _cv2().fillPoly(mask, [polygon], 1)
    return mask.astype(bool)


def auto_hydrogel_mask(
    image_rgb: np.ndarray,
    tube_body_mask: np.ndarray,
    threshold_factor: float = 1.0,
    min_area_px: int = 80,
) -> tuple[np.ndarray, dict]:
    """Estimate a hydrogel region from color and geometry and return segmentation QC metadata."""
    cv2 = _cv2()
    blue_maps = _relative_blue_maps(image_rgb, tube_body_mask)
    blue = blue_maps["blue_excess"]
    blue_ratio = blue_maps["blue_excess_ratio"]
    relative_blue = blue_maps["relative_blue_z"]
    values = relative_blue[tube_body_mask]
    if values.size == 0:
        return np.zeros(tube_body_mask.shape, dtype=bool), {
            "weak_hydrogel_signal": True,
            "threshold": None,
            "threshold_mode": "relative_blue_excess_ratio_zscore",
        }
    threshold = max(0.25, float(threshold_factor))
    candidate = ((relative_blue >= threshold) & tube_body_mask).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel, iterations=1)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel, iterations=2)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    output = np.zeros_like(candidate, dtype=bool)
    component_rows = []
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < int(min_area_px):
            continue
        component_mask = labels == label
        mean_blue = float(blue[component_mask].mean()) if component_mask.any() else 0.0
        mean_blue_ratio = float(blue_ratio[component_mask].mean()) if component_mask.any() else 0.0
        mean_relative_blue = float(relative_blue[component_mask].mean()) if component_mask.any() else 0.0
        if mean_relative_blue < threshold:
            continue
        output |= component_mask
        component_rows.append(
            {
                "area": area,
                "mean_blue_excess": mean_blue,
                "mean_blue_excess_ratio": mean_blue_ratio,
                "mean_relative_blue_z": mean_relative_blue,
                "centroid_x": float(centroids[label][0] / max(image_rgb.shape[1] - 1, 1)),
                "centroid_y": float(centroids[label][1] / max(image_rgb.shape[0] - 1, 1)),
            }
        )
    metadata = {
        "threshold": threshold,
        "threshold_mode": "relative_blue_excess_ratio_zscore",
        "context_median_blue_excess_ratio": blue_maps["context_median_blue_excess_ratio"],
        "context_scale_blue_excess_ratio": blue_maps["context_scale_blue_excess_ratio"],
        "component_count": len(component_rows),
        "components": component_rows,
        "weak_hydrogel_signal": len(component_rows) == 0,
    }
    return output, metadata


def derive_scoring_masks(
    tube_body_mask: np.ndarray,
    hydrogel_mask: np.ndarray,
    *,
    central_width_fraction: float = 0.50,
    upper_y_range: tuple[float, float] = (0.30, 0.50),
    lower_y_range: tuple[float, float] = (0.55, 0.75),
    hydrogel_dilation_px: int = 8,
    min_area_px: int = 200,
    use_area_balancing: bool = True,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Exclude dilated hydrogel pixels from the tube and derive central, upper, and lower scoring masks."""
    cv2 = _cv2()
    h, w = tube_body_mask.shape
    dilation_px = max(0, int(hydrogel_dilation_px))
    # Expand the hydrogel exclusion to avoid measuring boundary/mixed pixels.
    if dilation_px:
        kernel = np.ones((dilation_px, dilation_px), np.uint8)
        hydrogel_exclusion = cv2.dilate(hydrogel_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    else:
        hydrogel_exclusion = hydrogel_mask.astype(bool)
    valid_liquid = tube_body_mask & ~hydrogel_exclusion
    # Restrict upper/lower measurements to a central horizontal band of the tube.
    central_width_fraction = float(np.clip(central_width_fraction, 0.05, 1.0))
    x1 = int(round((0.5 - central_width_fraction / 2.0) * w))
    x2 = int(round((0.5 + central_width_fraction / 2.0) * w))
    central = np.zeros_like(tube_body_mask, dtype=bool)
    central[:, max(0, x1) : min(w, x2)] = True
    central_tube = tube_body_mask & central
    central_valid = valid_liquid & central

    def _band(y_range: tuple[float, float]) -> np.ndarray:
        top = int(np.clip(round(y_range[0] * h), 0, h - 1))
        bottom = int(np.clip(round(y_range[1] * h), top + 1, h))
        mask = np.zeros_like(tube_body_mask, dtype=bool)
        mask[top:bottom, :] = True
        return mask

    upper_band = _band(upper_y_range)
    lower_band = _band(lower_y_range)
    upper_candidate = upper_band & tube_body_mask
    lower_candidate = lower_band & tube_body_mask
    upper_base = upper_candidate & central
    lower_base = lower_candidate & central
    upper = upper_base & ~hydrogel_exclusion
    lower = lower_base & ~hydrogel_exclusion
    balanced_upper = upper.copy()
    balanced_lower = lower.copy()
    area_balance_scale = np.nan
    # Balance pixel counts before comparing upper and lower blue-signal density.
    if use_area_balancing:
        balanced_upper, balanced_lower, area_balance_scale = _area_balanced_upper_lower_masks(
            upper_valid=upper,
            lower_valid=lower,
            upper_base=upper_base,
            lower_base=lower_base,
            tube_body_mask=tube_body_mask,
            hydrogel_exclusion=hydrogel_exclusion,
        )
    flags = []
    if int(valid_liquid.sum()) < min_area_px:
        flags.append("insufficient_valid_scoring_area")
    if int(upper.sum()) < min_area_px:
        flags.append("insufficient_upper_area")
    if int(lower.sum()) < min_area_px:
        flags.append("insufficient_lower_area")
    if int(balanced_upper.sum()) < min_area_px or int(balanced_lower.sum()) < min_area_px:
        flags.append("insufficient_area_balanced_scoring_area")
    upper_overlap = int((hydrogel_mask & upper_candidate).sum())
    lower_overlap = int((hydrogel_mask & lower_candidate).sum())
    if upper_overlap / max(int(upper_candidate.sum()), 1) > 0.05:
        flags.append("large_hydrogel_overlap_upper_region")
    if lower_overlap / max(int(lower_candidate.sum()), 1) > 0.05:
        flags.append("large_hydrogel_overlap_lower_region")
    if not hydrogel_mask.any():
        flags.append("missing_hydrogel_mask")
    return {
        "tube_body": tube_body_mask,
        "hydrogel": hydrogel_mask,
        "hydrogel_exclusion": hydrogel_exclusion,
        "valid_liquid": valid_liquid,
        "central_scoring": central_tube,
        "central_valid_liquid": central_valid,
        "upper_candidate": upper_candidate,
        "lower_candidate": lower_candidate,
        "upper_scoring": upper,
        "lower_scoring": lower,
        "balanced_upper_scoring": balanced_upper,
        "balanced_lower_scoring": balanced_lower,
        "area_balance_scale": area_balance_scale,
    }, flags


def _area_balanced_upper_lower_masks(
    *,
    upper_valid: np.ndarray,
    lower_valid: np.ndarray,
    upper_base: np.ndarray,
    lower_base: np.ndarray,
    tube_body_mask: np.ndarray,
    hydrogel_exclusion: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Choose equal-area upper and lower scoring regions within valid liquid."""
    base_upper_area = int(upper_base.sum())
    base_lower_area = int(lower_base.sum())
    valid_upper_area = int(upper_valid.sum())
    valid_lower_area = int(lower_valid.sum())
    if min(base_upper_area, base_lower_area, valid_upper_area, valid_lower_area) <= 0:
        return np.zeros_like(upper_valid, dtype=bool), np.zeros_like(lower_valid, dtype=bool), 0.0
    scale = min(valid_upper_area / base_upper_area, valid_lower_area / base_lower_area)
    target_upper_area = max(1, min(valid_upper_area, int(round(base_upper_area * scale))))
    target_lower_area = max(1, min(valid_lower_area, int(round(base_lower_area * scale))))
    return (
        _select_best_scoring_pixels(upper_valid, target_upper_area, upper_base, tube_body_mask, hydrogel_exclusion),
        _select_best_scoring_pixels(lower_valid, target_lower_area, lower_base, tube_body_mask, hydrogel_exclusion),
        float(scale),
    )


def _select_best_scoring_pixels(
    valid_mask: np.ndarray,
    target_area: int,
    base_mask: np.ndarray,
    tube_body_mask: np.ndarray,
    hydrogel_exclusion: np.ndarray,
) -> np.ndarray:
    """Rank candidate pixels by spatial preference and retain the requested count."""
    target_area = int(max(0, min(target_area, int(valid_mask.sum()))))
    output = np.zeros_like(valid_mask, dtype=bool)
    if target_area <= 0:
        return output
    ys, xs = np.where(valid_mask)
    if ys.size <= target_area:
        return valid_mask.copy()
    h, w = valid_mask.shape
    cv2 = _cv2()
    tube_distance = cv2.distanceTransform(tube_body_mask.astype(np.uint8), cv2.DIST_L2, 3)
    hydrogel_distance = cv2.distanceTransform((~hydrogel_exclusion).astype(np.uint8), cv2.DIST_L2, 3)
    band_ys = np.where(base_mask)[0]
    band_center_y = float(band_ys.mean()) if band_ys.size else float(ys.mean())
    edge_score = tube_distance[ys, xs] / max(float(tube_distance.max()), 1.0)
    hydrogel_score = hydrogel_distance[ys, xs] / max(float(hydrogel_distance.max()), 1.0)
    y_center_score = 1.0 - np.minimum(np.abs(ys - band_center_y) / max(float(h), 1.0), 1.0)
    x_center_score = 1.0 - np.minimum(np.abs(xs - (w - 1) / 2.0) / max(float(w) / 2.0, 1.0), 1.0)
    priority = 4.0 * hydrogel_score + 2.0 * edge_score + 1.5 * y_center_score + 0.5 * x_center_score
    order = np.lexsort((xs, ys, -priority))
    chosen = order[:target_area]
    output[ys[chosen], xs[chosen]] = True
    return output


def _select_area_matched_liquid_mask(
    valid_liquid_mask: np.ndarray,
    hydrogel_mask: np.ndarray,
    tube_body_mask: np.ndarray,
    hydrogel_exclusion: np.ndarray,
) -> np.ndarray:
    """Select valid-liquid pixels with a target area matched to the hydrogel reference."""
    target_area = min(int(valid_liquid_mask.sum()), int(hydrogel_mask.sum()))
    if target_area <= 0:
        return np.zeros_like(valid_liquid_mask, dtype=bool)
    return _select_best_scoring_pixels(
        valid_liquid_mask,
        target_area,
        valid_liquid_mask,
        tube_body_mask,
        hydrogel_exclusion,
    )


def compute_mask_features(image_rgb: np.ndarray, masks: dict[str, np.ndarray], qc_flags: list[str] | None = None) -> dict:
    """Measure color, blue-release, retention, and QC features from aligned RGB and Boolean masks."""
    eps = 1e-9
    blue = _blue_excess(image_rgb)
    tube = masks["tube_body"]
    hydrogel = masks["hydrogel"]
    valid = masks["valid_liquid"]
    upper = masks["upper_scoring"]
    lower = masks["lower_scoring"]
    balanced_upper = masks.get("balanced_upper_scoring", upper)
    balanced_lower = masks.get("balanced_lower_scoring", lower)
    tube_area = int(tube.sum())
    hydrogel_area = int(hydrogel.sum())
    valid_area = int(valid.sum())
    upper_candidate_area = int(masks.get("upper_candidate", upper).sum())
    lower_candidate_area = int(masks.get("lower_candidate", lower).sum())
    upper_area = int(upper.sum())
    lower_area = int(lower.sum())
    final_upper_area = int(balanced_upper.sum())
    final_lower_area = int(balanced_lower.sum())
    upper_signal = float(blue[upper].sum()) if upper.any() else 0.0
    lower_signal = float(blue[lower].sum()) if lower.any() else 0.0
    balanced_upper_signal = float(blue[balanced_upper].sum()) if balanced_upper.any() else 0.0
    balanced_lower_signal = float(blue[balanced_lower].sum()) if balanced_lower.any() else 0.0
    upper_density = upper_signal / max(upper_area, 1)
    lower_density = lower_signal / max(lower_area, 1)
    balanced_upper_density = balanced_upper_signal / max(final_upper_area, 1)
    balanced_lower_density = balanced_lower_signal / max(final_lower_area, 1)
    valid_liquid_blue_signal = float(blue[valid].sum()) if valid.any() else 0.0
    hydrogel_blue_signal = float(blue[hydrogel].sum()) if hydrogel.any() else 0.0
    valid_liquid_blue_density = valid_liquid_blue_signal / max(valid_area, 1)
    hydrogel_blue_density = hydrogel_blue_signal / max(hydrogel_area, 1)
    valid_values = blue[valid] if valid.any() else np.array([], dtype=np.float32)
    threshold = max(8.0, float(np.median(valid_values) + np.std(valid_values))) if valid_values.size else np.inf
    blue_positive_pixels = int(((blue > threshold) & valid).sum()) if valid.any() else 0
    liquid_blue_p50 = float(np.percentile(valid_values, 50)) if valid_values.size else np.nan
    liquid_blue_p75 = float(np.percentile(valid_values, 75)) if valid_values.size else np.nan
    liquid_blue_p90 = float(np.percentile(valid_values, 90)) if valid_values.size else np.nan
    liquid_b_ratio = _b_ratio(image_rgb, valid)
    hydrogel_b_ratio = _b_ratio(image_rgb, hydrogel)
    area_matched_liquid = _select_area_matched_liquid_mask(valid, hydrogel, tube, masks.get("hydrogel_exclusion", hydrogel))
    area_matched_liquid_blue_density = _safe_density(blue, area_matched_liquid)
    area_matched_liquid_b_ratio = _b_ratio(image_rgb, area_matched_liquid)
    lab = _cv2().cvtColor(image_rgb, _cv2().COLOR_RGB2LAB).astype(np.float32)
    area_matched_liquid_lab = _mean_lab_values(lab, area_matched_liquid)
    hydrogel_lab = _mean_lab_values(lab, hydrogel)
    liquid_lab = _mean_lab_values(lab, valid)
    if hydrogel.any():
        ys, xs = np.where(hydrogel)
        hydrogel_centroid_x = float(xs.mean() / max(image_rgb.shape[1] - 1, 1))
        hydrogel_centroid_y = float(ys.mean() / max(image_rgb.shape[0] - 1, 1))
        hydrogel_vertical_extent = float((ys.max() - ys.min() + 1) / max(image_rgb.shape[0], 1))
        hydrogel_horizontal_extent = float((xs.max() - xs.min() + 1) / max(image_rgb.shape[1], 1))
    else:
        hydrogel_centroid_x = np.nan
        hydrogel_centroid_y = np.nan
        hydrogel_vertical_extent = np.nan
        hydrogel_horizontal_extent = np.nan
    return {
        "tube_body_area": tube_area,
        "hydrogel_area": hydrogel_area,
        "valid_liquid_area": valid_area,
        "upper_candidate_area": upper_candidate_area,
        "lower_candidate_area": lower_candidate_area,
        "valid_upper_area": upper_area,
        "valid_lower_area": lower_area,
        "final_upper_area": final_upper_area,
        "final_lower_area": final_lower_area,
        "area_balance_scale": masks.get("area_balance_scale", np.nan),
        "insufficient_area_flag": bool(
            qc_flags
            and any(
                flag in set(qc_flags)
                for flag in [
                    "insufficient_valid_scoring_area",
                    "insufficient_upper_area",
                    "insufficient_lower_area",
                    "insufficient_area_balanced_scoring_area",
                ]
            )
        ),
        "upper_scoring_area": upper_area,
        "lower_scoring_area": lower_area,
        "hydrogel_area_fraction": hydrogel_area / max(tube_area, 1),
        "valid_liquid_area_fraction": valid_area / max(tube_area, 1),
        "upper_blue_signal": upper_signal,
        "lower_blue_signal": lower_signal,
        "upper_blue_density": upper_density,
        "lower_blue_density": lower_density,
        "balanced_upper_blue_signal": balanced_upper_signal,
        "balanced_lower_blue_signal": balanced_lower_signal,
        "balanced_upper_blue_density": balanced_upper_density,
        "balanced_lower_blue_density": balanced_lower_density,
        "valid_liquid_blue_signal": valid_liquid_blue_signal,
        "valid_liquid_blue_density": valid_liquid_blue_density,
        "liquid_B_ratio": liquid_b_ratio,
        "liquid_blue_area_fraction": blue_positive_pixels / max(valid_area, 1),
        "liquid_blue_p50": liquid_blue_p50,
        "liquid_blue_p75": liquid_blue_p75,
        "liquid_blue_p90": liquid_blue_p90,
        "liquid_LAB_L_mean": liquid_lab[0],
        "liquid_LAB_A_mean": liquid_lab[1],
        "liquid_LAB_B_mean": liquid_lab[2],
        "hydrogel_blue_signal": hydrogel_blue_signal,
        "hydrogel_blue_density": hydrogel_blue_density,
        "release_retention_ratio": valid_liquid_blue_density / (hydrogel_blue_density + eps),
        "log_release_retention_ratio": float(np.log10((valid_liquid_blue_density + eps) / (hydrogel_blue_density + eps))),
        "liquid_blue_fraction": valid_liquid_blue_signal / (valid_liquid_blue_signal + hydrogel_blue_signal + eps),
        "area_matched_liquid_blue_density": area_matched_liquid_blue_density,
        "area_matched_liquid_hydrogel_blue_ratio": area_matched_liquid_blue_density / (hydrogel_blue_density + eps),
        "area_matched_liquid_B_ratio": area_matched_liquid_b_ratio,
        "hydrogel_B_ratio": hydrogel_b_ratio,
        "area_matched_liquid_minus_hydrogel_B_ratio": area_matched_liquid_b_ratio - hydrogel_b_ratio,
        "deltaE_area_matched_liquid_vs_hydrogel": _delta_e(area_matched_liquid_lab, hydrogel_lab),
        "mask_based_release_score": upper_density / (upper_density + lower_density + eps),
        "area_balanced_release_score": balanced_upper_density / (balanced_upper_density + balanced_lower_density + eps),
        "upper_lower_density_ratio": upper_density / (lower_density + eps),
        "mask_valid_blue_area_fraction": blue_positive_pixels / max(valid_area, 1),
        "hydrogel_centroid_x": hydrogel_centroid_x,
        "hydrogel_centroid_y": hydrogel_centroid_y,
        "hydrogel_vertical_extent": hydrogel_vertical_extent,
        "hydrogel_horizontal_extent": hydrogel_horizontal_extent,
        "mask_qc_flags": json.dumps(qc_flags or [], sort_keys=True),
    }


def save_mask_overlay(image_rgb: np.ndarray, masks: dict[str, np.ndarray], output_path: str | Path) -> Path:
    """Draw mask boundaries and scoring regions on an RGB crop for visual review."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base = Image.fromarray(image_rgb).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    alpha = np.zeros((image_rgb.shape[0], image_rgb.shape[1], 4), dtype=np.uint8)
    colors = {
        "valid_liquid": (0, 210, 120, 65),
        "hydrogel_exclusion": (255, 165, 0, 80),
        "hydrogel": (255, 60, 60, 155),
    }
    for name, color in colors.items():
        mask = masks.get(name)
        if mask is not None and mask.any():
            alpha[mask] = color
    overlay = Image.alpha_composite(overlay, Image.fromarray(alpha, mode="RGBA"))
    draw = ImageDraw.Draw(overlay)
    cv2 = _cv2()
    outline_colors = {
        "tube_body": (255, 220, 0, 255),
        "valid_liquid": (0, 210, 120, 255),
        "hydrogel": (255, 20, 20, 255),
        "hydrogel_exclusion": (255, 165, 0, 255),
    }
    for name, color in outline_colors.items():
        mask = masks.get(name)
        if mask is None or not mask.any():
            continue
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            points = [(int(point[0][0]), int(point[0][1])) for point in contour]
            if len(points) >= 2:
                draw.line(points + [points[0]], fill=color, width=2)
    legend_items = [
        ("Tube body", (255, 220, 0, 255)),
        ("Valid liquid", (0, 210, 120, 255)),
        ("Hydrogel/pellet", (255, 20, 20, 255)),
        ("Hydrogel exclusion", (255, 165, 0, 255)),
    ]
    x0, y0 = 6, 6
    for index, (label, color) in enumerate(legend_items):
        y = y0 + index * 14
        draw.rectangle([x0, y, x0 + 9, y + 9], fill=color)
        draw.text((x0 + 13, y - 2), label, fill=(255, 255, 255, 255))
    Image.alpha_composite(base, overlay).convert("RGB").save(output_path, quality=95)
    return output_path


def process_auto_masks_for_row(
    row: pd.Series | dict,
    project_root: str | Path,
    tube_body_spec: dict | None,
    *,
    threshold_factor: float = 1.0,
    min_hydrogel_area_px: int = 80,
    central_width_fraction: float = 0.50,
    upper_y_range: tuple[float, float] = (0.30, 0.50),
    lower_y_range: tuple[float, float] = (0.55, 0.75),
    hydrogel_dilation_px: int = 8,
    min_area_px: int = 200,
    use_area_balancing: bool = True,
) -> dict:
    """Generate geometric/color mask proposals, persist PNGs, and measure one sample."""
    data = row.to_dict() if isinstance(row, pd.Series) else dict(row)
    sample_id = str(data["sample_id"])
    crop_path = str(data.get("crop_image_path", ""))
    analysis_path, image_rgb = prepare_analysis_crop(crop_path, project_root, sample_id)
    tube_mask = tube_body_mask_from_spec(image_rgb.shape[:2], tube_body_spec)
    hydrogel_mask, hydrogel_meta = auto_hydrogel_mask(
        image_rgb,
        tube_mask,
        threshold_factor=threshold_factor,
        min_area_px=min_hydrogel_area_px,
    )
    masks, flags = derive_scoring_masks(
        tube_mask,
        hydrogel_mask,
        central_width_fraction=central_width_fraction,
        upper_y_range=upper_y_range,
        lower_y_range=lower_y_range,
        hydrogel_dilation_px=hydrogel_dilation_px,
        min_area_px=min_area_px,
        use_area_balancing=use_area_balancing,
    )
    if hydrogel_meta.get("weak_hydrogel_signal"):
        flags.append("weak_hydrogel_signal")
    outputs = {"analysis_crop_path": analysis_path}
    for mask_type in MASK_TYPES:
        if mask_type in masks:
            outputs[f"{mask_type}_path"] = save_mask_png(masks[mask_type], mask_path(project_root, sample_id, mask_type))
    outputs["overlay_path"] = save_mask_overlay(image_rgb, masks, overlay_path(project_root, sample_id))
    outputs["qc_flags"] = sorted(set(flags))
    outputs["hydrogel_metadata"] = hydrogel_meta
    return outputs


def load_saved_masks_for_sample(
    project_root: str | Path,
    sample_id: str,
    mask_types: list[str] | tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Load available mask types for a sample from its project mask directory."""
    masks = {}
    for mask_type in (MASK_TYPES if mask_types is None else mask_types):
        path = mask_path(project_root, sample_id, mask_type)
        if path.exists():
            masks[mask_type] = load_mask_png(path)
    return masks


def compute_features_for_saved_masks(
    project_root: str | Path,
    sample_id: str,
    *,
    central_width_fraction: float = 0.50,
    upper_y_range: tuple[float, float] = (0.30, 0.50),
    lower_y_range: tuple[float, float] = (0.55, 0.75),
    hydrogel_dilation_px: int = 8,
    min_area_px: int = 200,
    use_area_balancing: bool = True,
    force_rederive_scoring_masks: bool = True,
) -> tuple[dict, dict[str, np.ndarray], Path]:
    """Rebuild scoring regions from saved masks and attach metadata to the feature row."""
    analysis_path = analysis_crop_path(project_root, sample_id)
    image_rgb = read_analysis_rgb(analysis_path)
    required_mask_types = ["tube_body", "hydrogel"] if force_rederive_scoring_masks else MASK_TYPES
    saved = load_saved_masks_for_sample(project_root, sample_id, required_mask_types)
    tube_mask = saved.get("tube_body")
    hydrogel_mask = saved.get("hydrogel")
    flags = []
    if tube_mask is None:
        tube_mask = np.ones(image_rgb.shape[:2], dtype=bool)
        flags.append("missing_tube_body_mask")
    if hydrogel_mask is None:
        hydrogel_mask = np.zeros(image_rgb.shape[:2], dtype=bool)
        flags.append("missing_hydrogel_mask")
    if force_rederive_scoring_masks or any(name not in saved for name in ["valid_liquid", "upper_scoring", "lower_scoring"]):
        masks, derived_flags = derive_scoring_masks(
            tube_mask,
            hydrogel_mask,
            central_width_fraction=central_width_fraction,
            upper_y_range=upper_y_range,
            lower_y_range=lower_y_range,
            hydrogel_dilation_px=hydrogel_dilation_px,
            min_area_px=min_area_px,
            use_area_balancing=use_area_balancing,
        )
        flags.extend(derived_flags)
        for mask_type in [
            "hydrogel_exclusion",
            "valid_liquid",
            "central_scoring",
            "upper_candidate",
            "lower_candidate",
            "upper_scoring",
            "lower_scoring",
            "balanced_upper_scoring",
            "balanced_lower_scoring",
        ]:
            if mask_type in masks:
                save_mask_png(masks[mask_type], mask_path(project_root, sample_id, mask_type))
    else:
        masks = {
            "tube_body": tube_mask,
            "hydrogel": hydrogel_mask,
            "hydrogel_exclusion": saved.get("hydrogel_exclusion", hydrogel_mask),
            "valid_liquid": saved["valid_liquid"],
            "central_scoring": saved.get("central_scoring", saved["valid_liquid"]),
            "upper_candidate": saved.get("upper_candidate", saved["upper_scoring"]),
            "lower_candidate": saved.get("lower_candidate", saved["lower_scoring"]),
            "upper_scoring": saved["upper_scoring"],
            "lower_scoring": saved["lower_scoring"],
            "balanced_upper_scoring": saved.get("balanced_upper_scoring", saved["upper_scoring"]),
            "balanced_lower_scoring": saved.get("balanced_lower_scoring", saved["lower_scoring"]),
        }
    features = compute_mask_features(image_rgb, masks, sorted(set(flags)))
    out_overlay = save_mask_overlay(image_rgb, masks, overlay_path(project_root, sample_id))
    return features, masks, out_overlay


def export_segmentation_dataset(
    project_root: str | Path,
    mask_records: pd.DataFrame,
    manifest_rows: pd.DataFrame,
    output_dir: str | Path,
) -> Path:
    """Export reviewed image/mask pairs and a manifest for segmentation reuse."""
    project_root = Path(project_root)
    output_dir = Path(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    for folder in ["images", "masks_tube_body", "masks_hydrogel", "masks_valid_liquid"]:
        (output_dir / folder).mkdir(parents=True, exist_ok=True)
    eligible_status = {"accepted", "manually_corrected"}
    records = []
    for sample_id, group in mask_records.groupby("sample_id"):
        statuses = set(group["mask_status"].fillna("").astype(str))
        annotations = set(group["annotation_status"].fillna("").astype(str))
        if not (statuses | annotations) & eligible_status:
            continue
        analysis_path_value = analysis_crop_path(project_root, sample_id)
        if not analysis_path_value.exists():
            continue
        shutil.copy2(analysis_path_value, output_dir / "images" / analysis_path_value.name)
        copied = {"sample_id": sample_id, "image": f"images/{analysis_path_value.name}"}
        for mask_type, folder in [
            ("tube_body", "masks_tube_body"),
            ("hydrogel", "masks_hydrogel"),
            ("valid_liquid", "masks_valid_liquid"),
        ]:
            rows = group[group["mask_type"].astype(str) == mask_type]
            if rows.empty:
                continue
            path = resolve_project_path(rows.iloc[0]["mask_path"], project_root)
            if path.exists():
                destination = output_dir / folder / path.name
                shutil.copy2(path, destination)
                copied[mask_type] = f"{folder}/{path.name}"
        if manifest_rows is not None and not manifest_rows.empty:
            matched = manifest_rows[manifest_rows["sample_id"].astype(str) == str(sample_id)]
            if not matched.empty:
                copied.update(
                    {
                        "strip_uid": matched.iloc[0].get("strip_uid", ""),
                        "role": matched.iloc[0].get("role", ""),
                        "target_label": matched.iloc[0].get("target_label", ""),
                    }
                )
        records.append(copied)
    pd.DataFrame(records).to_csv(output_dir / "metadata.csv", index=False)
    return output_dir
