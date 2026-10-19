"""Extract the legacy rectangular-ROI color features.

Crops are resized to a common analysis size, then liquid/pellet ROIs are
intersected with the tube-body mask. Blue excess is max(0, B - (R + G) / 2).
These features provide the retained baseline alongside mask-based analysis."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.image_io import read_rgb, write_bgr
from src.roi_manager import (
    get_effective_template,
    load_roi_templates,
    template_to_fraction_rect,
    template_to_tube_body_mask_spec,
)


TARGET_CROP_SIZE = (256, 512)  # width, height

FEATURE_COLUMNS = [
    "mean_liquid_R",
    "mean_liquid_G",
    "mean_liquid_B",
    "mean_pellet_R",
    "mean_pellet_G",
    "mean_pellet_B",
    "liquid_R_ratio",
    "liquid_G_ratio",
    "liquid_B_ratio",
    "liquid_HSV_S_mean",
    "liquid_HSV_V_mean",
    "liquid_LAB_L_mean",
    "liquid_LAB_A_mean",
    "liquid_LAB_B_mean",
    "total_liquid_blue_signal",
    "total_liquid_blue_signal_per_area",
    "upper_liquid_blue_signal",
    "upper_liquid_blue_signal_per_area",
    "lower_liquid_blue_signal",
    "lower_liquid_blue_signal_per_area",
    "upper_lower_blue_ratio",
    "blue_release_score",
    "blue_centroid_height",
    "blue_area_fraction",
    "pellet_blue_signal",
    "pellet_blue_signal_per_area",
    "pellet_area_fraction",
    "pellet_roi_area_fraction",
    "bottom_retention_score",
    "tube_body_mask_used",
    "effective_liquid_area",
    "effective_pellet_area",
    "effective_liquid_area_fraction",
    "effective_pellet_area_fraction",
    "highlight_fraction",
    "qc_brightness_score",
    "qc_blur_score",
]


def _resize_crop(image_rgb: np.ndarray) -> np.ndarray:
    """Resize a tube crop to the fixed dimensions used by legacy ROI analysis."""
    return cv2.resize(image_rgb, TARGET_CROP_SIZE, interpolation=cv2.INTER_AREA)


def _bounds_from_fraction(
    shape: tuple[int, int],
    rect: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    """Convert normalized ROI coordinates to clipped integer image bounds."""
    h, w = shape
    x1, y1, x2, y2 = rect
    left = int(np.clip(round(x1 * w), 0, w - 1))
    top = int(np.clip(round(y1 * h), 0, h - 1))
    right = int(np.clip(round(x2 * w), left + 1, w))
    bottom = int(np.clip(round(y2 * h), top + 1, h))
    return left, top, right, bottom


def _slice(image: np.ndarray, bounds: tuple[int, int, int, int]) -> np.ndarray:
    """Extract an image region using the supplied pixel bounds."""
    x1, y1, x2, y2 = bounds
    return image[y1:y2, x1:x2]


def _split_liquid_bounds(bounds: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Divide the liquid rectangle into upper and lower measurement regions."""
    x1, y1, x2, y2 = bounds
    midpoint = y1 + max(1, (y2 - y1) // 2)
    return (x1, y1, x2, midpoint), (x1, midpoint, x2, y2)


def _blue_map(image_rgb: np.ndarray) -> np.ndarray:
    """Compute a nonnegative per-pixel blue-excess map from RGB channels."""
    image = image_rgb.astype(np.float32)
    r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    return np.maximum(0.0, b - (r + g) / 2.0)


def _sum_blue(image_rgb: np.ndarray) -> float:
    """Integrate the blue-excess signal over a rectangular image region."""
    return float(_blue_map(image_rgb).sum())


def _sum_blue_masked(blue: np.ndarray, mask: np.ndarray) -> float:
    """Integrate the blue-excess signal over selected mask pixels."""
    return float(blue[mask].sum()) if mask.any() else 0.0


def _mean_rgb(image_rgb: np.ndarray) -> tuple[float, float, float]:
    """Average RGB channels over the selected image pixels."""
    mean = image_rgb.reshape(-1, 3).mean(axis=0)
    return float(mean[0]), float(mean[1]), float(mean[2])


def _mean_rgb_masked(image_rgb: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    """Average RGB values inside the supplied Boolean mask, handling empty regions."""
    if not mask.any():
        return np.nan, np.nan, np.nan
    mean = image_rgb[mask].reshape(-1, 3).mean(axis=0)
    return float(mean[0]), float(mean[1]), float(mean[2])


def _masked_channel_mean(image: np.ndarray, mask: np.ndarray, channel: int) -> float:
    """Compute a single-channel mean over the selected mask pixels."""
    return float(image[:, :, channel][mask].mean()) if mask.any() else np.nan


def _roi_area(bounds: tuple[int, int, int, int]) -> int:
    """Calculate the pixel area of a rectangular ROI."""
    x1, y1, x2, y2 = bounds
    return max(1, (x2 - x1) * (y2 - y1))


def _roi_area_masked(mask: np.ndarray) -> int:
    """Count selected pixels inside the rectangular ROI and tube mask."""
    return max(1, int(mask.sum()))


def _blue_area_fraction(image_rgb: np.ndarray) -> float:
    """Measure the fraction of a rectangular region above the blue-excess cutoff."""
    blue = _blue_map(image_rgb)
    threshold = max(10.0, float(blue.mean() + blue.std()))
    return float((blue > threshold).mean())


def _blue_area_fraction_masked(blue: np.ndarray, mask: np.ndarray) -> float:
    """Measure the fraction of valid masked pixels above the blue-excess cutoff."""
    if not mask.any():
        return np.nan
    values = blue[mask]
    threshold = max(10.0, float(values.mean() + values.std()))
    return float((values > threshold).mean())


def _blue_centroid_height(image_rgb: np.ndarray) -> float:
    """Compute the vertical blue-signal centroid relative to the liquid region."""
    blue = _blue_map(image_rgb)
    if float(blue.sum()) <= 0:
        return np.nan
    y_indices = np.indices(blue.shape)[0]
    centroid_y = float((y_indices * blue).sum() / blue.sum())
    return 1.0 - centroid_y / max(blue.shape[0] - 1, 1)


def _blue_centroid_height_masked(
    blue: np.ndarray,
    mask: np.ndarray,
    bounds: tuple[int, int, int, int],
) -> float:
    """Compute the vertical blue-signal centroid using only selected liquid pixels."""
    if not mask.any() or float(blue[mask].sum()) <= 0:
        return np.nan
    _, y1, _, y2 = bounds
    y_indices = np.indices(blue.shape)[0]
    centroid_y = float((y_indices[mask] * blue[mask]).sum() / blue[mask].sum())
    return 1.0 - (centroid_y - y1) / max(y2 - y1 - 1, 1)


def _rect_mask(shape: tuple[int, int], bounds: tuple[int, int, int, int]) -> np.ndarray:
    """Rasterize rectangular bounds into a Boolean image mask."""
    mask = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = bounds
    mask[y1:y2, x1:x2] = True
    return mask


def _tube_body_polygon(
    image_shape: tuple[int, int],
    roi_template: dict | pd.Series,
) -> np.ndarray | None:
    """Convert the template's tube geometry to pixel-coordinate polygon vertices."""
    spec = template_to_tube_body_mask_spec(roi_template)
    if spec is None:
        return None
    h, w = image_shape
    mask_type = str(spec.get("mask_type", "")).lower()
    if mask_type == "trapezoid":
        top_y = int(np.clip(round(float(spec["top_y_frac"]) * h), 0, h - 1))
        bottom_y = int(np.clip(round(float(spec["bottom_y_frac"]) * h), top_y + 1, h))
        center_x = float(spec["center_x_frac"]) * w
        top_half = max(1.0, float(spec["top_width_fraction"]) * w / 2.0)
        bottom_half = max(1.0, float(spec["bottom_width_fraction"]) * w / 2.0)
        points = np.array(
            [
                [int(np.clip(round(center_x - top_half), 0, w - 1)), top_y],
                [int(np.clip(round(center_x + top_half), 0, w - 1)), top_y],
                [int(np.clip(round(center_x + bottom_half), 0, w - 1)), bottom_y],
                [int(np.clip(round(center_x - bottom_half), 0, w - 1)), bottom_y],
            ],
            dtype=np.int32,
        )
        return points
    if mask_type == "polygon":
        points = []
        for point in spec.get("points", []):
            try:
                x_frac = float(point.get("x_frac", point.get("x", 0)))
                y_frac = float(point.get("y_frac", point.get("y", 0)))
            except (TypeError, ValueError, AttributeError):
                continue
            points.append([int(np.clip(round(x_frac * w), 0, w - 1)), int(np.clip(round(y_frac * h), 0, h - 1))])
        if len(points) >= 3:
            return np.array(points, dtype=np.int32)
    return None


def _tube_body_mask(
    image_shape: tuple[int, int],
    roi_template: dict | pd.Series,
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Rasterize the resolved tube-body polygon at the analysis image size."""
    polygon = _tube_body_polygon(image_shape, roi_template)
    if polygon is None:
        return np.ones(image_shape, dtype=bool), None, False
    mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 1)
    return mask.astype(bool), polygon, True


def _qc_status(features: dict) -> str:
    """Combine crop and ROI validity checks into the feature row's QC status."""
    flags = []
    if features["qc_blur_score"] < 35:
        flags.append("low_blur_score")
    if features["qc_brightness_score"] < 35:
        flags.append("dark_crop")
    if features["qc_brightness_score"] > 235:
        flags.append("bright_crop")
    if features["highlight_fraction"] > 0.2:
        flags.append("highlight_glare")
    return "ok" if not flags else ";".join(flags)


def roi_bounds_from_template(
    image_shape: tuple[int, int],
    roi_template: dict | pd.Series,
) -> dict[str, tuple[int, int, int, int]]:
    """Resolve liquid, pellet, and background rectangles from fractional template coordinates."""
    liquid_rect = template_to_fraction_rect(roi_template, "liquid")
    pellet_rect = template_to_fraction_rect(roi_template, "pellet")
    background_rect = template_to_fraction_rect(roi_template, "background")
    if liquid_rect is None or pellet_rect is None:
        raise ValueError("Liquid ROI and Pellet ROI must both be defined before feature extraction.")
    liquid_bounds = _bounds_from_fraction(image_shape, liquid_rect)
    pellet_bounds = _bounds_from_fraction(image_shape, pellet_rect)
    upper_bounds, lower_bounds = _split_liquid_bounds(liquid_bounds)
    bounds = {
        "liquid": liquid_bounds,
        "upper_liquid": upper_bounds,
        "lower_liquid": lower_bounds,
        "pellet": pellet_bounds,
    }
    if background_rect is not None:
        bounds["background"] = _bounds_from_fraction(image_shape, background_rect)
    return bounds


def roi_masks_from_template(
    image_shape: tuple[int, int],
    roi_template: dict | pd.Series,
    roi_bounds: dict[str, tuple[int, int, int, int]] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray | None, bool]:
    """Intersect ROI rectangles with the tube-body mask to select valid measurement pixels."""
    bounds = roi_bounds or roi_bounds_from_template(image_shape, roi_template)
    tube_mask, polygon, mask_used = _tube_body_mask(image_shape, roi_template)
    masks = {
        "tube_body": tube_mask,
        "liquid_rect": _rect_mask(image_shape, bounds["liquid"]),
        "upper_liquid_rect": _rect_mask(image_shape, bounds["upper_liquid"]),
        "lower_liquid_rect": _rect_mask(image_shape, bounds["lower_liquid"]),
        "pellet_rect": _rect_mask(image_shape, bounds["pellet"]),
    }
    masks["effective_liquid"] = masks["liquid_rect"] & tube_mask
    masks["effective_upper_liquid"] = masks["upper_liquid_rect"] & tube_mask
    masks["effective_lower_liquid"] = masks["lower_liquid_rect"] & tube_mask
    masks["effective_pellet"] = masks["pellet_rect"] & tube_mask
    if "background" in bounds:
        masks["background_rect"] = _rect_mask(image_shape, bounds["background"])
    return masks, polygon, mask_used


def save_roi_overlay(
    image_rgb: np.ndarray,
    roi_bounds: dict[str, tuple[int, int, int, int]],
    output_path: str | Path,
    roi_masks: dict[str, np.ndarray] | None = None,
    tube_body_polygon: np.ndarray | None = None,
    tube_body_mask_used: bool = False,
) -> str:
    """Draw ROI rectangles and mask boundaries for review without changing the source image."""
    overlay = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    if roi_masks is not None:
        alpha_layer = overlay.copy()
        mask_colors = {
            "effective_liquid": (255, 220, 50),
            "effective_upper_liquid": (255, 140, 20),
            "effective_lower_liquid": (40, 190, 100),
            "effective_pellet": (80, 80, 255),
        }
        for name, color in mask_colors.items():
            mask = roi_masks.get(name)
            if mask is not None and mask.any():
                alpha_layer[mask] = color
        overlay = cv2.addWeighted(alpha_layer, 0.22, overlay, 0.78, 0)
    colors = {
        "liquid": (0, 180, 255),
        "upper_liquid": (255, 130, 0),
        "lower_liquid": (0, 190, 80),
        "pellet": (80, 80, 255),
        "background": (150, 150, 150),
    }
    labels = {
        "liquid": "Liquid ROI",
        "upper_liquid": "Upper liquid",
        "lower_liquid": "Lower liquid",
        "pellet": "Pellet ROI",
        "background": "Background ROI",
    }
    if tube_body_polygon is not None:
        cv2.polylines(overlay, [tube_body_polygon], isClosed=True, color=(0, 255, 255), thickness=2)
        x, y = tube_body_polygon[0]
        cv2.putText(
            overlay,
            "Tube body mask",
            (int(x) + 4, max(18, int(y) + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    elif not tube_body_mask_used:
        cv2.putText(
            overlay,
            "No tube body mask",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    for name, bounds in roi_bounds.items():
        x1, y1, x2, y2 = bounds
        color = colors.get(name, (255, 255, 255))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            overlay,
            labels[name],
            (x1 + 4, max(18, y1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_bgr(output_path, overlay)
    return str(output_path)


def save_roi_overlay_for_template(
    crop_image_path: str | Path,
    roi_template: dict | pd.Series,
    output_path: str | Path,
) -> str:
    """Resolve template geometry and save an annotated crop overlay."""
    image_rgb = _resize_crop(read_rgb(crop_image_path))
    bounds = roi_bounds_from_template(image_rgb.shape[:2], roi_template)
    masks, polygon, mask_used = roi_masks_from_template(image_rgb.shape[:2], roi_template, bounds)
    return save_roi_overlay(image_rgb, bounds, output_path, masks, polygon, mask_used)


def extract_features_for_crop(
    crop_image_path: str | Path,
    roi_template: dict | pd.Series,
    roi_overlay_path: str | Path | None = None,
) -> dict:
    """Resize a crop, apply ROI masks, and calculate color, release, retention, and QC measurements."""
    image_rgb = _resize_crop(read_rgb(crop_image_path))
    h, w = image_rgb.shape[:2]
    roi_bounds = roi_bounds_from_template((h, w), roi_template)
    roi_masks, tube_body_polygon, tube_body_mask_used = roi_masks_from_template((h, w), roi_template, roi_bounds)

    liquid_mask = roi_masks["effective_liquid"]
    upper_liquid_mask = roi_masks["effective_upper_liquid"]
    lower_liquid_mask = roi_masks["effective_lower_liquid"]
    pellet_mask = roi_masks["effective_pellet"]

    mean_liquid_r, mean_liquid_g, mean_liquid_b = _mean_rgb_masked(image_rgb, liquid_mask)
    mean_pellet_r, mean_pellet_g, mean_pellet_b = _mean_rgb_masked(image_rgb, pellet_mask)
    liquid_rgb_total = max(mean_liquid_r + mean_liquid_g + mean_liquid_b, 1e-9)
    full_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    liquid_lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)

    blue = _blue_map(image_rgb)
    total_liquid_blue_signal = _sum_blue_masked(blue, liquid_mask)
    upper_liquid_blue_signal = _sum_blue_masked(blue, upper_liquid_mask)
    lower_liquid_blue_signal = _sum_blue_masked(blue, lower_liquid_mask)
    pellet_blue_signal = _sum_blue_masked(blue, pellet_mask)
    liquid_area = _roi_area_masked(liquid_mask)
    upper_area = _roi_area_masked(upper_liquid_mask)
    lower_area = _roi_area_masked(lower_liquid_mask)
    pellet_area = _roi_area_masked(pellet_mask)

    full_gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    highlight_mask = (full_hsv[:, :, 2] > 240) & (full_hsv[:, :, 1] < 45)

    features = {
        "mean_liquid_R": mean_liquid_r,
        "mean_liquid_G": mean_liquid_g,
        "mean_liquid_B": mean_liquid_b,
        "mean_pellet_R": mean_pellet_r,
        "mean_pellet_G": mean_pellet_g,
        "mean_pellet_B": mean_pellet_b,
        "liquid_R_ratio": mean_liquid_r / liquid_rgb_total,
        "liquid_G_ratio": mean_liquid_g / liquid_rgb_total,
        "liquid_B_ratio": mean_liquid_b / liquid_rgb_total,
        "liquid_HSV_S_mean": _masked_channel_mean(full_hsv, liquid_mask, 1),
        "liquid_HSV_V_mean": _masked_channel_mean(full_hsv, liquid_mask, 2),
        "liquid_LAB_L_mean": _masked_channel_mean(liquid_lab, liquid_mask, 0),
        "liquid_LAB_A_mean": _masked_channel_mean(liquid_lab, liquid_mask, 1),
        "liquid_LAB_B_mean": _masked_channel_mean(liquid_lab, liquid_mask, 2),
        "total_liquid_blue_signal": float(total_liquid_blue_signal),
        "total_liquid_blue_signal_per_area": float(total_liquid_blue_signal / liquid_area),
        "upper_liquid_blue_signal": float(upper_liquid_blue_signal),
        "upper_liquid_blue_signal_per_area": float(upper_liquid_blue_signal / upper_area),
        "lower_liquid_blue_signal": float(lower_liquid_blue_signal),
        "lower_liquid_blue_signal_per_area": float(lower_liquid_blue_signal / lower_area),
        "upper_lower_blue_ratio": float(upper_liquid_blue_signal / max(lower_liquid_blue_signal, 1e-9)),
        "blue_release_score": float(upper_liquid_blue_signal / max(total_liquid_blue_signal, 1e-9)),
        "blue_centroid_height": float(_blue_centroid_height_masked(blue, liquid_mask, roi_bounds["liquid"])),
        "blue_area_fraction": float(_blue_area_fraction_masked(blue, liquid_mask)),
        "pellet_blue_signal": float(pellet_blue_signal),
        "pellet_blue_signal_per_area": float(pellet_blue_signal / pellet_area),
        "pellet_area_fraction": float(_blue_area_fraction_masked(blue, pellet_mask)),
        "pellet_roi_area_fraction": float(pellet_area / max(h * w, 1)),
        "bottom_retention_score": float(
            pellet_blue_signal / max(pellet_blue_signal + total_liquid_blue_signal, 1e-9)
        ),
        "tube_body_mask_used": bool(tube_body_mask_used),
        "effective_liquid_area": float(liquid_area),
        "effective_pellet_area": float(pellet_area),
        "effective_liquid_area_fraction": float(liquid_area / max(h * w, 1)),
        "effective_pellet_area_fraction": float(pellet_area / max(h * w, 1)),
        "highlight_fraction": float(highlight_mask.mean()),
        "qc_brightness_score": float(full_gray.mean()),
        "qc_blur_score": float(cv2.Laplacian(full_gray, cv2.CV_64F).var()),
    }
    features["qc_status"] = _qc_status(features)
    features["roi_template_id"] = str(roi_template.get("roi_template_id", ""))

    if roi_overlay_path is not None:
        features["roi_overlay_path"] = save_roi_overlay(
            image_rgb,
            roi_bounds,
            roi_overlay_path,
            roi_masks,
            tube_body_polygon,
            tube_body_mask_used,
        )
    else:
        features["roi_overlay_path"] = ""
    return features


def extract_features_from_manifest(
    manifest_df: pd.DataFrame,
    output_csv: str | Path | None,
    roi_qc_dir: str | Path,
    roi_templates_path: str | Path,
    tube_roi_overrides_path: str | Path | None = None,
) -> pd.DataFrame:
    """Resolve each tube's effective ROI, extract measurements, and write optional feature/overlay outputs."""
    records = []
    roi_qc_dir = Path(roi_qc_dir)
    roi_template_frames = [load_roi_templates(roi_templates_path)]
    if tube_roi_overrides_path is not None:
        roi_template_frames.append(load_roi_templates(tube_roi_overrides_path))
    roi_templates = pd.concat(roi_template_frames, ignore_index=True)
    for _, row in manifest_df.iterrows():
        if row.get("role") == "Exclude" or str(row.get("qc_status", "")).strip().lower() == "exclude":
            continue
        crop_path = str(row.get("crop_image_path", ""))
        if not crop_path or not Path(crop_path).exists():
            continue
        template = get_effective_template(roi_templates, row)
        if template is None:
            continue
        sample_id = str(row["sample_id"])
        overlay_path = roi_qc_dir / f"{sample_id}_roi_overlay.png"
        features = extract_features_for_crop(crop_path, template, overlay_path)
        metadata = {
            "sample_id": sample_id,
            "strip_uid": row.get("strip_uid", ""),
            "date": row.get("date", ""),
            "group_id": row.get("group_id", ""),
            "set_id": row.get("set_id", ""),
            "strip_id": row.get("strip_id", ""),
            "tube_position": row.get("tube_position", ""),
            "crop_image_path": crop_path,
            "role": row.get("role", ""),
            "target_label": row.get("target_label", ""),
            "concentration_label": row.get("concentration_label", ""),
            "concentration_M": row.get("concentration_M", ""),
            "roi_template_id": features.pop("roi_template_id"),
            "qc_status": features.pop("qc_status"),
        }
        records.append({**metadata, **features})

    df = pd.DataFrame(records)
    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
    return df
