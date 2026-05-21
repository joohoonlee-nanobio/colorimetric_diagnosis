from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.image_io import read_rgb, write_bgr
from src.roi_manager import get_effective_template, load_roi_templates, template_to_fraction_rect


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
    "highlight_fraction",
    "qc_brightness_score",
    "qc_blur_score",
]


def _resize_crop(image_rgb: np.ndarray) -> np.ndarray:
    return cv2.resize(image_rgb, TARGET_CROP_SIZE, interpolation=cv2.INTER_AREA)


def _bounds_from_fraction(
    shape: tuple[int, int],
    rect: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    h, w = shape
    x1, y1, x2, y2 = rect
    left = int(np.clip(round(x1 * w), 0, w - 1))
    top = int(np.clip(round(y1 * h), 0, h - 1))
    right = int(np.clip(round(x2 * w), left + 1, w))
    bottom = int(np.clip(round(y2 * h), top + 1, h))
    return left, top, right, bottom


def _slice(image: np.ndarray, bounds: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = bounds
    return image[y1:y2, x1:x2]


def _split_liquid_bounds(bounds: tuple[int, int, int, int]) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    x1, y1, x2, y2 = bounds
    midpoint = y1 + max(1, (y2 - y1) // 2)
    return (x1, y1, x2, midpoint), (x1, midpoint, x2, y2)


def _blue_map(image_rgb: np.ndarray) -> np.ndarray:
    image = image_rgb.astype(np.float32)
    r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    return np.maximum(0.0, b - (r + g) / 2.0)


def _sum_blue(image_rgb: np.ndarray) -> float:
    return float(_blue_map(image_rgb).sum())


def _mean_rgb(image_rgb: np.ndarray) -> tuple[float, float, float]:
    mean = image_rgb.reshape(-1, 3).mean(axis=0)
    return float(mean[0]), float(mean[1]), float(mean[2])


def _roi_area(bounds: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = bounds
    return max(1, (x2 - x1) * (y2 - y1))


def _blue_area_fraction(image_rgb: np.ndarray) -> float:
    blue = _blue_map(image_rgb)
    threshold = max(10.0, float(blue.mean() + blue.std()))
    return float((blue > threshold).mean())


def _blue_centroid_height(image_rgb: np.ndarray) -> float:
    blue = _blue_map(image_rgb)
    if float(blue.sum()) <= 0:
        return np.nan
    y_indices = np.indices(blue.shape)[0]
    centroid_y = float((y_indices * blue).sum() / blue.sum())
    return 1.0 - centroid_y / max(blue.shape[0] - 1, 1)


def _qc_status(features: dict) -> str:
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


def save_roi_overlay(
    image_rgb: np.ndarray,
    roi_bounds: dict[str, tuple[int, int, int, int]],
    output_path: str | Path,
) -> str:
    overlay = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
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
    image_rgb = _resize_crop(read_rgb(crop_image_path))
    bounds = roi_bounds_from_template(image_rgb.shape[:2], roi_template)
    return save_roi_overlay(image_rgb, bounds, output_path)


def extract_features_for_crop(
    crop_image_path: str | Path,
    roi_template: dict | pd.Series,
    roi_overlay_path: str | Path | None = None,
) -> dict:
    image_rgb = _resize_crop(read_rgb(crop_image_path))
    h, w = image_rgb.shape[:2]
    roi_bounds = roi_bounds_from_template((h, w), roi_template)

    liquid = _slice(image_rgb, roi_bounds["liquid"])
    upper_liquid = _slice(image_rgb, roi_bounds["upper_liquid"])
    lower_liquid = _slice(image_rgb, roi_bounds["lower_liquid"])
    pellet = _slice(image_rgb, roi_bounds["pellet"])

    mean_liquid_r, mean_liquid_g, mean_liquid_b = _mean_rgb(liquid)
    mean_pellet_r, mean_pellet_g, mean_pellet_b = _mean_rgb(pellet)
    liquid_rgb_total = max(mean_liquid_r + mean_liquid_g + mean_liquid_b, 1e-9)
    liquid_hsv = cv2.cvtColor(liquid, cv2.COLOR_RGB2HSV)
    liquid_lab = cv2.cvtColor(liquid, cv2.COLOR_RGB2LAB)

    total_liquid_blue_signal = _sum_blue(liquid)
    upper_liquid_blue_signal = _sum_blue(upper_liquid)
    lower_liquid_blue_signal = _sum_blue(lower_liquid)
    pellet_blue_signal = _sum_blue(pellet)
    liquid_area = _roi_area(roi_bounds["liquid"])
    upper_area = _roi_area(roi_bounds["upper_liquid"])
    lower_area = _roi_area(roi_bounds["lower_liquid"])
    pellet_area = _roi_area(roi_bounds["pellet"])

    full_gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    full_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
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
        "liquid_HSV_S_mean": float(liquid_hsv[:, :, 1].mean()),
        "liquid_HSV_V_mean": float(liquid_hsv[:, :, 2].mean()),
        "liquid_LAB_L_mean": float(liquid_lab[:, :, 0].mean()),
        "liquid_LAB_A_mean": float(liquid_lab[:, :, 1].mean()),
        "liquid_LAB_B_mean": float(liquid_lab[:, :, 2].mean()),
        "total_liquid_blue_signal": float(total_liquid_blue_signal),
        "total_liquid_blue_signal_per_area": float(total_liquid_blue_signal / liquid_area),
        "upper_liquid_blue_signal": float(upper_liquid_blue_signal),
        "upper_liquid_blue_signal_per_area": float(upper_liquid_blue_signal / upper_area),
        "lower_liquid_blue_signal": float(lower_liquid_blue_signal),
        "lower_liquid_blue_signal_per_area": float(lower_liquid_blue_signal / lower_area),
        "upper_lower_blue_ratio": float(upper_liquid_blue_signal / max(lower_liquid_blue_signal, 1e-9)),
        "blue_release_score": float(upper_liquid_blue_signal / max(total_liquid_blue_signal, 1e-9)),
        "blue_centroid_height": float(_blue_centroid_height(liquid)),
        "blue_area_fraction": float(_blue_area_fraction(liquid)),
        "pellet_blue_signal": float(pellet_blue_signal),
        "pellet_blue_signal_per_area": float(pellet_blue_signal / pellet_area),
        "pellet_area_fraction": float(_blue_area_fraction(pellet)),
        "pellet_roi_area_fraction": float(pellet_area / max(h * w, 1)),
        "bottom_retention_score": float(
            pellet_blue_signal / max(pellet_blue_signal + total_liquid_blue_signal, 1e-9)
        ),
        "highlight_fraction": float(highlight_mask.mean()),
        "qc_brightness_score": float(full_gray.mean()),
        "qc_blur_score": float(cv2.Laplacian(full_gray, cv2.CV_64F).var()),
    }
    features["qc_status"] = _qc_status(features)
    features["roi_template_id"] = str(roi_template.get("roi_template_id", ""))

    if roi_overlay_path is not None:
        features["roi_overlay_path"] = save_roi_overlay(image_rgb, roi_bounds, roi_overlay_path)
    else:
        features["roi_overlay_path"] = ""
    return features


def extract_features_from_manifest(
    manifest_df: pd.DataFrame,
    output_csv: str | Path,
    roi_qc_dir: str | Path,
    roi_templates_path: str | Path,
    tube_roi_overrides_path: str | Path | None = None,
) -> pd.DataFrame:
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
            "date": row.get("date", ""),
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
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df
