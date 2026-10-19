"""Correct image color using a selected or detected neutral reference.

Per-channel gains map the reference mean toward a target gray value. Gains are
clipped, and correction metadata records the ROI and measured channel values."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from src.image_io import read_rgb, write_rgb


DEFAULT_TARGET_GRAY = (128, 128, 128)


@dataclass
class CorrectionResult:
    """Bundle the corrected image, reference geometry, gains, and QC metadata."""
    image_path: str
    reference_used: bool
    reference_roi: dict | None
    mean_rgb: tuple[float, float, float] | None
    message: str


def _candidate_score(
    image_rgb: np.ndarray,
    bbox: tuple[int, int, int, int],
    target_gray: Iterable[int],
    prefer_lower_right: bool,
) -> float:
    """Rank a possible neutral-reference rectangle by brightness and channel neutrality."""
    h, w = image_rgb.shape[:2]
    x, y, bw, bh = bbox
    area = bw * bh
    crop = image_rgb[y : y + bh, x : x + bw]
    if crop.size == 0:
        return -np.inf

    mean_rgb = crop.reshape(-1, 3).mean(axis=0)
    channel_std = crop.reshape(-1, 3).std(axis=0).mean()
    target = np.array(tuple(target_gray), dtype=np.float32)
    target_distance = np.linalg.norm(mean_rgb - target)
    aspect = bw / max(bh, 1)
    square_score = 1.0 - min(abs(aspect - 1.0), 1.0)
    area_fraction = area / max(h * w, 1)
    area_score = 1.0 - min(abs(area_fraction - 0.012) / 0.05, 1.0)
    center_x = (x + bw / 2) / max(w, 1)
    center_y = (y + bh / 2) / max(h, 1)
    lower_right_bonus = 0.4 if prefer_lower_right and center_x > 0.55 and center_y > 0.5 else 0.0

    return (
        2.0 * square_score
        + area_score
        + lower_right_bonus
        - 0.015 * target_distance
        - 0.01 * channel_std
    )


def detect_gray_reference(
    image_rgb: np.ndarray,
    target_gray: Iterable[int] = DEFAULT_TARGET_GRAY,
    prefer_lower_right: bool = True,
) -> dict | None:
    """Detect a neutral gray reference square, favoring lower-right candidates."""
    h, w = image_rgb.shape[:2]
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # Neutral gray reference cards are low saturation and mid brightness.
    mask = ((saturation < 55) & (value > 50) & (value < 215)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[float, tuple[int, int, int, int]]] = []
    min_area = max(25, int(0.0004 * h * w))
    max_area = int(0.12 * h * w)

    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = bw * bh
        if area < min_area or area > max_area:
            continue
        if bw < 12 or bh < 12:
            continue
        aspect = bw / max(bh, 1)
        if not 0.55 <= aspect <= 1.8:
            continue
        score = _candidate_score(image_rgb, (x, y, bw, bh), target_gray, prefer_lower_right)
        candidates.append((score, (x, y, bw, bh)))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    x, y, bw, bh = candidates[0][1]
    crop = image_rgb[y : y + bh, x : x + bw]
    mean_rgb = tuple(float(v) for v in crop.reshape(-1, 3).mean(axis=0))
    return {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh), "mean_rgb": mean_rgb}


def apply_gray_reference_correction(
    image_rgb: np.ndarray,
    roi: dict,
    target_gray: Iterable[int] = DEFAULT_TARGET_GRAY,
) -> np.ndarray:
    """Scale RGB channels toward target gray means and clip corrected intensities."""
    x, y, w, h = [int(roi[k]) for k in ("x", "y", "w", "h")]
    reference = image_rgb[y : y + h, x : x + w].astype(np.float32)
    mean_rgb = reference.reshape(-1, 3).mean(axis=0)
    target = np.array(tuple(target_gray), dtype=np.float32)
    scale = target / np.maximum(mean_rgb, 1.0)
    corrected = image_rgb.astype(np.float32) * scale.reshape(1, 1, 3)
    return np.clip(corrected, 0, 255).astype(np.uint8)


def correct_image_with_reference(
    raw_image_path: str | Path,
    corrected_image_path: str | Path,
    reference_expected: bool,
    target_gray: Iterable[int] = DEFAULT_TARGET_GRAY,
) -> CorrectionResult:
    """Correct an image if a gray reference can be detected.

    If no reference is requested or detected, the original image path is returned so
    downstream metadata records that no separate corrected file was generated.
    """
    raw_image_path = Path(raw_image_path)
    corrected_image_path = Path(corrected_image_path)

    if not reference_expected:
        return CorrectionResult(
            image_path=str(raw_image_path),
            reference_used=False,
            reference_roi=None,
            mean_rgb=None,
            message="No reference correction requested.",
        )

    image_rgb = read_rgb(raw_image_path)
    roi = detect_gray_reference(image_rgb, target_gray=target_gray)
    if roi is None:
        return CorrectionResult(
            image_path=str(raw_image_path),
            reference_used=False,
            reference_roi=None,
            mean_rgb=None,
            message="Gray reference square was not detected; using raw image.",
        )

    corrected = apply_gray_reference_correction(image_rgb, roi, target_gray=target_gray)
    write_rgb(corrected_image_path, corrected)
    mean_rgb = tuple(float(v) for v in roi.get("mean_rgb", (np.nan, np.nan, np.nan)))
    return CorrectionResult(
        image_path=str(corrected_image_path),
        reference_used=True,
        reference_roi={k: roi[k] for k in ("x", "y", "w", "h")},
        mean_rgb=mean_rgb,
        message="Reference correction applied.",
    )
