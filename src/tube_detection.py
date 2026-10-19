"""Locate candidate tube rectangles using image contours.

Overlapping boxes are removed by intersection-over-union. A regular horizontal
layout supplies fallback boxes when detection cannot recover the expected count."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.image_io import read_bgr, write_bgr


@dataclass
class TubeBox:
    """Store a tube rectangle and its position in strip coordinates."""
    tube_position: int
    x: int
    y: int
    w: int
    h: int
    exclude: bool = False
    bottom_trim_fraction: float = 0.04
    source: str = "auto"

    def to_dict(self) -> dict:
        return asdict(self)


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Measure rectangle overlap as intersection area divided by union area."""
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def _deduplicate_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Remove candidate rectangles whose overlap exceeds the IoU limit."""
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for box in boxes:
        if all(_iou(box, existing) < 0.35 for existing in kept):
            kept.append(box)
    return kept


def _fallback_boxes(width: int, height: int, expected_count: int) -> list[TubeBox]:
    """Divide the image into evenly spaced tube rectangles when detection fails."""
    x0 = int(width * 0.045)
    x1 = int(width * 0.955)
    y = int(height * 0.07)
    h = int(height * 0.84)
    slot = (x1 - x0) / expected_count
    box_w = int(slot * 0.78)
    boxes: list[TubeBox] = []
    for idx in range(expected_count):
        x = int(x0 + idx * slot + (slot - box_w) / 2)
        boxes.append(TubeBox(idx + 1, x, y, box_w, h, source="manual_seed"))
    return boxes


def detect_tube_boxes(image_path: str | Path, expected_count: int = 8) -> tuple[list[TubeBox], list[str]]:
    """Detect tube-like vertical boxes and fall back to evenly spaced editable boxes."""
    image = read_bgr(image_path)
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 115)

    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 25))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, vertical_kernel, iterations=2)
    closed = cv2.dilate(closed, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < 0.006 * width * height:
            continue
        if h < 0.32 * height or h > 0.98 * height:
            continue
        if w < 0.035 * width or w > 0.22 * width:
            continue
        if h / max(w, 1) < 1.4:
            continue
        if y > 0.45 * height:
            continue
        raw_boxes.append((x, y, w, h))

    warnings: list[str] = []
    deduped = _deduplicate_boxes(raw_boxes)
    deduped = sorted(deduped, key=lambda b: b[0] + b[2] / 2)

    if len(deduped) == expected_count:
        boxes = [
            TubeBox(i + 1, int(x), int(y), int(w), int(h), source="auto")
            for i, (x, y, w, h) in enumerate(deduped)
        ]
        return boxes, warnings

    warnings.append(
        f"Detected {len(deduped)} tube-like regions instead of {expected_count}; seeded editable boxes."
    )
    return _fallback_boxes(width, height, expected_count), warnings


def draw_tube_overlay(
    image_path: str | Path,
    boxes: list[TubeBox] | list[dict],
    output_path: str | Path,
    title: str | None = None,
) -> str:
    """Draw tube rectangles and position labels onto a copy of the RGB image."""
    image = read_bgr(image_path)
    for item in boxes:
        box = item if isinstance(item, dict) else item.to_dict()
        x, y, w, h = [int(box[key]) for key in ("x", "y", "w", "h")]
        position = int(box["tube_position"])
        excluded = bool(box.get("exclude", False))
        color = (80, 80, 255) if excluded else (40, 190, 60)
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 3)
        cv2.putText(
            image,
            str(position),
            (x + 6, max(28, y + 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            color,
            3,
            cv2.LINE_AA,
        )

    if title:
        cv2.putText(image, title, (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_bgr(output_path, image)
    return str(output_path)


def boxes_to_dataframe(boxes: list[TubeBox] | list[dict]) -> pd.DataFrame:
    """Serialize detected tube geometry as one metadata row per rectangle."""
    records = [box.to_dict() if isinstance(box, TubeBox) else dict(box) for box in boxes]
    if not records:
        return pd.DataFrame(
            columns=["tube_position", "x", "y", "w", "h", "exclude", "bottom_trim_fraction", "source"]
        )
    return pd.DataFrame(records).sort_values("tube_position").reset_index(drop=True)
