"""Clip reviewed tube rectangles to image bounds and save individual crops.

Cropping preserves RGB order and returns metadata linking each tube to its file."""

from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd

from src.image_io import read_bgr, write_bgr


def crop_single_tube(
    image_path: str | Path,
    box: dict,
    output_path: str | Path,
    margin_px: int = 8,
    target_size: tuple[int, int] = (256, 512),
) -> str:
    """Clip and resize a tube rectangle, save its image, and return the output path."""
    image = read_bgr(image_path)
    height, width = image.shape[:2]
    x, y, w, h = [int(box[key]) for key in ("x", "y", "w", "h")]
    bottom_trim = float(box.get("bottom_trim_fraction", 0.04) or 0.0)
    bottom_trim = min(max(bottom_trim, 0.0), 0.35)

    x1 = max(0, x - margin_px)
    y1 = max(0, y - margin_px)
    x2 = min(width, x + w + margin_px)
    y2 = min(height, y + int(h * (1.0 - bottom_trim)) + margin_px)
    crop = image[y1:y2, x1:x2]
    if target_size:
        crop = cv2.resize(crop, target_size, interpolation=cv2.INTER_AREA)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_bgr(output_path, crop)
    return str(output_path)


def crop_all_tubes(
    image_path: str | Path,
    boxes_df: pd.DataFrame,
    output_dir: str | Path,
    date_token: str,
    set_id: str,
    strip_id: str,
    group_id: str = "",
    strip_uid: str = "",
    margin_px: int = 8,
    target_size: tuple[int, int] = (256, 512),
) -> pd.DataFrame:
    """Save each reviewed tube crop and return rows linking positions to image paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    prefix = str(strip_uid or "").strip() or "_".join(part for part in [date_token, group_id, set_id, strip_id] if str(part).strip())
    for _, row in boxes_df.sort_values("tube_position").iterrows():
        position = int(row["tube_position"])
        filename = f"{prefix}_pos{position:02d}_crop.jpg"
        crop_path = output_dir / filename
        crop_single_tube(image_path, row.to_dict(), crop_path, margin_px=margin_px, target_size=target_size)
        record = row.to_dict()
        record["crop_image_path"] = str(crop_path)
        records.append(record)
    return pd.DataFrame(records)
