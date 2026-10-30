"""Apply reviewed reference-region color adjustments to strip images.

Coordinates are converted between fractions and pixels. Corrected images and
correction records are saved separately from raw uploads."""

from __future__ import annotations

from PIL import (
    Image,
    ImageDraw,
)
from datetime import datetime
from pathlib import Path
from src.crop_tubes import crop_all_tubes
from src.image_io import (
    read_rgb,
    write_rgb,
)
from src.metadata_manager import (
    CROP_METADATA_COLUMNS,
    date_token,
    reference_roi_to_text,
)
from src.tube_detection import draw_tube_overlay
from ui.config import CROPS_DIR
from ui.metadata import (
    corrected_image_path,
    crop_rows_for_strip,
    has_valid_crop_boxes,
    json_text,
    overlay_image_path,
    save_color_correction_record,
    save_initial_manifest_from_crops,
    upsert_crop_metadata,
)
import numpy as np
import json
import pandas as pd


def saved_correction_target(records, strip_uid, date_value, group_id, set_id, strip_id):
    """Resolve current or legacy saved identity before falling back for a new strip."""
    if records.empty:
        return (128, 128, 128)
    ids = records.get('strip_uid', pd.Series('', index=records.index)).fillna('').astype(str)
    saved = records[ids.eq(str(strip_uid))]
    if saved.empty:
        legacy = records[ids.str.strip().eq('')]
        def token(value, prefix=''):
            text = str(value).lower().replace(prefix, '').strip()
            return text.lstrip('0') or '0'
        dates = pd.to_datetime(legacy['date'], errors='coerce').dt.strftime('%Y%m%d')
        wanted_date = pd.to_datetime(date_value).strftime('%Y%m%d')
        match = dates.eq(wanted_date)
        match &= legacy['set_id'].map(lambda x: token(x, 'set')).eq(token(set_id, 'set'))
        match &= legacy['strip_id'].map(lambda x: token(x, 'strip')).eq(token(strip_id, 'strip'))
        if 'group_id' in legacy:
            groups = legacy.group_id.fillna('').astype(str)
            match &= groups.eq('') | groups.eq(str(group_id))
        saved = legacy[match]
    if saved.empty:
        return (128, 128, 128)
    if 'correction_date' in saved:
        saved = saved.sort_values('correction_date')
    return recorded_target_rgb(saved.iloc[-1].get('target_rgb'))


def recorded_target_rgb(value, default=(128, 128, 128)) -> tuple[int, int, int]:
    """Restore a saved correction target without replacing it with today's UI default."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, float) and np.isnan(value):
        return default
    target = json.loads(value) if isinstance(value, str) else value
    array = np.asarray(target, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all() or not ((array >= 0) & (array <= 255)).all():
        raise ValueError("Saved RGB target must contain three values between 0 and 255.")
    return tuple(int(x) for x in array)


def roi_fraction_to_pixels(
    roi_frac: tuple[float, float, float, float],
    image_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Convert a reference ROI from normalized coordinates to clipped image pixels."""
    h, w = image_shape
    x1, y1, x2, y2 = roi_frac
    left = int(np.clip(round(x1 * w), 0, w - 1))
    top = int(np.clip(round(y1 * h), 0, h - 1))
    right = int(np.clip(round(x2 * w), left + 1, w))
    bottom = int(np.clip(round(y2 * h), top + 1, h))
    return left, top, right, bottom


def roi_pixels_to_fraction(
    x: int,
    y: int,
    w: int,
    h: int,
    image_shape: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Convert a reference rectangle from pixels to normalized image coordinates."""
    image_h, image_w = image_shape
    x1 = max(0.0, min(1.0, x / max(image_w, 1)))
    y1 = max(0.0, min(1.0, y / max(image_h, 1)))
    x2 = max(0.0, min(1.0, (x + w) / max(image_w, 1)))
    y2 = max(0.0, min(1.0, (y + h) / max(image_h, 1)))
    return x1, y1, x2, y2


def reference_roi_payload(
    roi_frac: tuple[float, float, float, float],
    image_shape: tuple[int, int],
) -> dict:
    """Build the serialized reference-ROI record used by correction metadata."""
    left, top, right, bottom = roi_fraction_to_pixels(roi_frac, image_shape)
    return {
        "x": int(left),
        "y": int(top),
        "w": int(right - left),
        "h": int(bottom - top),
        "x1_frac": float(roi_frac[0]),
        "y1_frac": float(roi_frac[1]),
        "x2_frac": float(roi_frac[2]),
        "y2_frac": float(roi_frac[3]),
    }


def roi_rgb_stats(image_rgb: np.ndarray, roi_frac: tuple[float, float, float, float]) -> dict:
    """Measure RGB statistics inside the chosen reference rectangle."""
    left, top, right, bottom = roi_fraction_to_pixels(roi_frac, image_rgb.shape[:2])
    roi = image_rgb[top:bottom, left:right].astype(np.float32)
    if roi.size == 0:
        raise ValueError("Reference ROI is empty.")
    pixels = roi.reshape(-1, 3)
    return {
        "mean": pixels.mean(axis=0),
        "std": pixels.std(axis=0),
        "saturated_fraction": float((pixels >= 250).any(axis=1).mean()),
        "dark_fraction": float((pixels <= 5).any(axis=1).mean()),
    }


def apply_manual_channel_correction(
    image_rgb: np.ndarray,
    measured_rgb: np.ndarray,
    target_rgb: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Multiply image channels by reviewed gains and clip to the supported intensity range."""
    target = np.array(target_rgb, dtype=np.float32)
    gains = target / np.maximum(measured_rgb.astype(np.float32), 1.0)
    corrected = image_rgb.astype(np.float32) * gains.reshape(1, 1, 3)
    return np.clip(corrected, 0, 255).astype(np.uint8), gains


def draw_reference_roi_overlay(
    image_rgb: np.ndarray,
    roi_frac: tuple[float, float, float, float],
    max_width: int = 720,
) -> Image.Image:
    """Draw the selected reference rectangle on a copy of the strip image."""
    image = Image.fromarray(image_rgb)
    scale = min(1.0, max_width / max(image.width, 1))
    display_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    image = image.resize(display_size)
    draw = ImageDraw.Draw(image)
    x1 = roi_frac[0] * display_size[0]
    y1 = roi_frac[1] * display_size[1]
    x2 = roi_frac[2] * display_size[0]
    y2 = roi_frac[3] * display_size[1]
    draw.rectangle((x1, y1, x2, y2), outline=(255, 80, 80), width=3)
    draw.text((x1 + 6, max(4, y1 + 6)), "Reference ROI", fill=(255, 80, 80))
    return image


def update_strip_after_color_choice(
    crop_rows: pd.DataFrame,
    image_path: str | Path,
    corrected_path: str | Path,
    reference_used: bool,
    reference_roi: dict | str,
    margin_px: int = 8,
) -> pd.DataFrame:
    """Update crop and manifest image references after selecting raw or corrected input."""
    from ui.analysis_state import invalidate_strip_analysis
    invalidate_strip_analysis(str(crop_rows.iloc[0]["strip_uid"]), invalidate_masks=True)
    updated = crop_rows.copy()
    if updated.empty:
        return updated
    updated["corrected_image_path"] = str(corrected_path)
    updated["reference_used"] = bool(reference_used)
    updated["reference_roi"] = reference_roi_to_text(reference_roi)
    if not has_valid_crop_boxes(updated):
        upsert_crop_metadata(updated[CROP_METADATA_COLUMNS])
        return updated
    cropped = crop_all_tubes(
        image_path,
        updated,
        CROPS_DIR,
        date_token(updated.iloc[0]["date"]),
        str(updated.iloc[0]["set_id"]),
        str(updated.iloc[0]["strip_id"]),
        group_id=str(updated.iloc[0].get("group_id", "")),
        strip_uid=str(updated.iloc[0].get("strip_uid", "")),
        margin_px=margin_px,
    )
    upsert_crop_metadata(cropped[CROP_METADATA_COLUMNS])
    save_initial_manifest_from_crops(cropped[CROP_METADATA_COLUMNS])
    return cropped


def apply_manual_color_correction_to_strip(
    date_value: str,
    set_id: str,
    strip_id: str,
    roi_frac: tuple[float, float, float, float],
    target_rgb: tuple[int, int, int],
    group_id: str = "",
    strip_uid: str = "",
    margin_px: int = 8,
) -> tuple[dict, list[str]]:
    """Save a separately corrected strip image, gains, and reference measurements."""
    crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
    if crop_rows.empty:
        raise ValueError(f"No crop metadata found for {date_value} | {set_id} | {strip_id}.")
    first = crop_rows.iloc[0]
    group_id = str(first.get("group_id", group_id))
    strip_uid = str(first.get("strip_uid", strip_uid))
    raw_path = Path(str(crop_rows.iloc[0].get("raw_image_path", "")))
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw image not found: {raw_path}")

    image_rgb = read_rgb(raw_path)
    before_stats = roi_rgb_stats(image_rgb, roi_frac)
    corrected_rgb, gains = apply_manual_channel_correction(image_rgb, before_stats["mean"], target_rgb)
    output_path = corrected_image_path(date_value, group_id, set_id, strip_id, strip_uid)
    write_rgb(output_path, corrected_rgb)
    after_stats = roi_rgb_stats(corrected_rgb, roi_frac)
    roi_payload = reference_roi_payload(roi_frac, image_rgb.shape[:2])
    cropped = update_strip_after_color_choice(
        crop_rows,
        output_path,
        output_path,
        True,
        roi_payload,
        margin_px=margin_px,
    )
    if has_valid_crop_boxes(cropped):
        draw_tube_overlay(output_path, cropped.to_dict("records"), overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid))

    record = {
        "strip_uid": str(strip_uid),
        "date": str(date_value),
        "group_id": str(group_id),
        "set_id": str(set_id),
        "strip_id": str(strip_id),
        "raw_image_path": str(raw_path),
        "corrected_image_path": str(output_path),
        "correction_mode": "manual_reference_roi",
        "reference_roi": json_text(roi_payload),
        "measured_rgb_before": json_text([float(v) for v in before_stats["mean"]]),
        "measured_rgb_after": json_text([float(v) for v in after_stats["mean"]]),
        "target_rgb": json_text(list(target_rgb)),
        "channel_gains": json_text([float(v) for v in gains]),
        "correction_date": datetime.now().isoformat(timespec="seconds"),
    }
    save_color_correction_record(record)

    warnings = color_correction_warnings(before_stats, gains)
    return {
        "record": record,
        "before_stats": before_stats,
        "after_stats": after_stats,
        "gains": gains,
        "roi_payload": roi_payload,
        "corrected_rgb": corrected_rgb,
    }, warnings


def use_raw_image_for_strip(
    date_value: str,
    set_id: str,
    strip_id: str,
    correction_mode: str,
    group_id: str = "",
    strip_uid: str = "",
    remove_corrected_file: bool = False,
    margin_px: int = 8,
) -> None:
    """Select the preserved raw strip as analysis input and update its correction metadata."""
    crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
    if crop_rows.empty:
        return
    first = crop_rows.iloc[0]
    group_id = str(first.get("group_id", group_id))
    strip_uid = str(first.get("strip_uid", strip_uid))
    raw_path = Path(str(crop_rows.iloc[0].get("raw_image_path", "")))
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw image not found: {raw_path}")
    old_corrected_path = corrected_image_path(date_value, group_id, set_id, strip_id, strip_uid)
    if remove_corrected_file and old_corrected_path.exists() and old_corrected_path.resolve() != raw_path.resolve():
        old_corrected_path.unlink()
    cropped = update_strip_after_color_choice(
        crop_rows,
        raw_path,
        raw_path,
        False,
        "",
        margin_px=margin_px,
    )
    if has_valid_crop_boxes(cropped):
        draw_tube_overlay(raw_path, cropped.to_dict("records"), overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid))
    save_color_correction_record(
        {
            "strip_uid": str(strip_uid),
            "date": str(date_value),
            "group_id": str(group_id),
            "set_id": str(set_id),
            "strip_id": str(strip_id),
            "raw_image_path": str(raw_path),
            "corrected_image_path": str(raw_path),
            "correction_mode": correction_mode,
            "reference_roi": "",
            "measured_rgb_before": "",
            "measured_rgb_after": "",
            "target_rgb": "",
            "channel_gains": "",
            "correction_date": datetime.now().isoformat(timespec="seconds"),
        }
    )


def color_correction_warnings(stats: dict, gains: np.ndarray) -> list[str]:
    """Report reference/gain conditions that warrant reviewing the correction preview."""
    warnings = []
    mean_rgb = stats["mean"]
    std_rgb = stats["std"]
    if float(np.min(mean_rgb)) < 8:
        warnings.append("Measured RGB is close to 0; correction may be unstable.")
    if stats["saturated_fraction"] > 0.02 or float(np.max(mean_rgb)) > 245:
        warnings.append("Reference ROI appears saturated; choose a non-saturated patch if possible.")
    if float(np.max(std_rgb)) > 25:
        warnings.append("RGB standard deviation inside ROI is high; ROI may include tube, text, shadow, or uneven background.")
    if np.any((gains < 0.5) | (gains > 2.0)):
        warnings.append("One or more channel gains are extreme (<0.5 or >2.0). Check the reference ROI and target RGB.")
    return warnings
