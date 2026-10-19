"""Learn tube placement from reviewed crop boxes.

A random-forest regressor predicts normalized box geometry from tube position
and image aspect ratio. Edge-based visual templates provide an additional
localization route; this model does not classify assay outcomes."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestRegressor


CROP_MODEL_FEATURES = ["tube_position", "tube_position_norm", "image_aspect"]
CROP_MODEL_TARGETS = ["cx_frac", "cy_frac", "w_frac", "h_frac"]
EXPECTED_TUBES = 8
VISUAL_TEMPLATE_SIZE = (64, 128)  # width, height


def _cv2():
    """Import OpenCV only when an image-processing operation is requested."""
    import cv2

    return cv2


def _image_size(path_value: Any) -> tuple[int, int] | None:
    """Read image dimensions, returning None for missing or unreadable files."""
    if path_value is None or pd.isna(path_value):
        return None
    text = str(path_value).strip()
    if not text or text.lower() == "nan":
        return None
    path = Path(text)
    if not path.exists():
        return None
    try:
        with Image.open(path) as image:
            return image.size
    except Exception:
        return None


def _valid_crop_rows(crop_metadata: pd.DataFrame) -> pd.DataFrame:
    """Keep non-excluded positive-size boxes from strips with all expected tube positions."""
    if crop_metadata.empty:
        return pd.DataFrame()
    rows = crop_metadata.copy()
    for column in ["tube_position", "x", "y", "w", "h"]:
        if column not in rows.columns:
            return pd.DataFrame()
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    rows = rows.dropna(subset=["tube_position", "x", "y", "w", "h"])
    rows = rows[(rows["w"] > 0) & (rows["h"] > 0)]
    if "exclude" in rows.columns:
        rows = rows[~rows["exclude"].fillna(False).astype(str).str.lower().isin({"true", "1", "yes"})]
    if "strip_uid" not in rows.columns:
        rows["strip_uid"] = ""
    complete_uids = (
        rows.groupby("strip_uid")["tube_position"]
        .nunique()
        .loc[lambda series: series >= EXPECTED_TUBES]
        .index.astype(str)
        .tolist()
    )
    return rows[rows["strip_uid"].astype(str).isin(complete_uids)].copy()


def _training_table(crop_metadata: pd.DataFrame) -> pd.DataFrame:
    """Convert reviewed pixel rectangles to normalized geometry for crop-model training."""
    rows = _valid_crop_rows(crop_metadata)
    records = []
    image_size_cache: dict[str, tuple[int, int] | None] = {}
    for _, row in rows.iterrows():
        image_path = row.get("corrected_image_path") or row.get("raw_image_path")
        image_key = str(image_path)
        if image_key not in image_size_cache:
            image_size_cache[image_key] = _image_size(image_path)
        size = image_size_cache[image_key]
        if size is None:
            continue
        width, height = size
        if width <= 0 or height <= 0:
            continue
        position = int(row["tube_position"])
        x, y, w, h = [float(row[column]) for column in ["x", "y", "w", "h"]]
        records.append(
            {
                "strip_uid": str(row.get("strip_uid", "")),
                "tube_position": position,
                "tube_position_norm": (position - 1) / max(EXPECTED_TUBES - 1, 1),
                "image_aspect": width / height,
                "cx_frac": (x + w / 2.0) / width,
                "cy_frac": (y + h / 2.0) / height,
                "w_frac": w / width,
                "h_frac": h / height,
                "image_width": width,
                "image_height": height,
                "w_px": w,
                "h_px": h,
                "source_image_path": str(image_path),
                "crop_image_path": str(row.get("crop_image_path", "")),
                "x": x,
                "y": y,
            }
        )
    return pd.DataFrame(records)


def _edge_map(rgb: np.ndarray, output_size: tuple[int, int] | None = None) -> np.ndarray:
    """Convert RGB intensity structure into the edge image used for template matching."""
    cv2 = _cv2()
    if output_size is not None:
        rgb = cv2.resize(rgb, output_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(grad_x, grad_y)
    mean = float(edge.mean())
    std = float(edge.std())
    return (edge - mean) / (std + 1e-6)


def _crop_visual_patch(row: pd.Series, template_size: tuple[int, int] = VISUAL_TEMPLATE_SIZE) -> np.ndarray | None:
    """Resize a tube's edge patch to the common template dimensions."""
    crop_path = Path(str(row.get("crop_image_path", "")).strip())
    if crop_path.exists():
        try:
            rgb = np.asarray(Image.open(crop_path).convert("RGB"), dtype=np.uint8)
            return _edge_map(rgb, output_size=template_size)
        except Exception:
            return None

    image_path = Path(str(row.get("source_image_path", "")).strip())
    if not image_path.exists():
        return None
    try:
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        x = int(round(float(row.get("x", 0))))
        y = int(round(float(row.get("y", 0))))
        w = int(round(float(row.get("w_px", 0))))
        h = int(round(float(row.get("h_px", 0))))
        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))
        right = max(x + 1, min(x + w, width))
        bottom = max(y + 1, min(y + h, height))
        rgb = np.asarray(image.crop((x, y, right, bottom)), dtype=np.uint8)
        image.close()
        return _edge_map(rgb, output_size=template_size)
    except Exception:
        return None


def _learn_visual_template(table: pd.DataFrame, template_size: tuple[int, int] = VISUAL_TEMPLATE_SIZE) -> tuple[np.ndarray | None, int]:
    """Combine reviewed tube patches into a reusable visual localization template."""
    patches = []
    for _, row in table.iterrows():
        patch = _crop_visual_patch(row, template_size=template_size)
        if patch is not None and np.isfinite(patch).all():
            patches.append(patch.astype(np.float32))
    if not patches:
        return None, 0
    template = np.mean(np.stack(patches, axis=0), axis=0).astype(np.float32)
    template = (template - float(template.mean())) / (float(template.std()) + 1e-6)
    return template, len(patches)


def _visual_patch_source_count(table: pd.DataFrame) -> int:
    """Count crop examples that can contribute valid visual template patches."""
    count = 0
    for _, row in table.iterrows():
        crop_path = Path(str(row.get("crop_image_path", "")).strip())
        if crop_path.exists():
            count += 1
            continue
        image_path = Path(str(row.get("source_image_path", "")).strip())
        if image_path.exists() and float(row.get("w_px", 0) or 0) > 0 and float(row.get("h_px", 0) or 0) > 0:
            count += 1
    return count


def crop_model_training_summary(crop_metadata: pd.DataFrame) -> dict:
    """Summarize reviewed strips and rectangles available for crop-model fitting."""
    table = _training_table(crop_metadata)
    if table.empty:
        return {
            "training_rows": 0,
            "training_strips": 0,
            "median_width_px": np.nan,
            "median_height_px": np.nan,
            "visual_training_crops": 0,
        }
    return {
        "training_rows": int(len(table)),
        "training_strips": int(table["strip_uid"].nunique()),
        "median_width_px": float(table["w_px"].median()),
        "median_height_px": float(table["h_px"].median()),
        "visual_training_crops": int(_visual_patch_source_count(table)),
    }


def train_crop_box_model(
    crop_metadata: pd.DataFrame,
    model_dir: str | Path,
    n_estimators: int = 300,
    max_depth: int | None = 12,
) -> dict:
    """Fit a geometry regressor and save its bundle with reviewed visual templates."""
    table = _training_table(crop_metadata)
    if len(table) < EXPECTED_TUBES:
        raise ValueError("At least one complete strip with 8 valid crop boxes is required to train the crop model.")
    x = table[CROP_MODEL_FEATURES].astype(float)
    y = table[CROP_MODEL_TARGETS].astype(float)
    model = RandomForestRegressor(
        n_estimators=int(n_estimators),
        max_depth=max_depth,
        random_state=42,
        min_samples_leaf=1,
    )
    model.fit(x, y)
    visual_template, visual_count = _learn_visual_template(table)

    model_id = f"crop_rf_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{model_id}.joblib"
    metadata_path = model_dir / f"{model_id}.json"
    metadata = {
        "model_id": model_id,
        "model_type": "RandomForestRegressor crop box model",
        "training_date": datetime.now().isoformat(timespec="seconds"),
        "training_rows": int(len(table)),
        "training_strips": int(table["strip_uid"].nunique()),
        "feature_columns": CROP_MODEL_FEATURES,
        "target_columns": CROP_MODEL_TARGETS,
        "expected_tubes": EXPECTED_TUBES,
        "median_width_frac": float(table["w_frac"].median()),
        "median_height_frac": float(table["h_frac"].median()),
        "median_width_px": float(table["w_px"].median()),
        "median_height_px": float(table["h_px"].median()),
        "visual_template_size": list(VISUAL_TEMPLATE_SIZE),
        "visual_training_crops": int(visual_count),
        "uses_image_template": visual_template is not None,
        "n_estimators": int(n_estimators),
        "max_depth": max_depth,
        "model_path": str(model_path),
    }
    joblib.dump({"model": model, "metadata": metadata, "visual_template": visual_template}, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (model_dir / "active_crop_model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def list_crop_models(project_root: str | Path) -> pd.DataFrame:
    """Read saved crop-model metadata into a table ordered by filename."""
    model_dir = Path(project_root) / "models" / "cropping"
    rows = []
    for metadata_path in sorted(model_dir.glob("*.json"), reverse=True):
        if metadata_path.name == "active_crop_model.json":
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        # Public releases store portable model paths; resolve them for UI callers.
        model_path = Path(metadata.get('model_path', ''))
        if not model_path.is_absolute() and metadata.get('model_path'):
            metadata['model_path'] = str(Path(project_root) / model_path)
        rows.append(metadata)
    return pd.DataFrame(rows)


def _load_crop_model(model_path: str | Path) -> dict:
    """Resolve a saved crop-model bundle and deserialize its estimator and metadata."""
    return joblib.load(model_path)


def _nonmax_template_boxes(
    response: np.ndarray,
    box_w: int,
    box_h: int,
    expected_count: int,
    image_w: int,
    image_h: int,
) -> list[dict]:
    """Select separated template matches so overlapping peaks do not become duplicate tubes."""
    if response.size == 0:
        return []
    max_candidates = min(int(response.size), max(250, expected_count * 80))
    flat = response.ravel()
    candidate_indexes = np.argpartition(flat, -max_candidates)[-max_candidates:]
    candidate_indexes = candidate_indexes[np.argsort(flat[candidate_indexes])[::-1]]
    boxes: list[dict] = []
    min_center_dx = max(8, int(round(box_w * 0.55)))
    min_center_dy = max(16, int(round(box_h * 0.35)))
    for flat_index in candidate_indexes:
        y, x = np.unravel_index(int(flat_index), response.shape)
        cx = x + box_w / 2.0
        cy = y + box_h / 2.0
        too_close = any(
            abs(cx - (box["x"] + box_w / 2.0)) < min_center_dx
            and abs(cy - (box["y"] + box_h / 2.0)) < min_center_dy
            for box in boxes
        )
        if too_close:
            continue
        boxes.append(
            {
                "x": int(max(0, min(x, image_w - box_w))),
                "y": int(max(0, min(y, image_h - box_h))),
                "score": float(flat[flat_index]),
            }
        )
        if len(boxes) >= expected_count:
            break
    return boxes


def _predict_visual_template_boxes(
    image_path: str | Path,
    visual_template: np.ndarray,
    box_w: int,
    box_h: int,
    expected_count: int,
) -> list[dict]:
    """Match the learned edge template and convert peaks into candidate crop boxes."""
    cv2 = _cv2()
    image = Image.open(image_path).convert("RGB")
    image_w, image_h = image.size
    rgb = np.asarray(image, dtype=np.uint8)
    image.close()
    box_w = max(8, min(int(box_w), image_w))
    box_h = max(16, min(int(box_h), image_h))
    search = _edge_map(rgb)
    template = cv2.resize(visual_template.astype(np.float32), (box_w, box_h), interpolation=cv2.INTER_LINEAR)
    template = (template - float(template.mean())) / (float(template.std()) + 1e-6)
    if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
        return []
    response = cv2.matchTemplate(search.astype(np.float32), template.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    boxes = _nonmax_template_boxes(response, box_w, box_h, expected_count, image_w, image_h)
    if len(boxes) < expected_count:
        return []
    boxes = sorted(boxes[:expected_count], key=lambda box: box["x"])
    for idx, box in enumerate(boxes):
        box.update(
            {
                "tube_position": idx + 1,
                "w": box_w,
                "h": box_h,
                "exclude": False,
                "bottom_trim_fraction": 0.04,
                "source": "visual_crop_model",
            }
        )
        box.pop("score", None)
    return boxes


def predict_crop_boxes(
    image_path: str | Path,
    model_path: str | Path,
    rectangle_size_px: tuple[int, int] | None = None,
    expected_count: int = EXPECTED_TUBES,
) -> list[dict]:
    """Predict tube rectangles using the saved localization model and requested crop dimensions."""
    size = _image_size(image_path)
    if size is None:
        raise FileNotFoundError(f"Image not found or unreadable: {image_path}")
    width, height = size
    bundle = _load_crop_model(model_path)
    model = bundle["model"]
    metadata = bundle.get("metadata", {})
    features = pd.DataFrame(
        [
            {
                "tube_position": position,
                "tube_position_norm": (position - 1) / max(expected_count - 1, 1),
                "image_aspect": width / height,
            }
            for position in range(1, expected_count + 1)
        ]
    )
    predictions = np.asarray(model.predict(features[CROP_MODEL_FEATURES].astype(float)), dtype=float)
    if rectangle_size_px is None:
        box_w = int(round(float(metadata.get("median_width_frac", np.nan)) * width))
        box_h = int(round(float(metadata.get("median_height_frac", np.nan)) * height))
        if box_w <= 0 or box_h <= 0:
            box_w = int(round(np.nanmedian(predictions[:, 2]) * width))
            box_h = int(round(np.nanmedian(predictions[:, 3]) * height))
    else:
        box_w, box_h = [int(v) for v in rectangle_size_px]
    box_w = max(8, min(box_w, width))
    box_h = max(16, min(box_h, height))

    visual_template = bundle.get("visual_template")
    if visual_template is not None:
        try:
            visual_boxes = _predict_visual_template_boxes(
                image_path,
                np.asarray(visual_template, dtype=np.float32),
                box_w,
                box_h,
                expected_count,
            )
            if len(visual_boxes) == expected_count:
                return visual_boxes
        except Exception:
            pass

    boxes = []
    for idx, row in enumerate(predictions):
        cx = float(np.clip(row[0], 0.0, 1.0)) * width
        cy = float(np.clip(row[1], 0.0, 1.0)) * height
        x = int(round(cx - box_w / 2.0))
        y = int(round(cy - box_h / 2.0))
        x = max(0, min(x, width - box_w))
        y = max(0, min(y, height - box_h))
        boxes.append(
            {
                "tube_position": idx + 1,
                "x": x,
                "y": y,
                "w": box_w,
                "h": box_h,
                "exclude": False,
                "bottom_trim_fraction": 0.04,
                "source": "crop_model",
            }
        )
    return boxes
