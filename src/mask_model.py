"""Train and apply a pixel-level random-forest segmentation model.

Reviewed tube/hydrogel masks supply background, tube/liquid, and hydrogel
labels. Color, normalized position, and local context features describe each
pixel. Class sampling limits image contributions before fitting the forest.
Segmentation supports feature extraction; it is separate from diagnosis."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.mask_analysis import (
    ANALYSIS_SIZE,
    MASK_TYPES,
    analysis_crop_path,
    compute_mask_features,
    derive_scoring_masks,
    load_mask_png,
    mask_path,
    overlay_path,
    prepare_analysis_crop,
    read_analysis_rgb,
    resolve_project_path,
    save_mask_overlay,
    save_mask_png,
)

SEGMENTATION_CLASSES = {
    0: "background_outside_tube",
    1: "tube_body_or_valid_liquid",
    2: "hydrogel_pellet",
}
PIXEL_FEATURE_NAMES = [
    "HSV_H",
    "HSV_S",
    "LAB_A",
    "LAB_B",
    "B_ratio",
    "blue_excess_ratio",
    "relative_blue_excess_z",
    "relative_B_ratio_z",
    "x_norm",
    "y_norm",
    "relative_gradient_z",
]


def _cv2():
    """Import OpenCV only when an image-processing operation is requested."""
    import cv2

    return cv2


def segmentation_model_dir(project_root: str | Path) -> Path:
    """Create and return the project's segmentation-model directory."""
    path = Path(project_root) / "models" / "segmentation"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _active_model_pointer(project_root: str | Path) -> Path:
    """Return the JSON path identifying the selected segmentation model."""
    return segmentation_model_dir(project_root) / "active_segmentation_model.json"


def list_segmentation_models(project_root: str | Path) -> pd.DataFrame:
    """Collect saved segmentation metadata into a newest-first table."""
    rows = []
    for metadata_path in sorted(segmentation_model_dir(project_root).glob("*_metadata.json"), reverse=True):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        metadata["metadata_path"] = str(metadata_path)
        rows.append(metadata)
    return pd.DataFrame(rows)


def active_segmentation_model(project_root: str | Path) -> dict | None:
    """Resolve the active segmentation metadata or fall back to the latest saved model."""
    pointer = _active_model_pointer(project_root)
    if not pointer.exists():
        models = list_segmentation_models(project_root)
        return None if models.empty else models.iloc[0].to_dict()
    try:
        metadata = json.loads(pointer.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    metadata_path = Path(metadata.get("metadata_path", ""))
    if not metadata_path.is_absolute():
        metadata_path = Path(project_root) / metadata_path
    if metadata_path.exists():
        try:
            return json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return metadata
    return metadata


def set_active_segmentation_model(project_root: str | Path, metadata: dict) -> None:
    """Write the active-model pointer using portable project-relative metadata paths."""
    metadata_path = Path(metadata.get("metadata_path", ""))
    try:
        metadata["metadata_path"] = metadata_path.resolve().relative_to(Path(project_root).resolve()).as_posix()
    except (OSError, ValueError):
        metadata["metadata_path"] = str(metadata_path)
    _active_model_pointer(project_root).write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")


def _relative_context_mask(image_rgb: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    """Select a central, sufficiently bright region for within-image normalization."""
    h, w = image_rgb.shape[:2]
    x1 = int(round(w * 0.05))
    x2 = int(round(w * 0.95))
    central = np.zeros((h, w), dtype=bool)
    central[:, max(0, x1) : min(w, x2)] = True
    value = hsv[:, :, 2].astype(np.float32)
    try:
        bright = value > np.percentile(value, 5)
    except IndexError:
        bright = np.ones((h, w), dtype=bool)
    context = central & bright
    if int(context.sum()) < 100:
        context = central
    if int(context.sum()) < 100:
        context = np.ones((h, w), dtype=bool)
    return context


def _robust_z_map(values: np.ndarray, context_mask: np.ndarray) -> np.ndarray:
    """Center values on the context median and scale by robust spread with fallback handling."""
    context_values = values[context_mask & np.isfinite(values)]
    if context_values.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    median = float(np.median(context_values))
    q25, q75 = np.percentile(context_values, [25, 75])
    scale = float((q75 - q25) / 1.349)
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.std(context_values))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return ((values - median) / scale).astype(np.float32)


def extract_pixel_feature_maps(image_rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Build color, normalized-position, relative-color, and gradient channels for every pixel."""
    cv2 = _cv2()
    image = image_rgb.astype(np.float32)
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    blue_excess = np.maximum(0.0, b - (r + g) / 2.0)
    total_rgb = np.maximum(r + g + b, 1.0)
    b_ratio = b / total_rgb
    blue_excess_ratio = blue_excess / total_rgb
    context_mask = _relative_context_mask(image_rgb, hsv)
    relative_blue_excess_z = _robust_z_map(blue_excess_ratio, context_mask)
    relative_b_ratio_z = _robust_z_map(b_ratio, context_mask)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(grad_x, grad_y)
    relative_gradient_z = _robust_z_map(gradient, context_mask)
    h, w = image_rgb.shape[:2]
    y_norm, x_norm = np.indices((h, w), dtype=np.float32)
    x_norm /= max(w - 1, 1)
    y_norm /= max(h - 1, 1)
    return {
        "R": image[:, :, 0],
        "G": image[:, :, 1],
        "B": image[:, :, 2],
        "HSV_H": hsv[:, :, 0],
        "HSV_S": hsv[:, :, 1],
        "HSV_V": hsv[:, :, 2],
        "LAB_L": lab[:, :, 0],
        "LAB_A": lab[:, :, 1],
        "LAB_B": lab[:, :, 2],
        "blue_excess": blue_excess,
        "B_ratio": b_ratio,
        "blue_excess_ratio": blue_excess_ratio,
        "relative_blue_excess_z": relative_blue_excess_z,
        "relative_B_ratio_z": relative_b_ratio_z,
        "x_norm": x_norm,
        "y_norm": y_norm,
        "gradient_magnitude": gradient,
        "relative_gradient_z": relative_gradient_z,
    }


def extract_pixel_features(image_rgb: np.ndarray, feature_names: list[str] | None = None) -> np.ndarray:
    """Flatten aligned feature maps into the per-pixel matrix expected by the forest."""
    feature_names = feature_names or PIXEL_FEATURE_NAMES
    feature_maps = extract_pixel_feature_maps(image_rgb)
    missing = [name for name in feature_names if name not in feature_maps]
    if missing:
        raise ValueError(f"Unsupported pixel feature(s): {missing}")
    stacked = np.dstack([feature_maps[name] for name in feature_names])
    return stacked.reshape(-1, stacked.shape[-1])


def _label_image(tube_body_mask: np.ndarray, hydrogel_mask: np.ndarray) -> np.ndarray:
    """Combine reviewed tube and hydrogel masks into background, liquid/tube, and hydrogel class labels."""
    labels = np.zeros(tube_body_mask.shape, dtype=np.uint8)
    labels[tube_body_mask] = 1
    labels[hydrogel_mask] = 2
    return labels


def eligible_training_samples(mask_records: pd.DataFrame, project_root: str | Path) -> pd.DataFrame:
    """Keep reviewed tube/hydrogel mask pairs whose images and annotation files exist."""
    if mask_records.empty:
        return pd.DataFrame()
    eligible_status = {"accepted", "manually_corrected"}
    rows = []
    for sample_id, group in mask_records.groupby("sample_id"):
        status_values = set(group.get("mask_status", pd.Series(dtype=str)).fillna("").astype(str))
        annotation_values = set(group.get("annotation_status", pd.Series(dtype=str)).fillna("").astype(str))
        if not (status_values | annotation_values) & eligible_status:
            continue
        by_type = {str(row["mask_type"]): row for _, row in group.iterrows()}
        if "tube_body" not in by_type or "hydrogel" not in by_type:
            continue
        tube_path = resolve_project_path(by_type["tube_body"]["mask_path"], project_root)
        hydrogel_path = resolve_project_path(by_type["hydrogel"]["mask_path"], project_root)
        image_path = analysis_crop_path(project_root, str(sample_id))
        if not tube_path.exists() or not hydrogel_path.exists() or not image_path.exists():
            continue
        rows.append(
            {
                "sample_id": str(sample_id),
                "strip_uid": str(group["strip_uid"].dropna().iloc[0]) if "strip_uid" in group and not group["strip_uid"].dropna().empty else "",
                "image_path": str(image_path),
                "tube_body_mask_path": str(tube_path),
                "hydrogel_mask_path": str(hydrogel_path),
                "status": "manually_corrected" if "manually_corrected" in (status_values | annotation_values) else "accepted",
            }
        )
    return pd.DataFrame(rows)


def _sample_training_pixels(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    max_pixels_per_class: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Randomly cap each segmentation class without replacement using the supplied generator."""
    y_flat = labels.reshape(-1)
    selected = []
    counts = {}
    for class_id in sorted(SEGMENTATION_CLASSES):
        idx = np.flatnonzero(y_flat == class_id)
        counts[str(class_id)] = int(idx.size)
        if idx.size == 0:
            continue
        if idx.size > max_pixels_per_class:
            idx = rng.choice(idx, size=max_pixels_per_class, replace=False)
        selected.append(idx)
    if not selected:
        return np.empty((0, features.shape[1])), np.empty((0,), dtype=np.uint8), counts
    selected_idx = np.concatenate(selected)
    return features[selected_idx], y_flat[selected_idx], counts


def train_pixel_mask_model(
    project_root: str | Path,
    mask_records: pd.DataFrame,
    *,
    max_pixels_per_class_per_image: int = 3000,
    n_estimators: int = 120,
    max_depth: int | None = 18,
    random_state: int = 42,
) -> dict:
    """Sample reviewed pixels, fit a random forest, and save the model with training metadata."""
    training_samples = eligible_training_samples(mask_records, project_root)
    if training_samples.empty:
        raise ValueError("No accepted or manually corrected tube_body/hydrogel mask pairs are available for training.")

    rng = np.random.default_rng(random_state)
    x_parts = []
    y_parts = []
    per_image_counts = []
    for _, row in training_samples.iterrows():
        image_rgb = read_analysis_rgb(row["image_path"])
        tube_mask = load_mask_png(row["tube_body_mask_path"])
        hydrogel_mask = load_mask_png(row["hydrogel_mask_path"])
        if tube_mask.shape != image_rgb.shape[:2]:
            continue
        hydrogel_mask = hydrogel_mask & tube_mask
        labels = _label_image(tube_mask, hydrogel_mask)
        features = extract_pixel_features(image_rgb, feature_names=PIXEL_FEATURE_NAMES)
        x, y, counts = _sample_training_pixels(
            features,
            labels,
            max_pixels_per_class=int(max_pixels_per_class_per_image),
            rng=rng,
        )
        if len(y):
            x_parts.append(x)
            y_parts.append(y)
            counts["sample_id"] = row["sample_id"]
            per_image_counts.append(counts)
    if not y_parts:
        raise ValueError("Training masks were found, but no valid labeled pixels could be sampled.")
    x_train = np.vstack(x_parts)
    y_train = np.concatenate(y_parts)
    unique_classes = set(np.unique(y_train).astype(int).tolist())
    if not {1, 2}.issubset(unique_classes):
        raise ValueError("Training requires at least tube-body/liquid and hydrogel/pellet labeled pixels.")

    model = RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_depth=max_depth,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=int(random_state),
        oob_score=True,
        bootstrap=True,
    )
    model.fit(x_train, y_train)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_id = f"pixel_rf_segmentation_{timestamp}"
    model_dir = segmentation_model_dir(project_root)
    model_path = model_dir / f"{model_id}.joblib"
    metadata_path = model_dir / f"{model_id}_metadata.json"
    bundle = {
        "model": model,
        "model_id": model_id,
        "model_type": "pixel_random_forest",
        "feature_names": PIXEL_FEATURE_NAMES,
        "classes": SEGMENTATION_CLASSES,
        "image_size": {"width": ANALYSIS_SIZE[0], "height": ANALYSIS_SIZE[1]},
    }
    joblib.dump(bundle, model_path)
    class_counts = {str(class_id): int((y_train == class_id).sum()) for class_id in sorted(unique_classes)}
    try:
        metadata_model_path = model_path.resolve().relative_to(Path(project_root).resolve()).as_posix()
        metadata_path_value = metadata_path.resolve().relative_to(Path(project_root).resolve()).as_posix()
    except (OSError, ValueError):
        metadata_model_path = str(model_path)
        metadata_path_value = str(metadata_path)
    metadata = {
        "model_id": model_id,
        "model_type": "pixel_random_forest",
        "model_path": metadata_model_path,
        "metadata_path": metadata_path_value,
        "training_date": datetime.now().isoformat(timespec="seconds"),
        "annotated_tube_count": int(len(training_samples)),
        "used_tube_count": int(len(per_image_counts)),
        "classes": SEGMENTATION_CLASSES,
        "feature_list": PIXEL_FEATURE_NAMES,
        "image_size": {"width": ANALYSIS_SIZE[0], "height": ANALYSIS_SIZE[1]},
        "class_pixel_counts": class_counts,
        "per_image_pixel_counts": per_image_counts,
        "performance_summary": {"oob_score": float(getattr(model, "oob_score_", np.nan))},
        "notes": (
            "CPU-light pixel RandomForest trained from accepted/manually corrected mask PNG labels. "
            "Hydrogel prediction includes relative blue-ratio features so the model is less dependent on absolute brightness."
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    set_active_segmentation_model(project_root, metadata)
    return metadata


def _cleanup_tube_mask(mask: np.ndarray) -> np.ndarray:
    """Apply shape cleanup to predicted tube pixels before deriving scoring regions."""
    cv2 = _cv2()
    kernel = np.ones((5, 5), np.uint8)
    cleaned = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return cleaned.astype(bool)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest


def _cleanup_hydrogel_mask(mask: np.ndarray, tube_body_mask: np.ndarray, min_area_px: int = 50) -> np.ndarray:
    """Clean predicted hydrogel components while restricting them to the tube region."""
    cv2 = _cv2()
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx((mask & tube_body_mask).astype(np.uint8), cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    output = np.zeros_like(cleaned, dtype=bool)
    for label in range(1, num_labels):
        if int(stats[label, cv2.CC_STAT_AREA]) >= int(min_area_px):
            output |= labels == label
    return output & tube_body_mask


def load_segmentation_model(project_root: str | Path, model_path: str | Path | None = None) -> dict:
    """Deserialize the selected segmentation estimator and its metadata."""
    if model_path is None or str(model_path) == "":
        metadata = active_segmentation_model(project_root)
        if not metadata:
            raise FileNotFoundError("No active segmentation model is available.")
        model_path = metadata["model_path"]
    model_path = Path(model_path)
    if not model_path.is_absolute():
        model_path = Path(project_root) / model_path
    return joblib.load(model_path)


def predict_masks_for_row(
    row: pd.Series | dict,
    project_root: str | Path,
    *,
    model_path: str | Path | None = None,
    model_bundle: dict[str, Any] | None = None,
    central_width_fraction: float = 0.50,
    upper_y_range: tuple[float, float] = (0.30, 0.50),
    lower_y_range: tuple[float, float] = (0.55, 0.75),
    hydrogel_dilation_px: int = 8,
    min_area_px: int = 200,
    use_area_balancing: bool = True,
) -> dict[str, Any]:
    """Predict pixel classes, clean tube/hydrogel masks, and save masks plus derived features."""
    data = row.to_dict() if isinstance(row, pd.Series) else dict(row)
    sample_id = str(data["sample_id"])
    crop_path = str(data.get("crop_image_path", ""))
    analysis_path_value, image_rgb = prepare_analysis_crop(crop_path, project_root, sample_id)
    bundle = model_bundle if model_bundle is not None else load_segmentation_model(project_root, model_path)
    model = bundle["model"]
    feature_names = bundle.get("feature_names") or PIXEL_FEATURE_NAMES
    labels = model.predict(extract_pixel_features(image_rgb, feature_names=feature_names)).reshape(image_rgb.shape[:2])
    tube_mask = _cleanup_tube_mask(labels > 0)
    hydrogel_mask = _cleanup_hydrogel_mask(labels == 2, tube_mask)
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
    outputs: dict[str, Any] = {
        "analysis_crop_path": analysis_path_value,
        "qc_flags": sorted(set(flags)),
        "model_id": bundle.get("model_id", ""),
    }
    for mask_type in MASK_TYPES:
        if mask_type in masks:
            outputs[f"{mask_type}_path"] = save_mask_png(masks[mask_type], mask_path(project_root, sample_id, mask_type))
    outputs["overlay_path"] = save_mask_overlay(image_rgb, masks, overlay_path(project_root, sample_id))
    outputs["features"] = compute_mask_features(image_rgb, masks, sorted(set(flags)))
    return outputs
