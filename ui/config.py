"""Define submission-local paths and shared workflow constants.

ROOT is derived from this package, so launching from another working directory
does not select the development database. Configuration is read at import;
restart the server after changing config.json."""

from __future__ import annotations

from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[1]


CONFIG_PATH = ROOT / "config.json"


def _load_boot_config() -> dict:
    """Read the local JSON configuration or use defaults if it is missing or malformed."""
    if not CONFIG_PATH.exists():
        return {}
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _configured_project_data_root() -> Path:
    """Resolve the configured data folder relative to this submission's root by default."""
    configured = _load_boot_config().get("PROJECT_DATA_PATH", "")
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else (ROOT / path)
    return ROOT / "project_data"


PROJECT_DATA = _configured_project_data_root().resolve()


ASSETS = PROJECT_DATA / "assets"


DATA = ASSETS


OUTPUTS = PROJECT_DATA / "outputs"


RAW_DIR = ASSETS / "raw_images"


CORRECTED_DIR = ASSETS / "corrected_images"


CROPS_DIR = ASSETS / "cropped_tubes"


DPV_RAW_DIR = ASSETS / "dpv_raw"


ANALYSIS_CROPS_DIR = ASSETS / "analysis_crops"


MASK_DIR = ASSETS / "masks"


MASK_OVERLAY_DIR = ASSETS / "mask_overlays"


MASK_ARCHIVE_DIR = ASSETS / "mask_archive"


CONFIG_DATA_DIR = PROJECT_DATA / "config"


DB_PATH = PROJECT_DATA / "app.db"


STARTUP_SYNC_MARKER = CONFIG_DATA_DIR / ".startup_sync_complete.json"


LEGACY_DATA = ROOT / "data"


LEGACY_OUTPUTS = ROOT / "outputs"


LEGACY_METADATA_DIR = LEGACY_DATA / "metadata"


METADATA_DIR = OUTPUTS / "metadata"


OVERLAY_DIR = OUTPUTS / "crop_overlays"


ROI_QC_DIR = ASSETS / "roi_qc"


FEATURE_DIR = OUTPUTS / "image_features"


SCORE_DIR = OUTPUTS / "image_scores"


PLOT_DIR = OUTPUTS / "plots"


MODEL_DIR = PROJECT_DATA / "models"


CROP_MODEL_DIR = MODEL_DIR / "cropping"


REPORT_DIR = OUTPUTS / "reports"


MANIFEST_PATH = METADATA_DIR / "manifest.csv"


CROP_METADATA_PATH = METADATA_DIR / "crop_metadata.csv"


ROI_TEMPLATE_PATH = METADATA_DIR / "roi_templates.csv"


TUBE_ROI_OVERRIDE_PATH = METADATA_DIR / "tube_roi_overrides.csv"


COLOR_CORRECTION_PATH = METADATA_DIR / "color_corrections.csv"


FEATURE_CSV = FEATURE_DIR / "image_features.csv"


SCORE_CSV = SCORE_DIR / "image_scores.csv"


MASK_FEATURE_CSV = FEATURE_DIR / "mask_features.csv"


MASK_SCORE_CSV = SCORE_DIR / "mask_scores.csv"


ADVANCED_MASK_TYPES = [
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


MODEL_PATH = MODEL_DIR / "model.joblib"


RESET_DATA_DIRS = [
    RAW_DIR,
    CORRECTED_DIR,
    CROPS_DIR,
    ANALYSIS_CROPS_DIR,
    MASK_DIR,
    MASK_OVERLAY_DIR,
    MASK_ARCHIVE_DIR,
    DPV_RAW_DIR,
    LEGACY_METADATA_DIR,
    METADATA_DIR,
    OVERLAY_DIR,
    ROI_QC_DIR,
    FEATURE_DIR,
    SCORE_DIR,
    PLOT_DIR,
    MODEL_DIR,
    REPORT_DIR,
]


PAGE_NAMES = ["Image Preparation", "Segmentation", "Quantitative Analysis"]


QC_OPTIONS = [
    "ok",
    "crop_fail",
    "roi_fail",
    "bubble",
    "tilted",
    "washing_background_high",
    "exclude",
]


COLOR_CORRECTION_COLUMNS = [
    "strip_uid",
    "date",
    "group_id",
    "set_id",
    "strip_id",
    "raw_image_path",
    "corrected_image_path",
    "correction_mode",
    "reference_roi",
    "measured_rgb_before",
    "measured_rgb_after",
    "target_rgb",
    "channel_gains",
    "correction_date",
]


MASK_PIPELINE_COLUMNS = {
    "mask_based_release_score",
    "area_balanced_release_score",
    "upper_lower_density_ratio",
    "valid_liquid_blue_density",
    "liquid_B_ratio",
    "liquid_blue_area_fraction",
    "liquid_deltaE_vs_NTC",
    "liquid_blue_p50",
    "liquid_blue_p75",
    "liquid_blue_p90",
    "liquid_HSV_S_mean",
    "liquid_LAB_B_mean",
    "hydrogel_blue_density",
    "release_retention_ratio",
    "log_release_retention_ratio",
    "liquid_blue_fraction",
    "area_matched_liquid_blue_density",
    "area_matched_liquid_hydrogel_blue_ratio",
    "area_matched_liquid_B_ratio",
    "hydrogel_B_ratio",
    "area_matched_liquid_minus_hydrogel_B_ratio",
    "deltaE_area_matched_liquid_vs_hydrogel",
    "liquid_only_composite_score",
    "hydrogel_referenced_release_score",
    "combined_liquid_release_score",
}


MASK_PREDICTION_MODES = {
    "mask_based_release_threshold",
    "liquid_only_composite_score_threshold",
    "hydrogel_referenced_release_score_threshold",
    "combined_liquid_release_score_threshold",
}
