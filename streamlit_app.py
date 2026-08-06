from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.elements.image as _streamlit_image_module
from streamlit.elements.lib.image_utils import image_to_url as _streamlit_image_to_url
from streamlit.elements.lib.layout_utils import LayoutConfig
from PIL import Image, ImageDraw


if not hasattr(_streamlit_image_module, "image_to_url"):
    def _drawable_canvas_image_to_url(image, width, clamp, channels, output_format, image_id):
        return _streamlit_image_to_url(
            image,
            layout_config=LayoutConfig(width=width),
            clamp=clamp,
            channels=channels,
            output_format=output_format,
            image_id=image_id,
        )

    _streamlit_image_module.image_to_url = _drawable_canvas_image_to_url

from streamlit_drawable_canvas import st_canvas

from src.composite_scoring import apply_composite_score
from src.crop_tubes import crop_all_tubes
from src.database import (
    export_csv_tables,
    export_project_bundle,
    get_connection,
    import_project_bundle,
    init_db,
    load_project_summary as db_load_project_summary,
    load_mask_features as db_load_mask_features,
    load_mask_records as db_load_mask_records,
    load_mask_scores as db_load_mask_scores,
    prune_legacy_duplicate_records,
    save_color_correction as db_save_color_correction,
    save_image_features as db_save_image_features,
    save_image_scores as db_save_image_scores,
    save_mask_features as db_save_mask_features,
    save_mask_record as db_save_mask_record,
    save_mask_scores as db_save_mask_scores,
    save_model_record as db_save_model_record,
    save_prediction_result as db_save_prediction_result,
    save_roi_override as db_save_roi_override,
    save_roi_template as db_save_roi_template,
    save_strip as db_save_strip,
    save_training_run as db_save_training_run,
    save_tube as db_save_tube,
)
from src.feature_extraction import FEATURE_COLUMNS, extract_features_from_manifest, save_roi_overlay_for_template
from src.image_io import read_rgb, write_rgb
from src.metadata_manager import (
    CROP_METADATA_COLUMNS,
    MANIFEST_COLUMNS,
    ROLES,
    build_manifest_row,
    clean_optional_text,
    concentration_label_for_role,
    date_token,
    load_crop_metadata as metadata_load_crop_metadata,
    load_manifest as metadata_load_manifest,
    normalize_group_id,
    reference_roi_to_text,
    roi_template_id_for_strip,
    roi_template_id_for_tube,
    sample_id_for,
    save_crop_metadata,
    save_manifest as save_manifest_csv,
    strip_uid_for,
    target_label_for_role,
    upsert_rows,
)
from src.mask_scoring import apply_mask_composite_scores
from src.plotting import (
    plot_score_by_concentration,
    plot_score_vs_log_concentration,
    plot_target_onoff_roc,
    plot_target_onoff_score,
    plot_target_onoff_score_distribution,
)
from src.prediction import available_prediction_modes, load_model_bundle, predict_with_model
from src.reference_correction import correct_image_with_reference
from src.roi_manager import (
    blank_template,
    clear_tube_body_mask,
    get_effective_template,
    get_strip_template,
    get_template_by_id,
    has_required_rois,
    load_roi_templates,
    mask_points_from_canvas_json,
    rect_from_canvas_json,
    save_roi_templates,
    set_roi_rect,
    set_tube_body_polygon,
    set_tube_body_trapezoid,
    sort_polygon_points_clockwise,
    template_to_tube_body_mask_spec,
    upsert_template,
)
from src.scoring import compute_image_scores
from src.training import (
    MASK_LOGISTIC_TOP_FEATURE_POOL,
    MASK_REDUCED_FEATURE_COLUMNS,
    candidate_feature_columns,
    labeled_training_rows,
    merge_feature_score_tables,
    train_feature_models,
    training_readiness,
    unavailable_feature_columns,
)
from src.tube_detection import boxes_to_dataframe, detect_tube_boxes, draw_tube_overlay


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"


def _load_boot_config() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _configured_project_data_root() -> Path:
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

PAGE_NAMES = [
    "Home",
    "Upload",
    "Crop",
    "Masking",
    "Review",
    "Annotate",
    "Score",
    "Models",
    "Predict",
    "Settings",
]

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


def ensure_project_dirs() -> None:
    for path in [
        PROJECT_DATA,
        ASSETS,
        RAW_DIR,
        CORRECTED_DIR,
        CROPS_DIR,
        ANALYSIS_CROPS_DIR,
        MASK_DIR,
        MASK_OVERLAY_DIR,
        MASK_ARCHIVE_DIR,
        DPV_RAW_DIR,
        CONFIG_DATA_DIR,
        METADATA_DIR,
        OVERLAY_DIR,
        ROI_QC_DIR,
        FEATURE_DIR,
        SCORE_DIR,
        PLOT_DIR,
        MODEL_DIR,
        CROP_MODEL_DIR,
        REPORT_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
    init_db(DB_PATH)
    prune_legacy_duplicate_records(DB_PATH)
    first_sync = not STARTUP_SYNC_MARKER.exists()
    if first_sync:
        migrate_legacy_metadata_files()
        hydrate_csv_exports_from_db()
    identity_changes = migrate_feature_score_identity_files()
    needs_csv_sync = database_needs_initial_csv_sync()
    if first_sync or needs_csv_sync or any(identity_changes.values()):
        if first_sync or needs_csv_sync:
            sync_existing_csvs_to_db()
        elif any(identity_changes.values()):
            if FEATURE_CSV.exists():
                sync_features_to_db(pd.read_csv(FEATURE_CSV))
            if SCORE_CSV.exists():
                sync_scores_to_db(pd.read_csv(SCORE_CSV))
        prune_legacy_duplicate_records(DB_PATH)
        STARTUP_SYNC_MARKER.write_text(
            json.dumps({"completed_at": datetime.now().isoformat(timespec="seconds")}, indent=2),
            encoding="utf-8",
        )


def file_cache_stamp(path: str | Path) -> tuple[int, int]:
    path = Path(path)
    if not path.exists():
        return (0, 0)
    stat = path.stat()
    return (int(stat.st_mtime_ns), int(stat.st_size))


def directory_cache_stamp(path: str | Path, pattern: str = "*.json") -> tuple[int, int, int]:
    path = Path(path)
    if not path.exists():
        return (0, 0, 0)
    mtimes = []
    total_size = 0
    for child in path.glob(pattern):
        if not child.is_file():
            continue
        stat = child.stat()
        mtimes.append(int(stat.st_mtime_ns))
        total_size += int(stat.st_size)
    return (max(mtimes) if mtimes else 0, len(mtimes), total_size)


@st.cache_data(show_spinner=False)
def cached_load_manifest(path_value: str, cache_stamp: tuple[int, int]) -> pd.DataFrame:
    return metadata_load_manifest(Path(path_value))


def load_manifest(path: str | Path) -> pd.DataFrame:
    return cached_load_manifest(str(Path(path)), file_cache_stamp(path)).copy()


@st.cache_data(show_spinner=False)
def cached_load_crop_metadata(path_value: str, cache_stamp: tuple[int, int]) -> pd.DataFrame:
    return metadata_load_crop_metadata(Path(path_value))


def load_crop_metadata(path: str | Path) -> pd.DataFrame:
    return cached_load_crop_metadata(str(Path(path)), file_cache_stamp(path)).copy()


@st.cache_data(show_spinner=False)
def cached_load_mask_records(db_path_value: str, cache_stamp: tuple[int, int]) -> pd.DataFrame:
    return db_load_mask_records(Path(db_path_value))


def load_mask_records(db_path: str | Path) -> pd.DataFrame:
    return cached_load_mask_records(str(Path(db_path)), file_cache_stamp(db_path)).copy()


@st.cache_data(show_spinner=False)
def cached_load_mask_features(db_path_value: str, cache_stamp: tuple[int, int]) -> pd.DataFrame:
    return db_load_mask_features(Path(db_path_value))


def load_mask_features(db_path: str | Path) -> pd.DataFrame:
    return cached_load_mask_features(str(Path(db_path)), file_cache_stamp(db_path)).copy()


@st.cache_data(show_spinner=False)
def cached_load_mask_scores(db_path_value: str, cache_stamp: tuple[int, int]) -> pd.DataFrame:
    return db_load_mask_scores(Path(db_path_value))


def load_mask_scores(db_path: str | Path) -> pd.DataFrame:
    return cached_load_mask_scores(str(Path(db_path)), file_cache_stamp(db_path)).copy()


@st.cache_data(show_spinner=False)
def cached_load_project_summary(
    db_path_value: str,
    project_root_value: str,
    cache_stamp: tuple[int, int],
) -> dict:
    return db_load_project_summary(Path(db_path_value), Path(project_root_value))


def load_project_summary(db_path: str | Path, project_root: str | Path | None = None) -> dict:
    root = Path(project_root or Path(db_path).parent)
    return dict(cached_load_project_summary(str(Path(db_path)), str(root), file_cache_stamp(db_path)))


@st.cache_data(show_spinner=False)
def cached_list_crop_models(project_root_value: str, cache_stamp: tuple[int, int, int]) -> pd.DataFrame:
    from src.crop_model import list_crop_models

    return list_crop_models(Path(project_root_value))


def load_crop_model_table() -> pd.DataFrame:
    return cached_list_crop_models(str(PROJECT_DATA), directory_cache_stamp(CROP_MODEL_DIR)).copy()


@st.cache_data(show_spinner=False)
def cached_list_segmentation_models(project_root_value: str, cache_stamp: tuple[int, int, int]) -> pd.DataFrame:
    from src.mask_model import list_segmentation_models

    return list_segmentation_models(Path(project_root_value))


def load_segmentation_model_table() -> pd.DataFrame:
    return cached_list_segmentation_models(str(PROJECT_DATA), directory_cache_stamp(MODEL_DIR / "segmentation")).copy()


def clear_cached_project_tables() -> None:
    # Review note: call this after direct DB/CSV writes when the same rerun needs freshly written rows.
    cached_load_manifest.clear()
    cached_load_crop_metadata.clear()
    cached_load_mask_records.clear()
    cached_load_mask_features.clear()
    cached_load_mask_scores.clear()
    cached_load_project_summary.clear()
    cached_list_crop_models.clear()
    cached_list_segmentation_models.clear()


def _copy_tree_contents_if_missing(source: Path, destination: Path) -> None:
    if not source.exists():
        return
    destination.mkdir(parents=True, exist_ok=True)
    for child in source.iterdir():
        target = destination / child.name
        if target.exists():
            continue
        if child.is_dir():
            shutil.copytree(child, target)
        else:
            shutil.copy2(child, target)


def database_needs_initial_csv_sync() -> bool:
    if not DB_PATH.exists():
        return True
    try:
        with get_connection(DB_PATH) as conn:
            counts = [
                int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
                for table in ["strips", "tubes", "image_features", "image_scores", "model_registry"]
            ]
    except Exception:
        return True
    if any(counts):
        return False
    return any(path.exists() for path in [CROP_METADATA_PATH, MANIFEST_PATH, FEATURE_CSV, SCORE_CSV, MODEL_PATH])


def migrate_legacy_metadata_files() -> None:
    legacy_pairs = [
        (LEGACY_DATA / "raw_images", RAW_DIR),
        (LEGACY_DATA / "corrected_images", CORRECTED_DIR),
        (LEGACY_DATA / "cropped_tubes", CROPS_DIR),
        (LEGACY_DATA / "dpv_raw", DPV_RAW_DIR),
        (LEGACY_OUTPUTS / "metadata", METADATA_DIR),
        (LEGACY_OUTPUTS / "crop_overlays", OVERLAY_DIR),
        (LEGACY_OUTPUTS / "roi_qc", ROI_QC_DIR),
        (LEGACY_OUTPUTS / "image_features", FEATURE_DIR),
        (LEGACY_OUTPUTS / "image_scores", SCORE_DIR),
        (LEGACY_OUTPUTS / "plots", PLOT_DIR),
        (LEGACY_OUTPUTS / "models", MODEL_DIR),
        (LEGACY_OUTPUTS / "reports", REPORT_DIR),
    ]
    for source, destination in legacy_pairs:
        _copy_tree_contents_if_missing(source, destination)

    for name in ["manifest.csv", "crop_metadata.csv"]:
        legacy_path = LEGACY_METADATA_DIR / name
        output_path = METADATA_DIR / name
        if legacy_path.exists() and not output_path.exists():
            shutil.copy2(legacy_path, output_path)
    legacy_roi_path = LEGACY_METADATA_DIR / "roi_templates.csv"
    if legacy_roi_path.exists():
        legacy_rois = load_roi_templates(legacy_roi_path)
        if not legacy_rois.empty:
            strip_rois = legacy_rois[legacy_rois["scope"].fillna("").astype(str) != "tube"].copy()
            tube_rois = legacy_rois[legacy_rois["scope"].fillna("").astype(str) == "tube"].copy()
            if not ROI_TEMPLATE_PATH.exists():
                save_roi_templates(strip_rois, ROI_TEMPLATE_PATH)
            if not TUBE_ROI_OVERRIDE_PATH.exists():
                save_roi_templates(tube_rois, TUBE_ROI_OVERRIDE_PATH)
    normalize_roi_metadata_files()


def normalize_roi_metadata_files() -> None:
    if not ROI_TEMPLATE_PATH.exists():
        return
    templates = load_roi_templates(ROI_TEMPLATE_PATH)
    tube_rows = templates[templates["scope"].fillna("").astype(str) == "tube"].copy()
    if tube_rows.empty:
        return
    overrides = load_tube_roi_overrides()
    for _, row in tube_rows.iterrows():
        overrides = upsert_template(overrides, row.to_dict())
    strip_rows = templates[templates["scope"].fillna("").astype(str) != "tube"].copy()
    save_roi_templates(strip_rows, ROI_TEMPLATE_PATH)
    save_roi_templates(overrides, TUBE_ROI_OVERRIDE_PATH)


def _is_safe_project_path(path: Path) -> bool:
    try:
        root = ROOT.resolve()
        project_root = PROJECT_DATA.resolve()
        resolved = path.resolve()
        return resolved == root or root in resolved.parents or resolved == project_root or project_root in resolved.parents
    except OSError:
        return False


def reset_saved_data() -> dict:
    deleted_files = 0
    deleted_dirs = 0
    reset_dirs = []

    for directory in RESET_DATA_DIRS:
        directory = Path(directory)
        if not _is_safe_project_path(directory):
            raise ValueError(f"Refusing to reset outside project directory: {directory}")
        directory.mkdir(parents=True, exist_ok=True)

        for child in list(directory.iterdir()):
            if child.name == ".gitkeep":
                continue
            if not _is_safe_project_path(child):
                raise ValueError(f"Refusing to delete outside project directory: {child}")
            if child.is_dir():
                shutil.rmtree(child)
                deleted_dirs += 1
            else:
                child.unlink()
                deleted_files += 1

        (directory / ".gitkeep").touch()
        reset_dirs.append(str(directory))

    if DB_PATH.exists():
        if not _is_safe_project_path(DB_PATH):
            raise ValueError(f"Refusing to delete database outside project directory: {DB_PATH}")
        DB_PATH.unlink()
        deleted_files += 1
    init_db(DB_PATH)

    return {
        "deleted_files": deleted_files,
        "deleted_dirs": deleted_dirs,
        "reset_dirs": reset_dirs,
    }


def clean_token(value: str, fallback: str) -> str:
    text = "".join(ch for ch in str(value).strip() if ch.isalnum() or ch in ("-", "_"))
    return text or fallback


def page_slug(page_name: str) -> str:
    normalized = page_name.lower().replace("/", " ").replace("-", " ").replace("_", " ")
    return " ".join(normalized.split())


def page_from_query_param() -> str:
    requested = st.query_params.get("page", "") or os.environ.get("MALARIA_APP_PAGE", "")
    requested_slug = page_slug(requested)
    aliases = {
        "upload image set": "Upload",
        "upload register strip": "Upload",
        "color correction": "Crop",
        "color correction tube cropping": "Crop",
        "crop review": "Crop",
        "auto tube hydrogel detection": "Masking",
        "advanced masks": "Masking",
        "advanced mask scoring": "Masking",
        "advanced mask based scoring": "Masking",
        "detect": "Masking",
        "masking": "Masking",
        "mask review": "Review",
        "mask review correction": "Review",
        "tube annotation": "Annotate",
        "feature extraction": "Score",
        "feature scoring": "Score",
        "scoring": "Score",
        "training": "Models",
        "training model builder": "Models",
        "model builder": "Models",
        "clinical prediction": "Predict",
        "predict clinical strip": "Predict",
        "project database": "Settings",
        "settings": "Settings",
        "settings server": "Settings",
        "delete strip data": "Settings",
        "legacy manual roi workflow": "Settings",
        "legacy manual roi scoring": "Settings",
        "legacy manual roi model builder": "Settings",
        "roi editor": "Settings",
    }
    if requested_slug in aliases:
        return aliases[requested_slug]
    for page_name in PAGE_NAMES:
        if requested == page_name or requested_slug == page_slug(page_name):
            return page_name
    return PAGE_NAMES[0]


def sync_page_query_param() -> None:
    selected = st.session_state.get("workflow_page", PAGE_NAMES[0])
    if st.query_params.get("page") != selected:
        st.query_params["page"] = selected


def go_to_page(page_name: str) -> None:
    if page_name in PAGE_NAMES:
        st.session_state["_pending_workflow_page"] = page_name
        st.query_params["page"] = page_name


def back_to_home(key_suffix: str = "") -> None:
    if st.session_state.get("workflow_page") != "Home":
        suffix = clean_token(key_suffix or str(st.session_state.get("workflow_page", "page")), "page")
        st.button("Back to Home", key=f"back_to_home_{suffix}", on_click=go_to_page, args=("Home",))


def probability_threshold_slider(label: str, key: str, default: float) -> float:
    preset_param = f"{key}_preset"
    preset_value = st.query_params.get(preset_param)
    if preset_value is not None:
        try:
            st.session_state[key] = min(1.0, max(0.0, float(preset_value)))
        except (TypeError, ValueError):
            pass
        try:
            del st.query_params[preset_param]
        except KeyError:
            pass

    value = st.slider(label, 0.0, 1.0, default, 0.01, key=key)
    page = st.session_state.get("workflow_page", "Predict")
    tick_links = []
    for tick in [0.2, 0.4, 0.6, 0.8]:
        tick_links.append(
            f'<a href="?page={page}&{preset_param}={tick:.1f}" '
            f'style="position:absolute; left:{tick * 100:.0f}%; transform:translateX(-50%); '
            f'top:0; color:#dcecff; text-decoration:none; text-align:center;" '
            f'title="Set {label} to {tick:.1f}">'
            f'<span style="display:block; color:#b794ff;">|</span>{tick:.1f}</a>'
        )
    st.markdown(
        f"""
        <div style="position:relative; height:2.3rem; margin-top:-0.7rem; margin-bottom:0.55rem;
                    color:rgba(250,250,250,0.72); font-size:0.78rem;">
          <span style="position:absolute; left:0; top:0.35rem;">0.0</span>
          {"".join(tick_links)}
          <span style="position:absolute; right:0; top:0.35rem;">1.0</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return float(value)


def page_header(title: str, caption: str | None = None) -> None:
    back_to_home(page_slug(title))
    st.header(title)
    if caption:
        st.write(caption)


def load_app_config() -> dict:
    default = {"LOCAL_SERVER_CONTROL": False, "PROJECT_DATA_PATH": str(PROJECT_DATA)}
    if not CONFIG_PATH.exists():
        return default
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default
    return {**default, **data}


def save_app_config(config: dict) -> None:
    CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")


def streamlit_url() -> str:
    if os.environ.get("STREAMLIT_SERVER_PORT"):
        return f"http://localhost:{os.environ['STREAMLIT_SERVER_PORT']}"
    return "http://localhost:8501"


def is_existing_path(value) -> bool:
    if value is None or pd.isna(value):
        return False
    text = str(value).strip()
    return bool(text) and text.lower() != "nan" and Path(text).exists()


def json_text(value: dict | list | tuple) -> str:
    return json.dumps(value, sort_keys=True)


def row_is_excluded(row: pd.Series | dict) -> bool:
    data = row.to_dict() if isinstance(row, pd.Series) else row
    role = str(data.get("role", "")).strip()
    qc_status = str(data.get("qc_status", "")).strip().lower()
    return role == "Exclude" or qc_status == "exclude"


def crop_row_is_excluded(row: pd.Series | dict) -> bool:
    data = row.to_dict() if isinstance(row, pd.Series) else row
    return str(data.get("exclude", "")).strip().lower() in {"true", "1", "yes"}


def default_prediction_role(position: int, crop_row: pd.Series | dict | None = None) -> str:
    if crop_row is not None and crop_row_is_excluded(crop_row):
        return "Exclude"
    if int(position) == 1:
        return "NTC"
    if int(position) == 2:
        return "Standard / Calibration"
    return "Clinical Sample"


def db_strip_id(date_value, set_id: str, strip_id: str, group_id: str = "", strip_uid: str = "") -> str:
    return clean_optional_text(strip_uid) or strip_uid_for(date_value, group_id, set_id, strip_id)


def strip_id_from_db(value: str) -> str:
    parts = str(value).split("__", 2)
    return parts[2] if len(parts) == 3 else str(value)


def strip_display_label(row: pd.Series | dict) -> str:
    data = row.to_dict() if isinstance(row, pd.Series) else row
    return f"{data.get('date', '')} | {data.get('group_id', 'default_group')} | {data.get('set_id', '')} | {data.get('strip_id', '')}"


def abs_project_path(value) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    path = Path(text)
    if path.is_absolute():
        return str(path)
    return str(PROJECT_DATA / path)


def portable_project_file_path(value, destination_dir: Path) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    path = Path(text)
    try:
        if path.is_absolute() and (path.resolve() == PROJECT_DATA or PROJECT_DATA.resolve() in path.resolve().parents):
            return str(path)
    except OSError:
        pass
    candidate = destination_dir / path.name
    if candidate.exists():
        return str(candidate)
    return text


def active_model_path() -> Path:
    try:
        init_db(DB_PATH)
        with get_connection(DB_PATH) as conn:
            active = conn.execute(
                "SELECT model_path FROM model_registry WHERE is_active = 1 ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
    except Exception:
        active = None
    if active and active["model_path"]:
        path = Path(active["model_path"])
        return path if path.is_absolute() else PROJECT_DATA / path
    return MODEL_PATH


def roi_rect_dict(row: pd.Series | dict, prefix: str) -> dict | None:
    data = row.to_dict() if isinstance(row, pd.Series) else row
    fields = [f"{prefix}_x1_frac", f"{prefix}_y1_frac", f"{prefix}_x2_frac", f"{prefix}_y2_frac"]
    values = []
    for field in fields:
        try:
            values.append(float(data.get(field)))
        except (TypeError, ValueError):
            return None
    if values[2] <= values[0] or values[3] <= values[1]:
        return None
    return {"x1_frac": values[0], "y1_frac": values[1], "x2_frac": values[2], "y2_frac": values[3]}


def tube_body_mask_dict(row: pd.Series | dict) -> dict | None:
    spec = template_to_tube_body_mask_spec(row)
    if spec is None:
        return None
    return spec


def sync_crop_metadata_to_db(crop_meta: pd.DataFrame) -> None:
    if crop_meta.empty:
        return
    manifest = load_manifest(MANIFEST_PATH)
    manifest_by_sample = manifest.set_index("sample_id").to_dict("index") if not manifest.empty else {}
    for _, first in crop_meta.drop_duplicates(["strip_uid"]).iterrows():
        group_id = normalize_group_id(first.get("group_id", ""))
        strip_uid = str(first.get("strip_uid", "") or "").strip() or strip_uid_for(first["date"], group_id, first["set_id"], first["strip_id"])
        strip_key = db_strip_id(first["date"], first["set_id"], first["strip_id"], group_id=group_id, strip_uid=strip_uid)
        db_save_strip(
            DB_PATH,
            strip_uid=strip_key,
            strip_id=str(first.get("strip_id", "")),
            group_id=group_id,
            date=first.get("date", ""),
            set_id=first.get("set_id", ""),
            reaction_time_min=first.get("reaction_time_min", ""),
            raw_image_path=portable_project_file_path(first.get("raw_image_path", ""), RAW_DIR),
            corrected_image_path=portable_project_file_path(first.get("corrected_image_path", ""), CORRECTED_DIR),
            correction_mode="registered",
            project_root=PROJECT_DATA,
        )
    for _, row in crop_meta.iterrows():
        position = int(row["tube_position"])
        group_id = normalize_group_id(row.get("group_id", ""))
        strip_uid = str(row.get("strip_uid", "") or "").strip() or strip_uid_for(row["date"], group_id, row["set_id"], row["strip_id"])
        sample_id = sample_id_for(row["date"], row["set_id"], row["strip_id"], position, group_id=group_id, strip_uid=strip_uid)
        old = manifest_by_sample.get(sample_id, {})
        crop_box = {
            "x": row.get("x", ""),
            "y": row.get("y", ""),
            "w": row.get("w", ""),
            "h": row.get("h", ""),
            "exclude": row.get("exclude", ""),
            "bottom_trim_fraction": row.get("bottom_trim_fraction", ""),
            "source": row.get("source", ""),
        }
        db_save_tube(
            DB_PATH,
            sample_id=sample_id,
            strip_uid=db_strip_id(row["date"], row["set_id"], row["strip_id"], group_id=group_id, strip_uid=strip_uid),
            strip_id=str(row.get("strip_id", "")),
            date=str(row.get("date", "")),
            group_id=group_id,
            set_id=str(row.get("set_id", "")),
            tube_position=position,
            crop_image_path=portable_project_file_path(row.get("crop_image_path", old.get("crop_image_path", "")), CROPS_DIR),
            roi_overlay_path=old.get("roi_overlay_path", ""),
            role=old.get("role", "Clinical Sample"),
            sample_name=old.get("sample_name", ""),
            concentration_M=old.get("concentration_M", ""),
            concentration_label=old.get("concentration_label", ""),
            target_label=old.get("target_label", ""),
            qc_status=old.get("qc_status", "ok"),
            notes=old.get("notes", ""),
            crop_box=crop_box,
            project_root=PROJECT_DATA,
        )


def sync_manifest_to_db(manifest: pd.DataFrame) -> None:
    if manifest.empty:
        return
    crop_meta = load_crop_metadata(CROP_METADATA_PATH)
    crop_by_sample: dict[str, dict] = {}
    if not crop_meta.empty:
        for _, crop in crop_meta.iterrows():
            group_id = normalize_group_id(crop.get("group_id", ""))
            strip_uid = str(crop.get("strip_uid", "") or "").strip() or strip_uid_for(crop["date"], group_id, crop["set_id"], crop["strip_id"])
            sample_id = sample_id_for(
                crop["date"],
                crop["set_id"],
                crop["strip_id"],
                int(crop["tube_position"]),
                group_id=group_id,
                strip_uid=strip_uid,
            )
            crop_by_sample[sample_id] = crop.to_dict()
    for _, first in manifest.drop_duplicates(["strip_uid"]).iterrows():
        group_id = normalize_group_id(first.get("group_id", ""))
        strip_uid = str(first.get("strip_uid", "") or "").strip() or strip_uid_for(first["date"], group_id, first["set_id"], first["strip_id"])
        strip_key = db_strip_id(first["date"], first["set_id"], first["strip_id"], group_id=group_id, strip_uid=strip_uid)
        db_save_strip(
            DB_PATH,
            strip_uid=strip_key,
            strip_id=str(first.get("strip_id", "")),
            group_id=group_id,
            date=first.get("date", ""),
            set_id=first.get("set_id", ""),
            reaction_time_min=first.get("reaction_time_min", ""),
            raw_image_path=portable_project_file_path(first.get("raw_image_path", ""), RAW_DIR),
            corrected_image_path=portable_project_file_path(first.get("corrected_image_path", ""), CORRECTED_DIR),
            correction_mode="manual_reference_roi" if str(first.get("corrected_image_path", "")) else "",
            project_root=PROJECT_DATA,
        )
    for _, row in manifest.iterrows():
        sample_id = str(row["sample_id"])
        group_id = normalize_group_id(row.get("group_id", ""))
        strip_uid = str(row.get("strip_uid", "") or "").strip() or strip_uid_for(row["date"], group_id, row["set_id"], row["strip_id"])
        crop = crop_by_sample.get(sample_id, {})
        crop_box = {
            "x": crop.get("x", ""),
            "y": crop.get("y", ""),
            "w": crop.get("w", ""),
            "h": crop.get("h", ""),
            "exclude": crop.get("exclude", ""),
            "bottom_trim_fraction": crop.get("bottom_trim_fraction", ""),
            "source": crop.get("source", ""),
        }
        overlay_path = ROI_QC_DIR / f"{sample_id}_roi_overlay.png"
        db_save_tube(
            DB_PATH,
            sample_id=sample_id,
            strip_uid=db_strip_id(row["date"], row["set_id"], row["strip_id"], group_id=group_id, strip_uid=strip_uid),
            strip_id=str(row.get("strip_id", "")),
            date=str(row.get("date", "")),
            group_id=group_id,
            set_id=str(row.get("set_id", "")),
            tube_position=int(row["tube_position"]),
            crop_image_path=portable_project_file_path(row.get("crop_image_path", ""), CROPS_DIR),
            roi_overlay_path=str(overlay_path) if overlay_path.exists() else "",
            role=row.get("role", ""),
            sample_name=row.get("sample_name", ""),
            concentration_M=row.get("concentration_M", ""),
            concentration_label=row.get("concentration_label", ""),
            target_label=row.get("target_label", ""),
            qc_status=row.get("qc_status", ""),
            notes=row.get("notes", ""),
            crop_box=crop_box,
            project_root=PROJECT_DATA,
        )


def save_manifest(df: pd.DataFrame, path: str | Path) -> None:
    save_manifest_csv(df, path)
    sync_manifest_to_db(load_manifest(path))


def sync_roi_templates_to_db(templates: pd.DataFrame, *, overrides: bool = False) -> None:
    if templates.empty:
        return
    manifest = load_manifest(MANIFEST_PATH)
    for _, row in templates.iterrows():
        if overrides:
            try:
                position = int(row.get("tube_position", 0))
            except (TypeError, ValueError):
                position = 0
            if not position:
                continue
            group_id = normalize_group_id(row.get("group_id", ""))
            strip_uid = str(row.get("strip_uid", "") or "").strip() or strip_uid_for(
                row.get("date", ""),
                group_id,
                row.get("set_id", ""),
                row.get("strip_id", ""),
            )
            sample_id = sample_id_for(
                row.get("date", ""),
                row.get("set_id", ""),
                row.get("strip_id", ""),
                position,
                group_id=group_id,
                strip_uid=strip_uid,
            )
            if not manifest.empty and sample_id not in set(manifest["sample_id"].astype(str)):
                continue
            db_save_roi_override(
                DB_PATH,
                override_id=str(row.get("roi_template_id", "")),
                sample_id=sample_id,
                liquid_roi=roi_rect_dict(row, "liquid"),
                pellet_roi=roi_rect_dict(row, "pellet"),
                background_roi=roi_rect_dict(row, "background"),
                tube_body_mask=tube_body_mask_dict(row),
                mask_type=str(row.get("mask_type", "")),
            )
        else:
            group_id = normalize_group_id(row.get("group_id", ""))
            strip_uid = str(row.get("strip_uid", "") or "").strip() or strip_uid_for(
                row.get("date", ""),
                group_id,
                row.get("set_id", ""),
                row.get("strip_id", ""),
            )
            strip_key = db_strip_id(
                row.get("date", ""),
                row.get("set_id", ""),
                row.get("strip_id", ""),
                group_id=group_id,
                strip_uid=strip_uid,
            )
            db_save_strip(
                DB_PATH,
                strip_uid=strip_key,
                strip_id=str(row.get("strip_id", "")),
                group_id=group_id,
                date=row.get("date", ""),
                set_id=row.get("set_id", ""),
                project_root=PROJECT_DATA,
            )
            db_save_roi_template(
                DB_PATH,
                roi_template_id=str(row.get("roi_template_id", "")),
                strip_uid=strip_key,
                strip_id=str(row.get("strip_id", "")),
                liquid_roi=roi_rect_dict(row, "liquid"),
                pellet_roi=roi_rect_dict(row, "pellet"),
                background_roi=roi_rect_dict(row, "background"),
                tube_body_mask=tube_body_mask_dict(row),
                mask_type=str(row.get("mask_type", "")),
            )


def sync_features_to_db(features: pd.DataFrame) -> None:
    if features.empty:
        return
    feature_columns = [column for column in FEATURE_COLUMNS if column in features.columns]
    for _, row in features.iterrows():
        db_save_image_features(
            DB_PATH,
            sample_id=str(row["sample_id"]),
            feature_values={column: row.get(column) for column in feature_columns},
        )


def sync_scores_to_db(scores: pd.DataFrame) -> None:
    if scores.empty:
        return
    for _, row in scores.iterrows():
        db_save_image_scores(
            DB_PATH,
            sample_id=str(row["sample_id"]),
            raw_score=row.get("raw_score"),
            secondary_raw_score=row.get("secondary_raw_score"),
            ntc_normalized_score=row.get("ntc_normalized_score"),
            normalized_score=row.get("normalized_score"),
            normalized_score_clipped=row.get("normalized_score_clipped"),
            score_metric_used="blue_release_score",
        )


def canonical_tube_identity_lookup() -> dict[tuple[str, str, str, str, int], dict]:
    manifest = load_manifest(MANIFEST_PATH)
    if manifest.empty:
        return {}
    lookup: dict[tuple[str, str, str, str, int], dict] = {}
    for _, row in manifest.iterrows():
        try:
            position = int(row.get("tube_position", 0))
        except (TypeError, ValueError):
            continue
        date_value = str(row.get("date", ""))
        group_id = normalize_group_id(row.get("group_id", ""))
        set_id = str(row.get("set_id", ""))
        strip_id = str(row.get("strip_id", ""))
        entry = {
            "sample_id": str(row.get("sample_id", "")),
            "strip_uid": clean_optional_text(row.get("strip_uid", ""))
            or strip_uid_for(date_value, group_id, set_id, strip_id),
            "group_id": group_id,
            "date": date_value,
            "set_id": set_id,
            "strip_id": strip_id,
        }
        lookup[(date_value, group_id, set_id, strip_id, position)] = entry
        lookup[(date_value, "", set_id, strip_id, position)] = entry
        lookup[(date_value, "default_group", set_id, strip_id, position)] = entry
    return lookup


def migrate_feature_score_identity_file(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return 0
    if frame.empty:
        return 0
    lookup = canonical_tube_identity_lookup()
    if not lookup:
        return 0
    changed = 0
    for column in ["strip_uid", "group_id"]:
        if column not in frame.columns:
            frame[column] = ""
    for idx, row in frame.iterrows():
        try:
            position = int(row.get("tube_position", 0))
        except (TypeError, ValueError):
            continue
        date_value = str(row.get("date", ""))
        group_id = normalize_group_id(row.get("group_id", ""))
        key = (date_value, group_id, str(row.get("set_id", "")), str(row.get("strip_id", "")), position)
        identity = lookup.get(key)
        if identity is None:
            identity = lookup.get((date_value, "", str(row.get("set_id", "")), str(row.get("strip_id", "")), position))
        if identity is None:
            continue
        for column, value in identity.items():
            if column in frame.columns and str(frame.at[idx, column]) == str(value):
                continue
            frame.at[idx, column] = value
            changed += 1
    if changed:
        frame.to_csv(path, index=False)
    return changed


def migrate_feature_score_identity_files() -> dict[str, int]:
    return {
        "features": migrate_feature_score_identity_file(FEATURE_CSV),
        "scores": migrate_feature_score_identity_file(SCORE_CSV),
    }


def _save_selected_features(features: pd.DataFrame, selected_strips: list[str]) -> pd.DataFrame:
    selected = {str(strip) for strip in selected_strips}
    existing = pd.read_csv(FEATURE_CSV) if FEATURE_CSV.exists() else pd.DataFrame()
    if not existing.empty:
        if "strip_uid" in existing.columns:
            existing = existing[~existing["strip_uid"].astype(str).isin(selected)].copy()
        elif "strip_id" in existing.columns:
            existing_options = strip_options_from_frame(existing)
            uid_map = existing_options.set_index("strip_uid")["strip_uid"].to_dict()
            existing = filter_by_strip_uids(existing, [uid for uid in uid_map if uid not in selected])
    combined = pd.concat([existing, features], ignore_index=True) if not existing.empty else features.copy()
    FEATURE_CSV.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(FEATURE_CSV, index=False)
    return combined


def sync_existing_csvs_to_db() -> None:
    crop_meta = load_crop_metadata(CROP_METADATA_PATH)
    if not crop_meta.empty:
        sync_crop_metadata_to_db(crop_meta)
    manifest = load_manifest(MANIFEST_PATH)
    if not manifest.empty:
        sync_manifest_to_db(manifest)
    sync_roi_templates_to_db(load_roi_templates(ROI_TEMPLATE_PATH), overrides=False)
    sync_roi_templates_to_db(load_tube_roi_overrides(), overrides=True)
    if FEATURE_CSV.exists():
        sync_features_to_db(pd.read_csv(FEATURE_CSV))
    if SCORE_CSV.exists():
        sync_scores_to_db(pd.read_csv(SCORE_CSV))
    with get_connection(DB_PATH) as conn:
        model_records = int(conn.execute("SELECT COUNT(*) FROM model_registry").fetchone()[0])
    if MODEL_PATH.exists() and model_records == 0:
        report_path = MODEL_DIR / "training_report.json"
        report = {}
        if report_path.exists():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                report = {}
        training_id = db_save_training_run(
            DB_PATH,
            training_id="imported_existing_training_run",
            model_type="Target On/Off feature-based ML",
            workflow_type="legacy_manual_roi",
            feature_set_name="image_features_and_normalized_scores",
            feature_columns=report.get("feature_columns", []),
            target_column="target_label",
            validation_method="grouped_cross_validation",
            group_column=report.get("group_col", "strip_uid"),
            selected_strip_uids=report.get("selected_strip_uids", []),
            metrics=report.get("metrics", {}),
            notes="Imported from existing local model files.",
        )
        db_save_model_record(
            DB_PATH,
            model_id="active_model",
            training_id=training_id,
            model_type=report.get("best_model_name", "feature-based ML"),
            workflow_type="legacy_manual_roi",
            feature_set_name="image_features_and_normalized_scores",
            selected_features=report.get("feature_columns", []),
            model_path=MODEL_PATH,
            selected_features_path=MODEL_DIR / "selected_features.json",
            training_report_path=MODEL_DIR / "training_report.html",
            is_active=True,
            project_root=PROJECT_DATA,
        )


def hydrate_csv_exports_from_db() -> None:
    if not DB_PATH.exists():
        return
    try:
        with get_connection(DB_PATH) as conn:
            strip_count = int(conn.execute("SELECT COUNT(*) FROM strips").fetchone()[0])
            if strip_count == 0:
                return
            strips = pd.read_sql_query("SELECT * FROM strips", conn)
            tubes = pd.read_sql_query("SELECT * FROM tubes", conn)
            templates = pd.read_sql_query("SELECT * FROM roi_templates", conn)
            overrides = pd.read_sql_query("SELECT * FROM tube_roi_overrides", conn)
            features = pd.read_sql_query("SELECT sample_id, feature_json FROM image_features", conn)
            scores = pd.read_sql_query("SELECT * FROM image_scores", conn)
    except Exception:
        return

    strip_key_column = "strip_uid" if "strip_uid" in strips.columns else "strip_id"
    manifest_by_id = {}
    if not tubes.empty:
        strip_key_column = "strip_uid" if "strip_uid" in strips.columns and "strip_uid" in tubes.columns else "strip_id"
        strip_lookup = strips.set_index(strip_key_column).to_dict("index") if not strips.empty else {}
        manifest_rows = []
        crop_rows = []
        for _, tube in tubes.iterrows():
            tube_strip_uid = str(tube.get("strip_uid", "") or tube.get("strip_id", ""))
            strip = strip_lookup.get(tube_strip_uid, {})
            short_strip_id = str(strip.get("display_strip_id", "") or strip.get("strip_id", "") or tube.get("strip_id", ""))
            if short_strip_id == tube_strip_uid:
                short_strip_id = strip_id_from_db(short_strip_id)
            group_id = normalize_group_id(strip.get("group_id", tube.get("group_id", "")))
            raw_path = abs_project_path(strip.get("raw_image_path", ""))
            corrected_path = abs_project_path(strip.get("corrected_image_path", ""))
            crop_path = abs_project_path(tube.get("crop_image_path", ""))
            manifest_rows.append(
                {
                    "sample_id": tube["sample_id"],
                    "strip_uid": tube_strip_uid,
                    "date": strip.get("date", ""),
                    "group_id": group_id,
                    "set_id": strip.get("set_id", ""),
                    "strip_id": short_strip_id,
                    "tube_position": tube.get("tube_position", ""),
                    "role": tube.get("role", ""),
                    "sample_name": tube.get("sample_name", ""),
                    "concentration_M": tube.get("concentration_M", ""),
                    "concentration_label": tube.get("concentration_label", ""),
                    "target_label": tube.get("target_label", ""),
                    "reaction_time_min": strip.get("reaction_time_min", ""),
                    "qc_status": tube.get("qc_status", ""),
                    "notes": tube.get("notes", ""),
                    "raw_image_path": raw_path,
                    "corrected_image_path": corrected_path,
                    "crop_image_path": crop_path,
                    "roi_template_id": roi_template_id_for_strip(
                        strip.get("date", ""),
                        strip.get("set_id", ""),
                        short_strip_id,
                        group_id=group_id,
                        strip_uid=tube_strip_uid,
                    ),
                }
            )
            crop_box = {}
            if tube.get("crop_box_json"):
                try:
                    crop_box = json.loads(tube["crop_box_json"])
                except json.JSONDecodeError:
                    crop_box = {}
            crop_rows.append(
                {
                    "strip_uid": tube_strip_uid,
                    "date": strip.get("date", ""),
                    "group_id": group_id,
                    "set_id": strip.get("set_id", ""),
                    "strip_id": short_strip_id,
                    "raw_image_path": raw_path,
                    "corrected_image_path": corrected_path,
                    "reaction_time_min": strip.get("reaction_time_min", ""),
                    "reference_used": "",
                    "reference_roi": "",
                    "tube_position": tube.get("tube_position", ""),
                    "x": crop_box.get("x", ""),
                    "y": crop_box.get("y", ""),
                    "w": crop_box.get("w", ""),
                    "h": crop_box.get("h", ""),
                    "exclude": crop_box.get("exclude", ""),
                    "bottom_trim_fraction": crop_box.get("bottom_trim_fraction", ""),
                    "source": crop_box.get("source", ""),
                    "crop_image_path": crop_path,
                }
            )
        if manifest_rows and (not MANIFEST_PATH.exists() or load_manifest(MANIFEST_PATH).empty):
            save_manifest_csv(pd.DataFrame(manifest_rows), MANIFEST_PATH)
        manifest_by_id = {row["sample_id"]: row for row in manifest_rows}
        if crop_rows and (not CROP_METADATA_PATH.exists() or load_crop_metadata(CROP_METADATA_PATH).empty):
            save_crop_metadata(pd.DataFrame(crop_rows), CROP_METADATA_PATH)

    if not templates.empty and (not ROI_TEMPLATE_PATH.exists() or load_roi_templates(ROI_TEMPLATE_PATH).empty):
        rows = []
        for _, template in templates.iterrows():
            template_strip_uid = str(template.get("strip_uid", "") or template.get("strip_id", ""))
            matched_strips = strips[strips[strip_key_column].astype(str) == template_strip_uid] if not strips.empty else pd.DataFrame()
            strip = matched_strips.iloc[0].to_dict() if not matched_strips.empty else {}
            short_strip_id = str(strip.get("display_strip_id", "") or strip.get("strip_id", "") or template.get("strip_id", ""))
            group_id = normalize_group_id(strip.get("group_id", ""))
            row = blank_template(
                strip.get("date", ""),
                strip.get("set_id", ""),
                short_strip_id,
                group_id=group_id,
                strip_uid=template_strip_uid,
            )
            row["roi_template_id"] = template["roi_template_id"]
            for prefix, json_col in [("liquid", "liquid_roi_json"), ("pellet", "pellet_roi_json"), ("background", "background_roi_json")]:
                if template.get(json_col):
                    rect = json.loads(template[json_col])
                    row[f"{prefix}_x1_frac"] = rect.get("x1_frac", "")
                    row[f"{prefix}_y1_frac"] = rect.get("y1_frac", "")
                    row[f"{prefix}_x2_frac"] = rect.get("x2_frac", "")
                    row[f"{prefix}_y2_frac"] = rect.get("y2_frac", "")
            mask_json = str(template.get("tube_body_mask_json", "") or "").strip()
            if mask_json and mask_json.lower() != "nan":
                mask = json.loads(mask_json)
                row["mask_type"] = template.get("mask_type", mask.get("mask_type", "trapezoid"))
                row["mask_coordinates_json"] = json.dumps(mask, sort_keys=True)
                row["tube_body_top_y_frac"] = mask.get("top_y_frac", "")
                row["tube_body_bottom_y_frac"] = mask.get("bottom_y_frac", "")
                row["tube_body_top_width_frac"] = mask.get("top_width_fraction", "")
                row["tube_body_bottom_width_frac"] = mask.get("bottom_width_fraction", "")
                row["tube_body_center_x_frac"] = mask.get("center_x_frac", "")
            rows.append(row)
        save_roi_templates(pd.DataFrame(rows), ROI_TEMPLATE_PATH)

    if not overrides.empty and (not TUBE_ROI_OVERRIDE_PATH.exists() or load_tube_roi_overrides().empty):
        tube_lookup = tubes.set_index("sample_id").to_dict("index") if not tubes.empty else {}
        strip_lookup = strips.set_index(strip_key_column).to_dict("index") if not strips.empty else {}
        rows = []
        for _, override in overrides.iterrows():
            tube = tube_lookup.get(override["sample_id"], {})
            tube_strip_uid = str(tube.get("strip_uid", "") or tube.get("strip_id", ""))
            strip = strip_lookup.get(tube_strip_uid, {})
            short_strip_id = str(strip.get("display_strip_id", "") or strip.get("strip_id", "") or tube.get("strip_id", ""))
            group_id = normalize_group_id(strip.get("group_id", tube.get("group_id", "")))
            row = blank_template(
                strip.get("date", ""),
                strip.get("set_id", ""),
                short_strip_id,
                group_id=group_id,
                strip_uid=tube_strip_uid,
            )
            row["roi_template_id"] = override["override_id"]
            row["tube_position"] = tube.get("tube_position", "")
            row["scope"] = "tube"
            for prefix, json_col in [("liquid", "liquid_roi_json"), ("pellet", "pellet_roi_json"), ("background", "background_roi_json")]:
                if override.get(json_col):
                    rect = json.loads(override[json_col])
                    row[f"{prefix}_x1_frac"] = rect.get("x1_frac", "")
                    row[f"{prefix}_y1_frac"] = rect.get("y1_frac", "")
                    row[f"{prefix}_x2_frac"] = rect.get("x2_frac", "")
                    row[f"{prefix}_y2_frac"] = rect.get("y2_frac", "")
            mask_json = str(override.get("tube_body_mask_json", "") or "").strip()
            if mask_json and mask_json.lower() != "nan":
                mask = json.loads(mask_json)
                row["mask_type"] = override.get("mask_type", mask.get("mask_type", "trapezoid"))
                row["mask_coordinates_json"] = json.dumps(mask, sort_keys=True)
                row["tube_body_top_y_frac"] = mask.get("top_y_frac", "")
                row["tube_body_bottom_y_frac"] = mask.get("bottom_y_frac", "")
                row["tube_body_top_width_frac"] = mask.get("top_width_fraction", "")
                row["tube_body_bottom_width_frac"] = mask.get("bottom_width_fraction", "")
                row["tube_body_center_x_frac"] = mask.get("center_x_frac", "")
            rows.append(row)
        save_roi_templates(pd.DataFrame(rows), TUBE_ROI_OVERRIDE_PATH)

    if not features.empty and not FEATURE_CSV.exists():
        records = []
        for _, row in features.iterrows():
            values = json.loads(row["feature_json"] or "{}")
            values["sample_id"] = row["sample_id"]
            for key, value in manifest_by_id.get(row["sample_id"], {}).items():
                if key not in values:
                    values[key] = value
            records.append(values)
        FEATURE_CSV.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(FEATURE_CSV, index=False)
    if not scores.empty and not SCORE_CSV.exists():
        SCORE_CSV.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(SCORE_CSV, index=False)


def load_tube_roi_overrides() -> pd.DataFrame:
    return load_roi_templates(TUBE_ROI_OVERRIDE_PATH)


def load_all_roi_templates() -> pd.DataFrame:
    return pd.concat(
        [load_roi_templates(ROI_TEMPLATE_PATH), load_tube_roi_overrides()],
        ignore_index=True,
    )


def roi_template_source_for_row(row: pd.Series | dict) -> tuple[dict | None, str]:
    data = row.to_dict() if isinstance(row, pd.Series) else row
    date_value = data.get("date", "")
    group_id = str(data.get("group_id", ""))
    strip_uid = str(data.get("strip_uid", ""))
    set_id = str(data.get("set_id", ""))
    strip_id = str(data.get("strip_id", ""))
    try:
        tube_position = int(data.get("tube_position", 0))
    except (TypeError, ValueError):
        tube_position = 0

    overrides = load_tube_roi_overrides()
    if tube_position:
        tube_template = get_template_by_id(
            overrides,
            roi_template_id_for_tube(
                date_value,
                set_id,
                strip_id,
                tube_position,
                group_id=group_id,
                strip_uid=strip_uid,
            ),
        )
        if has_required_rois(tube_template):
            return tube_template, "tube override"

    strip_templates = load_roi_templates(ROI_TEMPLATE_PATH)
    strip_template = get_strip_template(strip_templates, date_value, set_id, strip_id, group_id=group_id, strip_uid=strip_uid)
    if has_required_rois(strip_template):
        return strip_template, "strip template"

    fallback = get_effective_template(load_all_roi_templates(), data)
    if has_required_rois(fallback):
        source = "tube override" if str(fallback.get("scope", "")) == "tube" else "strip template"
        return fallback, source
    return None, "missing ROI"


def project_status() -> dict:
    crop_meta = load_crop_metadata(CROP_METADATA_PATH)
    manifest = load_manifest(MANIFEST_PATH)
    features = pd.read_csv(FEATURE_CSV) if FEATURE_CSV.exists() else pd.DataFrame()
    mask_records = load_mask_records(DB_PATH)
    mask_features = load_mask_features(DB_PATH)
    if not mask_features.empty and "feature_status" in mask_features.columns:
        mask_features = mask_features[mask_features["feature_status"].fillna("computed").astype(str) == "computed"].copy()
    mask_record_tubes = int(mask_records["sample_id"].astype(str).nunique()) if not mask_records.empty and "sample_id" in mask_records.columns else 0
    mask_types_per_tube = int(mask_records["mask_type"].astype(str).nunique()) if not mask_records.empty and "mask_type" in mask_records.columns else 0
    mask_corrected_tubes = 0
    if not mask_records.empty:
        accepted_statuses = {"accepted", "manually_corrected"}
        status_columns = [column for column in ["mask_status", "annotation_status"] if column in mask_records.columns]
        if status_columns:
            corrected = mask_records[
                mask_records[status_columns]
                .fillna("")
                .astype(str)
                .apply(lambda row: any(value in accepted_statuses for value in row), axis=1)
            ]
            mask_corrected_tubes = corrected["sample_id"].astype(str).nunique() if "sample_id" in corrected.columns else 0
    try:
        active_model = load_project_summary(DB_PATH, PROJECT_DATA).get("active_model") or {}
    except Exception:
        active_model = {}
    active_model_label = ""
    if active_model:
        active_model_label = " | ".join(
            str(value)
            for value in [
                active_model.get("workflow_type"),
                active_model.get("model_type"),
                active_model.get("model_id"),
            ]
            if value
        )
    registered_strips = 0 if crop_meta.empty else crop_meta[["strip_uid"]].drop_duplicates().shape[0]
    cropped_tubes = 0
    if not crop_meta.empty and "crop_image_path" in crop_meta.columns:
        cropped_tubes = int(crop_meta["crop_image_path"].map(is_existing_path).sum())
    annotated_tubes = 0
    if not manifest.empty:
        metadata = manifest.fillna("").astype(str)
        annotated_tubes = int(
            (
                metadata["sample_name"].str.strip().ne("")
                | metadata["concentration_M"].str.strip().ne("")
                | metadata["notes"].str.strip().ne("")
                | ~metadata["role"].str.strip().isin(["", "Clinical Sample"])
                | ~metadata["qc_status"].str.strip().isin(["", "ok"])
            ).sum()
        )
    tubes_with_roi_template = 0
    if not manifest.empty:
        strip_templates = load_roi_templates(ROI_TEMPLATE_PATH)
        tube_overrides = load_tube_roi_overrides()
        all_templates = pd.concat([strip_templates, tube_overrides], ignore_index=True)
        for _, row in manifest.iterrows():
            if row_is_excluded(row):
                continue
            data = row.to_dict()
            try:
                position = int(data.get("tube_position", 0))
            except (TypeError, ValueError):
                position = 0
            template = None
            if position:
                template = get_template_by_id(
                    tube_overrides,
                    roi_template_id_for_tube(
                        data.get("date", ""),
                        data.get("set_id", ""),
                        data.get("strip_id", ""),
                        position,
                        group_id=data.get("group_id", ""),
                        strip_uid=data.get("strip_uid", ""),
                    ),
                )
            if not has_required_rois(template):
                template = get_template_by_id(strip_templates, str(data.get("roi_template_id", "")))
            if not has_required_rois(template):
                template = get_strip_template(
                    strip_templates,
                    data.get("date", ""),
                    data.get("set_id", ""),
                    data.get("strip_id", ""),
                    group_id=data.get("group_id", ""),
                    strip_uid=data.get("strip_uid", ""),
                )
            if not has_required_rois(template):
                template = get_effective_template(all_templates, data)
            if has_required_rois(template):
                tubes_with_roi_template += 1
    return {
        "registered_strips": registered_strips,
        "cropped_tubes": cropped_tubes,
        "annotated_tubes": annotated_tubes,
        "tubes_with_roi_template": tubes_with_roi_template,
        "feature_rows": len(features),
        "mask_records": len(mask_records),
        "mask_record_tubes": mask_record_tubes,
        "mask_types_per_tube": mask_types_per_tube,
        "mask_corrected_tubes": mask_corrected_tubes,
        "mask_feature_rows": len(mask_features),
        "model_exists": active_model_path().exists(),
        "active_model_label": active_model_label,
        "database_path": str(DB_PATH),
        "output_directory": str(OUTPUTS),
        "project_directory": str(ROOT),
    }


def strip_prefix(date_value, group_id: str, set_id: str, strip_id: str, strip_uid: str = "") -> str:
    return str(strip_uid or "").strip() or strip_uid_for(date_value, group_id, set_id, strip_id)


def raw_image_path(date_value, group_id: str, set_id: str, strip_id: str, strip_uid: str = "") -> Path:
    return RAW_DIR / f"{strip_prefix(date_value, group_id, set_id, strip_id, strip_uid)}_raw.jpg"


def corrected_image_path(date_value, group_id: str, set_id: str, strip_id: str, strip_uid: str = "") -> Path:
    return CORRECTED_DIR / f"{strip_prefix(date_value, group_id, set_id, strip_id, strip_uid)}_corrected.jpg"


def overlay_image_path(date_value, group_id: str, set_id: str, strip_id: str, strip_uid: str = "") -> Path:
    return OVERLAY_DIR / f"{strip_prefix(date_value, group_id, set_id, strip_id, strip_uid)}_overlay.jpg"


def save_uploaded_image(uploaded_file, date_value, group_id: str, set_id: str, strip_id: str, strip_uid: str = "") -> Path:
    path = raw_image_path(date_value, group_id, set_id, strip_id, strip_uid)
    image = Image.open(uploaded_file).convert("RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="JPEG", quality=95)
    return path


def upsert_crop_metadata(rows_df: pd.DataFrame) -> pd.DataFrame:
    existing = load_crop_metadata(CROP_METADATA_PATH)
    if rows_df.empty:
        return existing
    key_cols = ["strip_uid"]
    first = rows_df.iloc[0]
    mask = existing["strip_uid"].astype(str) == str(first["strip_uid"])
    combined = pd.concat([existing.loc[~mask], rows_df], ignore_index=True)
    for column in CROP_METADATA_COLUMNS:
        if column not in combined.columns:
            combined[column] = ""
    combined = combined[CROP_METADATA_COLUMNS].sort_values(["date", "group_id", "set_id", "strip_id", "tube_position"])
    save_crop_metadata(combined, CROP_METADATA_PATH)
    sync_crop_metadata_to_db(combined)
    return combined


def strip_options_from_crop_metadata() -> pd.DataFrame:
    crop_meta = load_crop_metadata(CROP_METADATA_PATH)
    if crop_meta.empty:
        return pd.DataFrame(columns=["strip_uid", "date", "group_id", "set_id", "strip_id", "label"])
    return strip_options_from_frame(crop_meta)


def strip_options_from_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["strip_uid", "date", "group_id", "set_id", "strip_id", "label"])
    output = df.copy()
    for column in ["date", "group_id", "set_id", "strip_id"]:
        if column not in output.columns:
            output[column] = ""
    if "strip_uid" not in output.columns:
        output["strip_uid"] = ""
    for idx, row in output.iterrows():
        group_id = normalize_group_id(row.get("group_id", ""))
        strip_uid = clean_optional_text(row.get("strip_uid", "")) or strip_uid_for(
            row.get("date", "unknown_date"),
            group_id,
            row.get("set_id", "default_set"),
            row.get("strip_id", "strip"),
        )
        output.at[idx, "group_id"] = group_id
        output.at[idx, "strip_uid"] = strip_uid
    strips = output[["strip_uid", "date", "group_id", "set_id", "strip_id"]].drop_duplicates().copy()
    strips["label"] = strips.apply(strip_display_label, axis=1)
    return strips.sort_values(["date", "group_id", "set_id", "strip_id", "strip_uid"]).reset_index(drop=True)


def available_group_ids() -> list[str]:
    groups: set[str] = set()
    for frame in [load_crop_metadata(CROP_METADATA_PATH), load_manifest(MANIFEST_PATH)]:
        if not frame.empty and "group_id" in frame.columns:
            groups.update(normalize_group_id(value) for value in frame["group_id"].dropna().astype(str))
    if DB_PATH.exists():
        try:
            with get_connection(DB_PATH) as conn:
                for table in ["strips", "tubes"]:
                    rows = conn.execute(f"SELECT DISTINCT group_id FROM {table} WHERE COALESCE(group_id, '') <> ''").fetchall()
                    groups.update(normalize_group_id(row["group_id"]) for row in rows)
        except Exception:
            pass
    groups = {group for group in groups if group and group != "default_group"}
    return sorted(groups) or ["group01"]


def suggest_new_group_id(existing_groups: list[str]) -> str:
    highest = 0
    for group in existing_groups:
        text = str(group).strip().lower()
        suffix = text[5:] if text.startswith("group") else ""
        if suffix.isdigit():
            highest = max(highest, int(suffix))
    return f"group{highest + 1:02d}" if highest else "group01"


def group_id_selector(prefix: str, default_group: str = "group01", *, layout: str = "wide") -> str:
    groups = available_group_ids()
    default_group = normalize_group_id(default_group)
    mode_options = ["Select existing", "Create new"]
    default_mode_index = 0
    new_default = suggest_new_group_id(groups)
    if default_group not in groups and default_group != "default_group":
        new_default = default_group

    if layout == "compact":
        mode = st.selectbox("Group", mode_options, index=default_mode_index, key=f"{prefix}_group_mode_v2")
        if mode == "Select existing":
            index = groups.index(default_group) if default_group in groups else 0
            group_id = normalize_group_id(st.selectbox("group_id", groups, index=index, key=f"{prefix}_group_select"))
        else:
            new_group = st.text_input("New group_id", value=new_default, key=f"{prefix}_group_new")
            group_id = normalize_group_id(clean_token(new_group, "group01"))
            if group_id in groups:
                st.caption(f"`{group_id}` already exists, so this will reuse that group.")
        st.caption(f"Using `{group_id}`")
        return group_id

    mode_col, value_col, status_col = st.columns([1.0, 1.4, 1.2])
    with mode_col:
        mode = st.selectbox("Group", mode_options, index=default_mode_index, key=f"{prefix}_group_mode_v2")
    with value_col:
        if mode == "Select existing":
            index = groups.index(default_group) if default_group in groups else 0
            group_id = normalize_group_id(st.selectbox("group_id", groups, index=index, key=f"{prefix}_group_select"))
        else:
            new_group = st.text_input("New group_id", value=new_default, key=f"{prefix}_group_new")
            group_id = normalize_group_id(clean_token(new_group, "group01"))
    with status_col:
        st.write("")
        st.write("")
        if mode == "Create new" and group_id in groups:
            st.caption(f"`{group_id}` already exists; it will be reused.")
        else:
            st.caption(f"Using group_id: `{group_id}`")
    return group_id


def filter_by_strip_uids(df: pd.DataFrame, selected_strip_uids: list[str]) -> pd.DataFrame:
    if df.empty or not selected_strip_uids:
        return df.iloc[0:0].copy()
    selected = {clean_optional_text(value) for value in selected_strip_uids if clean_optional_text(value)}
    if not selected:
        return df.iloc[0:0].copy()
    output = df.copy()
    for column in ["date", "group_id", "set_id", "strip_id", "strip_uid"]:
        if column not in output.columns:
            output[column] = ""
    output["_strip_uid_normalized"] = output.apply(
        lambda row: clean_optional_text(row.get("strip_uid", ""))
        or strip_uid_for(row.get("date", ""), row.get("group_id", ""), row.get("set_id", ""), row.get("strip_id", "")),
        axis=1,
    )
    return output[output["_strip_uid_normalized"].isin(selected)].drop(columns=["_strip_uid_normalized"]).copy()


def strip_checkbox_selector(title: str, strip_options: pd.DataFrame, key_prefix: str, default_selected: bool = True) -> list[str]:
    if strip_options.empty:
        st.info("No strips are available.")
        return []
    rows = strip_options.reset_index(drop=True)
    uid_list = rows["strip_uid"].astype(str).tolist()
    col_a, col_b = st.columns([1, 1])
    if col_a.button("Select all strips", key=f"{key_prefix}_select_all"):
        for uid in uid_list:
            st.session_state[f"{key_prefix}_{uid}"] = True
        st.rerun()
    if col_b.button("Clear strip selection", key=f"{key_prefix}_clear_all"):
        for uid in uid_list:
            st.session_state[f"{key_prefix}_{uid}"] = False
        st.rerun()

    selected: list[str] = []
    with st.expander(title, expanded=True):
        st.caption("Each row is `date | group_id | set_id | strip_id`; the app uses strip_uid internally.")
        for _, row in rows.iterrows():
            uid = str(row["strip_uid"])
            label = str(row["label"])
            key = f"{key_prefix}_{uid}"
            if key not in st.session_state:
                st.session_state[key] = bool(default_selected)
            checked = st.checkbox(label, key=key)
            if checked:
                selected.append(uid)
    return selected


def read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def select_registered_strip(label: str = "Registered strip") -> dict | None:
    strips = strip_options_from_crop_metadata()
    if strips.empty:
        st.info("No registered strips yet. Start on Upload.")
        return None
    labels = strips["label"].tolist()
    default_index = 0
    current = st.session_state.get("current_strip")
    if current:
        current_label = strip_display_label(current)
        if current_label in labels:
            default_index = labels.index(current_label)
    selected = st.selectbox(label, labels, index=default_index)
    row = strips.loc[strips["label"] == selected].iloc[0]
    return {
        "strip_uid": str(row["strip_uid"]),
        "date": str(row["date"]),
        "group_id": str(row["group_id"]),
        "set_id": str(row["set_id"]),
        "strip_id": str(row["strip_id"]),
    }


def crop_rows_for_strip(date_value: str = "", set_id: str = "", strip_id: str = "", strip_uid: str = "") -> pd.DataFrame:
    crop_meta = load_crop_metadata(CROP_METADATA_PATH)
    if crop_meta.empty:
        return pd.DataFrame(columns=CROP_METADATA_COLUMNS)
    if strip_uid:
        mask = crop_meta["strip_uid"].astype(str) == str(strip_uid)
    else:
        mask = (
            (crop_meta["date"].astype(str) == str(date_value))
            & (crop_meta["set_id"].astype(str) == str(set_id))
            & (crop_meta["strip_id"].astype(str) == str(strip_id))
        )
    return crop_meta.loc[mask].sort_values("tube_position").reset_index(drop=True)


def manifest_rows_for_strip(date_value: str = "", set_id: str = "", strip_id: str = "", strip_uid: str = "") -> pd.DataFrame:
    manifest = load_manifest(MANIFEST_PATH)
    if manifest.empty:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    if strip_uid:
        mask = manifest["strip_uid"].astype(str) == str(strip_uid)
    else:
        mask = (
            (manifest["date"].astype(str) == str(date_value))
            & (manifest["set_id"].astype(str) == str(set_id))
            & (manifest["strip_id"].astype(str) == str(strip_id))
        )
    return manifest.loc[mask].sort_values("tube_position").reset_index(drop=True)


def image_path_from_crop_rows(crop_rows: pd.DataFrame) -> Path | None:
    if crop_rows.empty:
        return None
    corrected = str(crop_rows.iloc[0].get("corrected_image_path", ""))
    raw = str(crop_rows.iloc[0].get("raw_image_path", ""))
    if corrected and Path(corrected).exists():
        return Path(corrected)
    if raw and Path(raw).exists():
        return Path(raw)
    return None


def has_valid_crop_boxes(crop_rows: pd.DataFrame, expected_count: int = 8) -> bool:
    if crop_rows.empty:
        return False
    required = ["x", "y", "w", "h", "tube_position"]
    if any(column not in crop_rows.columns for column in required):
        return False
    numeric = crop_rows[required].apply(pd.to_numeric, errors="coerce")
    if numeric[["x", "y", "w", "h"]].isna().any().any():
        return False
    if (numeric[["w", "h"]] <= 0).any().any():
        return False
    return len(numeric) == expected_count


def inferred_tube_count(crop_rows: pd.DataFrame, default: int = 8) -> int:
    if crop_rows.empty or "tube_position" not in crop_rows.columns:
        return int(default)
    positions = pd.to_numeric(crop_rows["tube_position"], errors="coerce").dropna()
    if positions.empty:
        return max(1, int(len(crop_rows) or default))
    return max(1, int(max(len(positions), positions.max())))


def load_strip_delete_context() -> dict:
    return {
        "crop_meta": load_crop_metadata(CROP_METADATA_PATH),
        "manifest": load_manifest(MANIFEST_PATH),
        "features": read_optional_csv(FEATURE_CSV),
        "scores": read_optional_csv(SCORE_CSV),
        "mask_records": load_mask_records(DB_PATH),
        "mask_features": read_optional_csv(MASK_FEATURE_CSV),
        "mask_scores": read_optional_csv(MASK_SCORE_CSV),
        "strip_templates": load_roi_templates(ROI_TEMPLATE_PATH),
        "tube_overrides": load_tube_roi_overrides(),
        "color_corrections": read_optional_csv(COLOR_CORRECTION_PATH),
    }


def all_strip_options_for_delete(context: dict | None = None) -> pd.DataFrame:
    context = context or load_strip_delete_context()
    frames = []
    for frame in [
        context["crop_meta"],
        context["manifest"],
    ]:
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["strip_uid", "date", "group_id", "set_id", "strip_id", "label"])
    return strip_options_from_frame(pd.concat(frames, ignore_index=True, sort=False))


def path_from_project_value(value) -> Path | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    path = Path(text)
    return path if path.is_absolute() else PROJECT_DATA / path


def rows_for_strip_or_samples(df: pd.DataFrame, strip_uid: str, sample_ids: set[str]) -> pd.DataFrame:
    if df.empty:
        return df.iloc[0:0].copy()
    rows = filter_by_strip_uids(df, [strip_uid])
    if sample_ids and "sample_id" in df.columns:
        sample_rows = df[df["sample_id"].astype(str).isin(sample_ids)].copy()
        rows = pd.concat([rows, sample_rows], ignore_index=False).drop_duplicates()
    return rows


def collect_strip_delete_data(strip_uid: str, context: dict | None = None) -> dict:
    context = context or load_strip_delete_context()
    crop_rows = filter_by_strip_uids(context["crop_meta"], [strip_uid])
    manifest_rows = filter_by_strip_uids(context["manifest"], [strip_uid])
    strip_templates = filter_by_strip_uids(context["strip_templates"], [strip_uid])
    color_rows = filter_by_strip_uids(context["color_corrections"], [strip_uid])
    sample_ids = set()
    for frame in [manifest_rows]:
        if not frame.empty and "sample_id" in frame.columns:
            sample_ids.update(frame["sample_id"].dropna().astype(str).tolist())
    if not crop_rows.empty:
        for _, row in crop_rows.iterrows():
            try:
                sample_ids.add(
                    sample_id_for(
                        row.get("date", ""),
                        row.get("set_id", ""),
                        row.get("strip_id", ""),
                        int(row.get("tube_position", 0)),
                        group_id=row.get("group_id", ""),
                        strip_uid=strip_uid,
                    )
                )
            except (TypeError, ValueError):
                continue
    feature_rows = rows_for_strip_or_samples(context["features"], strip_uid, sample_ids)
    score_rows = rows_for_strip_or_samples(context["scores"], strip_uid, sample_ids)
    mask_record_rows = rows_for_strip_or_samples(context["mask_records"], strip_uid, sample_ids)
    mask_feature_rows = rows_for_strip_or_samples(context["mask_features"], strip_uid, sample_ids)
    mask_score_rows = rows_for_strip_or_samples(context["mask_scores"], strip_uid, sample_ids)
    tube_overrides = rows_for_strip_or_samples(context["tube_overrides"], strip_uid, sample_ids)
    for frame in [feature_rows, score_rows, mask_record_rows, mask_feature_rows, mask_score_rows, tube_overrides]:
        if not frame.empty and "sample_id" in frame.columns:
            sample_ids.update(frame["sample_id"].dropna().astype(str).tolist())
    file_values = []
    for frame in [crop_rows, manifest_rows]:
        if not frame.empty:
            for column in ["raw_image_path", "corrected_image_path", "crop_image_path"]:
                if column in frame.columns:
                    file_values.extend(frame[column].dropna().astype(str).tolist())
    if not feature_rows.empty and "roi_overlay_path" in feature_rows.columns:
        file_values.extend(feature_rows["roi_overlay_path"].dropna().astype(str).tolist())
    if not mask_record_rows.empty and "mask_path" in mask_record_rows.columns:
        file_values.extend(mask_record_rows["mask_path"].dropna().astype(str).tolist())
    file_values.extend(str(MASK_OVERLAY_DIR / f"{sample_id}_mask_overlay.png") for sample_id in sample_ids)
    file_values.extend(str(ANALYSIS_CROPS_DIR / f"{sample_id}_analysis.png") for sample_id in sample_ids)
    file_values.extend(str(ROI_QC_DIR / f"{sample_id}_roi_overlay.png") for sample_id in sample_ids)
    file_values.extend(str(path) for path in OVERLAY_DIR.glob(f"{strip_uid}*"))
    file_values.extend(str(path) for path in REPORT_DIR.glob(f"{strip_uid}_prediction_*"))
    existing_files = []
    for value in file_values:
        path = path_from_project_value(value)
        if path is not None and path.exists() and path.is_file():
            existing_files.append(str(path))
    return {
        "crop_rows": crop_rows,
        "manifest_rows": manifest_rows,
        "feature_rows": feature_rows,
        "score_rows": score_rows,
        "mask_record_rows": mask_record_rows,
        "mask_feature_rows": mask_feature_rows,
        "mask_score_rows": mask_score_rows,
        "strip_templates": strip_templates,
        "tube_overrides": tube_overrides,
        "color_rows": color_rows,
        "sample_ids": sorted(sample_ids),
        "existing_files": sorted(set(existing_files)),
    }


def preview_strip_delete_card(option_row: pd.Series | dict, delete_data: dict) -> None:
    data = option_row.to_dict() if isinstance(option_row, pd.Series) else option_row
    strip_uid = str(data.get("strip_uid", ""))
    label = str(data.get("label", strip_uid))
    crop_rows = delete_data["crop_rows"]
    manifest_rows = delete_data["manifest_rows"]
    feature_rows = delete_data["feature_rows"]
    score_rows = delete_data["score_rows"]
    sample_ids = delete_data["sample_ids"]
    files = delete_data["existing_files"]
    with st.expander(label, expanded=False):
        metric_cols = st.columns(6)
        metric_cols[0].metric("Tubes", len(manifest_rows) if not manifest_rows.empty else len(crop_rows))
        metric_cols[1].metric("Crops", int(crop_rows["crop_image_path"].map(is_existing_path).sum()) if "crop_image_path" in crop_rows else 0)
        metric_cols[2].metric("Feature rows", len(feature_rows))
        metric_cols[3].metric("Score rows", len(score_rows))
        metric_cols[4].metric(
            "ROI/mask rows",
            len(delete_data["strip_templates"]) + len(delete_data["tube_overrides"]) + len(delete_data.get("mask_record_rows", [])),
        )
        metric_cols[5].metric("Files", len(files))
        st.caption(f"strip_uid: `{strip_uid}`")

        image_cols = st.columns(3)
        preview_paths = []
        if not crop_rows.empty:
            for column in ["corrected_image_path", "raw_image_path"]:
                value = str(crop_rows.iloc[0].get(column, ""))
                if is_existing_path(value) and value not in preview_paths:
                    preview_paths.append(value)
        crop_preview_paths = []
        if not crop_rows.empty and "crop_image_path" in crop_rows.columns:
            crop_preview_paths = [path for path in crop_rows["crop_image_path"].dropna().astype(str).tolist() if is_existing_path(path)][:4]
        for idx, path in enumerate(preview_paths[:2]):
            with image_cols[idx]:
                st.image(path, caption=Path(path).name, use_container_width=True)
        with image_cols[2]:
            if crop_preview_paths:
                st.image(crop_preview_paths, caption=[Path(path).name for path in crop_preview_paths], width=110)
            else:
                st.caption("No crop preview files found.")

        if not manifest_rows.empty:
            show_columns = [column for column in ["sample_id", "tube_position", "role", "sample_name", "concentration_label", "qc_status"] if column in manifest_rows.columns]
            st.dataframe(manifest_rows[show_columns], use_container_width=True, hide_index=True)
        if files:
            st.caption("Files that will be removed:")
            st.dataframe(pd.DataFrame({"file": files}), use_container_width=True, hide_index=True)
        if sample_ids:
            st.caption(f"Sample IDs affected: {len(sample_ids)}")


def load_csv_with_optional_path(path: Path, loader=None) -> pd.DataFrame:
    if loader is not None:
        try:
            return loader(path)
        except TypeError:
            return loader()
    return read_optional_csv(path)


def drop_csv_rows_by_strip_uid(path: Path, selected_strip_uids: list[str], loader=None, saver=None) -> int:
    frame = load_csv_with_optional_path(path, loader)
    if frame.empty:
        return 0
    selected_rows = filter_by_strip_uids(frame, selected_strip_uids)
    remaining = frame.drop(index=selected_rows.index, errors="ignore")
    removed = len(frame) - len(remaining)
    if saver is not None:
        saver(remaining, path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        remaining.to_csv(path, index=False)
    return removed


def drop_csv_rows_by_strip_uid_or_samples(
    path: Path,
    selected_strip_uids: list[str],
    sample_ids: list[str],
    loader=None,
    saver=None,
) -> int:
    frame = load_csv_with_optional_path(path, loader)
    if frame.empty:
        return 0
    selected_rows = filter_by_strip_uids(frame, selected_strip_uids)
    selected_indexes = set(selected_rows.index.tolist())
    if sample_ids and "sample_id" in frame.columns:
        sample_mask = frame["sample_id"].astype(str).isin({str(value) for value in sample_ids})
        selected_indexes.update(frame.index[sample_mask].tolist())
    remaining = frame.drop(index=sorted(selected_indexes), errors="ignore")
    removed = len(frame) - len(remaining)
    if saver is not None:
        saver(remaining, path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        remaining.to_csv(path, index=False)
    return removed


def delete_project_file(path_text: str) -> int:
    path = path_from_project_value(path_text)
    if path is None or not path.exists() or not path.is_file():
        return 0
    if not _is_safe_project_path(path):
        raise ValueError(f"Refusing to delete outside project directory: {path}")
    path.unlink()
    return 1


def delete_strips_from_database(selected_strip_uids: list[str], sample_ids: list[str]) -> None:
    if not selected_strip_uids and not sample_ids:
        return
    selected_strip_uids = [str(value) for value in selected_strip_uids]
    sample_ids = [str(value) for value in sample_ids]
    with get_connection(DB_PATH) as conn:
        table_columns = {
            table: {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            for table in [
                "predictions",
                "image_scores",
                "image_features",
                "mask_scores",
                "mask_features",
                "mask_records",
                "tube_roi_overrides",
                "color_corrections",
                "roi_templates",
                "tubes",
                "strips",
            ]
        }

        def delete_where_in(table: str, column: str, values: list[str]) -> None:
            if not values or column not in table_columns.get(table, set()):
                return
            for start in range(0, len(values), 500):
                chunk = values[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                conn.execute(f"DELETE FROM {table} WHERE {column} IN ({placeholders})", chunk)

        if sample_ids:
            for table in ["predictions", "image_scores", "image_features", "mask_scores", "mask_features", "mask_records", "tube_roi_overrides"]:
                delete_where_in(table, "sample_id", sample_ids)
        if selected_strip_uids:
            ordered_tables = ["predictions", "mask_records", "color_corrections", "roi_templates", "tubes", "strips"]
            for table in ordered_tables:
                delete_where_in(table, "strip_uid", selected_strip_uids)
            for table in ordered_tables:
                delete_where_in(table, "strip_id", selected_strip_uids)


def delete_selected_strip_data(selected_strip_uids: list[str]) -> dict:
    selected_strip_uids = [str(value) for value in selected_strip_uids]
    collected = {uid: collect_strip_delete_data(uid) for uid in selected_strip_uids}
    sample_ids = sorted({sample_id for data in collected.values() for sample_id in data["sample_ids"]})
    files = sorted({file for data in collected.values() for file in data["existing_files"]})

    removed_files = 0
    for file_path in files:
        removed_files += delete_project_file(file_path)

    removed_rows = {
        "crop_metadata": drop_csv_rows_by_strip_uid(CROP_METADATA_PATH, selected_strip_uids, loader=load_crop_metadata, saver=save_crop_metadata),
        "manifest": drop_csv_rows_by_strip_uid(MANIFEST_PATH, selected_strip_uids, loader=load_manifest, saver=save_manifest),
        "roi_templates": drop_csv_rows_by_strip_uid(ROI_TEMPLATE_PATH, selected_strip_uids, loader=load_roi_templates, saver=save_roi_templates),
        "tube_roi_overrides": drop_csv_rows_by_strip_uid_or_samples(
            TUBE_ROI_OVERRIDE_PATH,
            selected_strip_uids,
            sample_ids,
            loader=load_tube_roi_overrides,
            saver=save_roi_templates,
        ),
        "color_corrections": drop_csv_rows_by_strip_uid(COLOR_CORRECTION_PATH, selected_strip_uids),
        "features": drop_csv_rows_by_strip_uid_or_samples(FEATURE_CSV, selected_strip_uids, sample_ids),
        "scores": drop_csv_rows_by_strip_uid_or_samples(SCORE_CSV, selected_strip_uids, sample_ids),
        "mask_features": drop_csv_rows_by_strip_uid_or_samples(MASK_FEATURE_CSV, selected_strip_uids, sample_ids),
        "mask_scores": drop_csv_rows_by_strip_uid_or_samples(MASK_SCORE_CSV, selected_strip_uids, sample_ids),
    }
    delete_strips_from_database(selected_strip_uids, sample_ids)
    return {
        "strip_count": len(selected_strip_uids),
        "sample_count": len(sample_ids),
        "deleted_files": removed_files,
        "removed_rows": removed_rows,
    }


def strip_metadata_update_mask(frame: pd.DataFrame, strip_uid: str, sample_ids: set[str] | None = None) -> pd.Series:
    if frame.empty:
        return pd.Series(False, index=frame.index)
    mask = pd.Series(False, index=frame.index)
    if "strip_uid" in frame.columns:
        mask = mask | (frame["strip_uid"].astype(str) == str(strip_uid))
    if sample_ids and "sample_id" in frame.columns:
        mask = mask | frame["sample_id"].astype(str).isin(sample_ids)
    return mask


def update_strip_metadata_frame(frame: pd.DataFrame, strip_uid: str, sample_ids: set[str], updates: dict) -> tuple[pd.DataFrame, int]:
    if frame.empty:
        return frame, 0
    output = frame.copy()
    mask = strip_metadata_update_mask(output, strip_uid, sample_ids)
    count = int(mask.sum())
    if not count:
        return output, 0
    for column, value in updates.items():
        if column in output.columns:
            output.loc[mask, column] = value
    return output, count


def update_strip_metadata_database(strip_uid: str, updates: dict, strip_notes: str | None = None) -> dict[str, int]:
    counts: dict[str, int] = {}
    with get_connection(DB_PATH) as conn:
        table_columns = {
            table: {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
            for table in ["strips", "tubes", "roi_templates", "color_corrections", "predictions"]
        }
        strips_pk = {row["name"] for row in conn.execute("PRAGMA table_info(strips)") if int(row["pk"] or 0) > 0}
        legacy_strip_id_pk = "strip_id" in strips_pk

        def update_table(table: str, values: dict) -> None:
            columns = table_columns.get(table, set())
            payload = {column: value for column, value in values.items() if column in columns}
            if not payload or "strip_uid" not in columns:
                counts[table] = 0
                return
            assignments = ", ".join(f"{column} = ?" for column in payload)
            result = conn.execute(
                f"UPDATE {table} SET {assignments} WHERE strip_uid = ?",
                [*payload.values(), strip_uid],
            )
            counts[table] = int(result.rowcount if result.rowcount is not None else 0)

        strip_values = {
            "date": updates["date"],
            "group_id": updates["group_id"],
            "set_id": updates["set_id"],
            "strip_id": updates["strip_id"],
            "display_strip_id": updates["strip_id"],
            "reaction_time_min": updates["reaction_time_min"],
        }
        if legacy_strip_id_pk:
            # Older imported projects use strips.strip_id as the internal primary key.
            # Keep that key stable and store the user-facing name in display_strip_id.
            strip_values.pop("strip_id", None)
        if strip_notes is not None:
            strip_values["notes"] = strip_notes
        update_table("strips", strip_values)
        tube_values = {key: updates[key] for key in ["date", "group_id", "set_id", "strip_id"]}
        if legacy_strip_id_pk:
            # tubes/roi_templates/color_corrections may have FKs to strips.strip_id in legacy DBs.
            tube_values.pop("strip_id", None)
        update_table("tubes", tube_values)
        linked_strip_values = {} if legacy_strip_id_pk else {"strip_id": updates["strip_id"]}
        update_table("roi_templates", linked_strip_values)
        update_table("color_corrections", linked_strip_values)
        update_table("predictions", {"strip_id": updates["strip_id"]})
    return counts


def update_strip_metadata_records(strip_uid: str, updates: dict, strip_notes: str | None = None) -> dict:
    updates = {
        "date": str(updates.get("date", "")),
        "group_id": normalize_group_id(updates.get("group_id", "")),
        "set_id": clean_token(updates.get("set_id", ""), "set01"),
        "strip_id": clean_token(updates.get("strip_id", ""), "strip01"),
        "reaction_time_min": updates.get("reaction_time_min", ""),
    }
    context = load_strip_delete_context()
    sample_ids = set()
    for frame_name in ["crop_meta", "manifest"]:
        frame = context.get(frame_name, pd.DataFrame())
        rows = filter_by_strip_uids(frame, [strip_uid])
        if not rows.empty and "sample_id" in rows.columns:
            sample_ids.update(rows["sample_id"].dropna().astype(str))
    if not sample_ids:
        sample_ids.update(collect_strip_delete_data(strip_uid, context)["sample_ids"])

    csv_counts: dict[str, int] = {}
    crop_meta, csv_counts["crop_metadata"] = update_strip_metadata_frame(
        load_crop_metadata(CROP_METADATA_PATH),
        strip_uid,
        sample_ids,
        updates,
    )
    save_crop_metadata(crop_meta, CROP_METADATA_PATH)

    manifest, csv_counts["manifest"] = update_strip_metadata_frame(
        load_manifest(MANIFEST_PATH),
        strip_uid,
        sample_ids,
        updates,
    )
    save_manifest(manifest, MANIFEST_PATH)

    roi_templates, csv_counts["roi_templates"] = update_strip_metadata_frame(
        load_roi_templates(ROI_TEMPLATE_PATH),
        strip_uid,
        sample_ids,
        {key: updates[key] for key in ["date", "group_id", "set_id", "strip_id"]},
    )
    save_roi_templates(roi_templates, ROI_TEMPLATE_PATH)

    tube_overrides, csv_counts["tube_roi_overrides"] = update_strip_metadata_frame(
        load_tube_roi_overrides(),
        strip_uid,
        sample_ids,
        {key: updates[key] for key in ["date", "group_id", "set_id", "strip_id"]},
    )
    save_roi_templates(tube_overrides, TUBE_ROI_OVERRIDE_PATH)

    for name, path in [
        ("color_corrections", COLOR_CORRECTION_PATH),
        ("features", FEATURE_CSV),
        ("scores", SCORE_CSV),
        ("mask_features", MASK_FEATURE_CSV),
        ("mask_scores", MASK_SCORE_CSV),
    ]:
        frame = read_optional_csv(path)
        frame, csv_counts[name] = update_strip_metadata_frame(frame, strip_uid, sample_ids, updates)
        if not frame.empty or path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False)

    sync_crop_metadata_to_db(load_crop_metadata(CROP_METADATA_PATH))
    sync_manifest_to_db(load_manifest(MANIFEST_PATH))
    sync_roi_templates_to_db(load_roi_templates(ROI_TEMPLATE_PATH), overrides=False)
    sync_roi_templates_to_db(load_tube_roi_overrides(), overrides=True)
    db_counts = update_strip_metadata_database(strip_uid, updates, strip_notes=strip_notes)
    return {
        "strip_uid": strip_uid,
        "sample_count": len(sample_ids),
        "csv_rows_updated": csv_counts,
        "db_rows_updated": db_counts,
    }


def save_initial_manifest_from_crops(crop_rows: pd.DataFrame) -> None:
    if crop_rows.empty:
        return
    manifest = load_manifest(MANIFEST_PATH)
    existing = manifest.set_index("sample_id").to_dict("index") if not manifest.empty else {}
    rows = []
    strip_uids: set[str] = set()
    sample_ids: set[str] = set()
    for _, row in crop_rows.iterrows():
        position = int(row["tube_position"])
        group_id = normalize_group_id(row.get("group_id", ""))
        strip_uid = str(row.get("strip_uid", "") or "").strip() or strip_uid_for(row["date"], group_id, row["set_id"], row["strip_id"])
        sample_id = sample_id_for(row["date"], row["set_id"], row["strip_id"], position, group_id=group_id, strip_uid=strip_uid)
        strip_uids.add(strip_uid)
        sample_ids.add(sample_id)
        old = existing.get(sample_id, {})
        exclude = str(row.get("exclude", "")).lower() in {"true", "1", "yes"}
        old_role = old.get("role", "Clinical Sample")
        role = "Exclude" if exclude else ("Clinical Sample" if old_role == "Exclude" else old_role)
        roi_template_id = old.get("roi_template_id") or roi_template_id_for_strip(
            row["date"],
            row["set_id"],
            row["strip_id"],
            group_id=group_id,
            strip_uid=strip_uid,
        )
        rows.append(
            build_manifest_row(
                strip_uid=strip_uid,
                date=row["date"],
                group_id=group_id,
                set_id=row["set_id"],
                strip_id=row["strip_id"],
                tube_position=position,
                raw_image_path=str(row.get("raw_image_path", "")),
                corrected_image_path=str(row.get("corrected_image_path", "")),
                crop_image_path=str(row.get("crop_image_path", old.get("crop_image_path", ""))),
                role=role,
                sample_name=old.get("sample_name", ""),
                concentration_M=old.get("concentration_M", ""),
                reaction_time_min=row.get("reaction_time_min", old.get("reaction_time_min", "")),
                reference_used=str(row.get("reference_used", old.get("reference_used", False))).lower()
                in {"true", "1", "yes"},
                reference_roi=row.get("reference_roi", old.get("reference_roi", "")),
                qc_status=old.get("qc_status", "ok") if old.get("qc_status", "ok") in QC_OPTIONS else "ok",
                notes=old.get("notes", ""),
                roi_template_id=roi_template_id,
            )
        )
    if strip_uids and not manifest.empty:
        strip_mask = manifest["strip_uid"].astype(str).isin(strip_uids)
        keep_mask = ~strip_mask | manifest["sample_id"].astype(str).isin(sample_ids)
        manifest = manifest.loc[keep_mask].copy()
    save_manifest(upsert_rows(manifest, rows), MANIFEST_PATH)


def update_manifest_roi_template_ids(
    date_value: str,
    set_id: str,
    strip_id: str,
    roi_template_id: str,
    tube_position: int | None = None,
    strip_uid: str = "",
) -> None:
    manifest = load_manifest(MANIFEST_PATH)
    if manifest.empty:
        return
    if strip_uid:
        mask = manifest["strip_uid"].astype(str) == str(strip_uid)
    else:
        mask = (
            (manifest["date"].astype(str) == str(date_value))
            & (manifest["set_id"].astype(str) == str(set_id))
            & (manifest["strip_id"].astype(str) == str(strip_id))
        )
    if tube_position is not None:
        mask = mask & (manifest["tube_position"].astype(int) == int(tube_position))
    manifest.loc[mask, "roi_template_id"] = roi_template_id
    save_manifest(manifest, MANIFEST_PATH)


def save_color_correction_record(record: dict) -> None:
    if COLOR_CORRECTION_PATH.exists():
        existing = pd.read_csv(COLOR_CORRECTION_PATH)
    else:
        existing = pd.DataFrame(columns=COLOR_CORRECTION_COLUMNS)
    for column in COLOR_CORRECTION_COLUMNS:
        if column not in existing.columns:
            existing[column] = ""
        if column not in record:
            record[column] = ""
    updated = pd.concat([existing, pd.DataFrame([record])[COLOR_CORRECTION_COLUMNS]], ignore_index=True)
    COLOR_CORRECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    updated[COLOR_CORRECTION_COLUMNS].to_csv(COLOR_CORRECTION_PATH, index=False)
    group_id = normalize_group_id(record.get("group_id", ""))
    strip_uid = str(record.get("strip_uid", "") or "").strip() or strip_uid_for(
        record.get("date", ""),
        group_id,
        record.get("set_id", ""),
        record.get("strip_id", ""),
    )
    strip_key = db_strip_id(
        record.get("date", ""),
        record.get("set_id", ""),
        record.get("strip_id", ""),
        group_id=group_id,
        strip_uid=strip_uid,
    )
    db_save_strip(
        DB_PATH,
        strip_uid=strip_key,
        strip_id=str(record.get("strip_id", "")),
        group_id=group_id,
        date=record.get("date", ""),
        set_id=record.get("set_id", ""),
        raw_image_path=portable_project_file_path(record.get("raw_image_path", ""), RAW_DIR),
        corrected_image_path=portable_project_file_path(record.get("corrected_image_path", ""), CORRECTED_DIR),
        correction_mode=record.get("correction_mode", ""),
        project_root=PROJECT_DATA,
    )
    for json_key, record_key in [
        ("reference_roi", "reference_roi"),
        ("measured_rgb_before", "measured_rgb_before"),
        ("measured_rgb_after", "measured_rgb_after"),
        ("target_rgb", "target_rgb"),
        ("channel_gains", "channel_gains"),
    ]:
        if isinstance(record.get(record_key), str):
            try:
                record[json_key] = json.loads(record[record_key])
            except json.JSONDecodeError:
                record[json_key] = record[record_key]
    db_save_color_correction(
        DB_PATH,
        strip_uid=strip_key,
        strip_id=str(record.get("strip_id", "")),
        mode=record.get("correction_mode", ""),
        reference_roi=record.get("reference_roi", ""),
        measured_rgb_before=record.get("measured_rgb_before", ""),
        measured_rgb_after=record.get("measured_rgb_after", ""),
        target_rgb=record.get("target_rgb", ""),
        channel_gains=record.get("channel_gains", ""),
    )


def roi_fraction_to_pixels(
    roi_frac: tuple[float, float, float, float],
    image_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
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
    target = np.array(target_rgb, dtype=np.float32)
    gains = target / np.maximum(measured_rgb.astype(np.float32), 1.0)
    corrected = image_rgb.astype(np.float32) * gains.reshape(1, 1, 3)
    return np.clip(corrected, 0, 255).astype(np.uint8), gains


def draw_reference_roi_overlay(
    image_rgb: np.ndarray,
    roi_frac: tuple[float, float, float, float],
    max_width: int = 720,
) -> Image.Image:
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


def missing_roi_template_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    missing = []
    for _, row in manifest.iterrows():
        if row_is_excluded(row):
            continue
        template, _ = roi_template_source_for_row(row)
        if not has_required_rois(template):
            missing.append(row)
    return pd.DataFrame(missing)


def missing_tube_body_mask_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    missing = []
    for _, row in manifest.iterrows():
        if row_is_excluded(row):
            continue
        template, _ = roi_template_source_for_row(row)
        if has_required_rois(template) and template_to_tube_body_mask_spec(template) is None:
            missing.append(row)
    return pd.DataFrame(missing)


def _template_for_editor(
    templates: pd.DataFrame,
    date_value: str,
    set_id: str,
    strip_id: str,
    crop_image_path: str,
    tube_position: int | None = None,
    group_id: str = "",
    strip_uid: str = "",
) -> dict:
    group_id = normalize_group_id(group_id)
    strip_uid = str(strip_uid or "").strip() or strip_uid_for(date_value, group_id, set_id, strip_id)
    if tube_position is None:
        existing = get_strip_template(templates, date_value, set_id, strip_id, group_id=group_id, strip_uid=strip_uid)
        return existing or blank_template(date_value, set_id, strip_id, crop_image_path, group_id=group_id, strip_uid=strip_uid)

    template_id = roi_template_id_for_tube(date_value, set_id, strip_id, tube_position, group_id=group_id, strip_uid=strip_uid)
    matched = templates[templates["roi_template_id"].astype(str) == template_id]
    if not matched.empty:
        return matched.iloc[-1].to_dict()
    base_templates = load_roi_templates(ROI_TEMPLATE_PATH)
    base = get_strip_template(base_templates, date_value, set_id, strip_id, group_id=group_id, strip_uid=strip_uid) or blank_template(
        date_value,
        set_id,
        strip_id,
        crop_image_path,
        group_id=group_id,
        strip_uid=strip_uid,
    )
    override = dict(base)
    override["roi_template_id"] = template_id
    override["strip_uid"] = strip_uid
    override["group_id"] = group_id
    override["tube_position"] = int(tube_position)
    override["scope"] = "tube"
    override["source_crop_image_path"] = crop_image_path
    return override


def _roi_editor_canvas(
    crop_image_path: str,
    roi_name: str,
    template: dict,
    key: str,
) -> tuple[dict, bool]:
    image = Image.open(crop_image_path).convert("RGB").resize((256, 512))
    stroke_colors = {
        "Liquid ROI": "#00b4ff",
        "Pellet ROI": "#ff5050",
    }
    st.caption(f"Draw one rectangle for {roi_name}. The last rectangle drawn is saved.")
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0.05)",
        stroke_width=2,
        stroke_color=stroke_colors[roi_name],
        background_image=image,
        update_streamlit=True,
        height=512,
        width=256,
        drawing_mode="rect",
        key=key,
    )
    rect = rect_from_canvas_json(canvas_result.json_data, 256, 512)
    if st.button(f"Save {roi_name}", key=f"{key}_save", disabled=rect is None):
        template = set_roi_rect(template, roi_name, rect)
        return template, True
    return template, False


def _tube_body_mask_editor(
    crop_image_path: str,
    template: dict,
    key: str,
    title: str = "Tube body mask",
) -> tuple[dict, bool]:
    spec = template_to_tube_body_mask_spec(template) or {
        "top_y_frac": 0.02,
        "bottom_y_frac": 0.98,
        "top_width_fraction": 0.82,
        "bottom_width_fraction": 0.34,
        "center_x_frac": 0.50,
    }
    def _mask_value(name: str, default: float) -> float:
        try:
            value = float(spec.get(name, default))
        except (TypeError, ValueError):
            return default
        return value if np.isfinite(value) else default

    image = Image.open(crop_image_path).convert("RGB").resize((256, 512))
    st.markdown(f"**{title}**")
    st.caption(
        "Mark 4-6 small points around the visible tube body. You do not need to close a polygon manually; "
        "press the finish button after the points are placed. The Liquid/Pellet rectangles still define the "
        "analysis range; this mask removes outside-tube background."
    )
    reset_token_key = f"{key}_point_canvas_reset_token"
    if reset_token_key not in st.session_state:
        st.session_state[reset_token_key] = 0
    point_sort_key = f"{key}_sort_points"
    auto_sort_points = st.checkbox(
        "Auto-sort points around tube body before saving",
        value=True,
        key=point_sort_key,
        help="Keep this on unless you intentionally clicked points in the exact polygon order.",
    )
    canvas_result = st_canvas(
        fill_color="rgba(255, 220, 0, 0.35)",
        stroke_width=2,
        stroke_color="#ffd000",
        background_image=image,
        update_streamlit=True,
        height=512,
        width=256,
        drawing_mode="circle",
        display_toolbar=True,
        key=f"{key}_point_canvas_{st.session_state[reset_token_key]}",
    )
    raw_points = mask_points_from_canvas_json(canvas_result.json_data, 256, 512)
    points = sort_polygon_points_clockwise(raw_points) if raw_points and auto_sort_points else raw_points
    point_count = 0 if points is None else len(points)
    if point_count:
        st.caption(f"Detected mask points: {point_count}. The preview below shows the polygon that will be saved.")
        preview = image.copy().convert("RGBA")
        overlay = Image.new("RGBA", preview.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        pixel_points = [
            (
                int(float(point["x_frac"]) * preview.width),
                int(float(point["y_frac"]) * preview.height),
            )
            for point in points
        ]
        if len(pixel_points) >= 3:
            draw.polygon(pixel_points, fill=(255, 220, 0, 45), outline=(255, 208, 0, 255))
        for idx, (x, y) in enumerate(pixel_points, start=1):
            radius = 5
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(255, 80, 80, 230), outline=(255, 255, 255, 255))
            draw.text((x + 6, y - 8), str(idx), fill=(255, 255, 255, 255))
        st.image(Image.alpha_composite(preview, overlay).convert("RGB"), caption="Tube body mask preview", use_container_width=False)
    else:
        st.caption("No marker points detected yet. Draw small circles on the tube boundary, then press the finish button.")

    saved = False
    cols = st.columns(3)
    if cols[0].button("Finish / use marked points as mask", key=f"{key}_save_polygon_mask", disabled=points is None or len(points) < 4):
        template = set_tube_body_polygon(template, points)
        saved = True
    if cols[1].button("Reset point canvas", key=f"{key}_reset_point_canvas"):
        st.session_state[reset_token_key] += 1
        st.rerun()
    if cols[2].button("Clear saved mask", key=f"{key}_clear_mask"):
        template = clear_tube_body_mask(template)
        saved = True

    with st.expander("Fallback trapezoid controls"):
        st.caption("Use these only if polygon clicking is awkward for a specific image.")
        col_a, col_b = st.columns(2)
        top_y = col_a.slider("Mask top y", 0.0, 1.0, _mask_value("top_y_frac", 0.02), 0.01, key=f"{key}_top_y")
        bottom_y = col_b.slider("Mask bottom y", 0.0, 1.0, _mask_value("bottom_y_frac", 0.98), 0.01, key=f"{key}_bottom_y")
        col_c, col_d, col_e = st.columns(3)
        top_width = col_c.slider("Top width fraction", 0.05, 1.0, _mask_value("top_width_fraction", 0.82), 0.01, key=f"{key}_top_width")
        bottom_width = col_d.slider("Bottom width fraction", 0.02, 1.0, _mask_value("bottom_width_fraction", 0.34), 0.01, key=f"{key}_bottom_width")
        center_x = col_e.slider("Center x", 0.0, 1.0, _mask_value("center_x_frac", 0.50), 0.01, key=f"{key}_center_x")
        if st.button("Save fallback trapezoid mask", key=f"{key}_save_trapezoid_mask", disabled=bottom_y <= top_y):
            template = set_tube_body_trapezoid(
                template,
                top_y_frac=top_y,
                bottom_y_frac=bottom_y,
                top_width_frac=top_width,
                bottom_width_frac=bottom_width,
                center_x_frac=center_x,
            )
            saved = True
    return template, saved


def roi_template_editor(
    date_value: str,
    set_id: str,
    strip_id: str,
    crop_rows: pd.DataFrame,
    group_id: str = "",
    strip_uid: str = "",
) -> None:
    crop_rows = crop_rows[crop_rows["crop_image_path"].map(is_existing_path)]
    if crop_rows.empty:
        return
    first = crop_rows.iloc[0]
    group_id = normalize_group_id(first.get("group_id", group_id))
    strip_uid = str(first.get("strip_uid", strip_uid) or "").strip() or strip_uid_for(date_value, group_id, set_id, strip_id)

    st.subheader("ROI Template")
    st.caption("Draw Liquid and Pellet ROIs with the mouse. The strip template is applied to every tube unless a tube-specific override is saved.")
    templates = load_roi_templates(ROI_TEMPLATE_PATH)
    representative = crop_rows.iloc[0]
    representative_path = str(representative["crop_image_path"])
    template = _template_for_editor(
        templates,
        date_value,
        set_id,
        strip_id,
        representative_path,
        group_id=group_id,
        strip_uid=strip_uid,
    )

    st.markdown("**Strip-Level ROI Template**")
    roi_choice = st.radio(
        "ROI to draw",
        ["Liquid ROI", "Pellet ROI", "Tube body mask"],
        horizontal=True,
        key=f"strip_roi_choice_{strip_uid}",
    )
    if roi_choice == "Tube body mask":
        updated_template, saved = _tube_body_mask_editor(
            representative_path,
            template,
            key=f"strip_tube_mask_{strip_uid}",
            title="Strip-level tube body polygon mask",
        )
    else:
        updated_template, saved = _roi_editor_canvas(
            representative_path,
            roi_choice,
            template,
            key=f"strip_roi_canvas_{strip_uid}_{roi_choice}",
        )
    if saved:
        updated_template["strip_uid"] = strip_uid
        updated_template["date"] = date_value
        updated_template["group_id"] = group_id
        updated_template["set_id"] = set_id
        updated_template["strip_id"] = strip_id
        updated_template["tube_position"] = ""
        updated_template["scope"] = "strip"
        updated_template["source_crop_image_path"] = representative_path
        templates = upsert_template(templates, updated_template)
        save_roi_templates(templates, ROI_TEMPLATE_PATH)
        sync_roi_templates_to_db(templates, overrides=False)
        update_manifest_roi_template_ids(date_value, set_id, strip_id, updated_template["roi_template_id"], strip_uid=strip_uid)
        st.success(f"Saved strip ROI template {updated_template['roi_template_id']}.")
        template = updated_template

    latest_template = get_strip_template(
        load_roi_templates(ROI_TEMPLATE_PATH),
        date_value,
        set_id,
        strip_id,
        group_id=group_id,
        strip_uid=strip_uid,
    ) or template
    if template_to_tube_body_mask_spec(latest_template) is None:
        st.warning("No tube body mask is defined. Feature extraction will use rectangular ROIs and may include outside-tube background near the conical tip.")
    if has_required_rois(latest_template):
        preview_path = ROI_QC_DIR / f"{roi_template_id_for_strip(date_value, set_id, strip_id, group_id=group_id, strip_uid=strip_uid)}_preview.png"
        st.image(
            save_roi_overlay_for_template(representative_path, latest_template, preview_path),
            caption="Current strip ROI template overlay",
            use_container_width=False,
        )
    else:
        st.warning("Liquid ROI and Pellet ROI are required before feature extraction.")

    with st.expander("Per-tube ROI override"):
        selected_position = st.selectbox(
            "Tube to override",
            [int(v) for v in crop_rows["tube_position"].tolist()],
            key=f"override_tube_{strip_uid}",
        )
        selected_row = crop_rows[crop_rows["tube_position"].astype(int) == int(selected_position)].iloc[0]
        selected_crop = str(selected_row["crop_image_path"])
        override_templates = load_tube_roi_overrides()
        override_template = _template_for_editor(
            override_templates,
            date_value,
            set_id,
            strip_id,
            selected_crop,
            tube_position=int(selected_position),
            group_id=group_id,
            strip_uid=strip_uid,
        )
        override_choice = st.radio(
            "Override ROI to draw",
            ["Liquid ROI", "Pellet ROI", "Tube body mask"],
            horizontal=True,
            key=f"override_roi_choice_{strip_uid}_{selected_position}",
        )
        if override_choice == "Tube body mask":
            override_template, override_saved = _tube_body_mask_editor(
                selected_crop,
                override_template,
                key=f"override_tube_mask_{strip_uid}_{selected_position}",
                title="Tube-specific tube body polygon mask",
            )
        else:
            override_template, override_saved = _roi_editor_canvas(
                selected_crop,
                override_choice,
                override_template,
                key=f"override_roi_canvas_{strip_uid}_{selected_position}_{override_choice}",
            )
        if override_saved:
            override_template["strip_uid"] = strip_uid
            override_template["date"] = date_value
            override_template["group_id"] = group_id
            override_template["set_id"] = set_id
            override_template["strip_id"] = strip_id
            override_template["tube_position"] = int(selected_position)
            override_template["scope"] = "tube"
            override_template["source_crop_image_path"] = selected_crop
            override_templates = upsert_template(override_templates, override_template)
            save_roi_templates(override_templates, TUBE_ROI_OVERRIDE_PATH)
            sync_roi_templates_to_db(override_templates, overrides=True)
            update_manifest_roi_template_ids(
                date_value,
                set_id,
                strip_id,
                override_template["roi_template_id"],
                tube_position=int(selected_position),
                strip_uid=strip_uid,
            )
            st.success(f"Saved ROI override for tube {selected_position}.")


def register_strip_ui(prefix: str = "register", prediction_defaults: bool = False) -> dict | None:
    st.subheader("Strip Metadata")
    col_a, col_b, col_c, col_d, col_e = st.columns([1.1, 1, 1, 1, 1])
    with col_a:
        date_value = st.date_input("Date", value=date.today(), key=f"{prefix}_date")
    with col_b:
        set_id = clean_token(st.text_input("set_id", value="set01", key=f"{prefix}_set"), "set01")
    with col_c:
        strip_id = clean_token(st.text_input("strip_id", value="strip01", key=f"{prefix}_strip"), "strip01")
    with col_d:
        reaction_time = st.number_input("Reaction time (min)", min_value=0.0, value=30.0, step=1.0, key=f"{prefix}_time")
    with col_e:
        tube_count = int(st.number_input("Tubes in image", min_value=1, max_value=24, value=8, step=1, key=f"{prefix}_tube_count"))

    st.markdown("**Group**")
    group_id = group_id_selector(prefix, default_group="group01")

    st.subheader("Image")
    uploaded = st.file_uploader("Upload strip image", type=["jpg", "jpeg", "png", "tif", "tiff"], key=f"{prefix}_upload")
    strip_notes = st.text_area("Strip notes", value="", key=f"{prefix}_notes")

    if not uploaded:
        return None

    if st.button("Register strip image", type="primary", key=f"{prefix}_run"):
        strip_uid = strip_uid_for(date_value, group_id, set_id, strip_id)
        raw_path = save_uploaded_image(uploaded, date_value, group_id, set_id, strip_id, strip_uid)

        rows = []
        for position in range(1, tube_count + 1):
            rows.append(
                {
                    "tube_position": position,
                    "x": "",
                    "y": "",
                    "w": "",
                    "h": "",
                    "exclude": False,
                    "bottom_trim_fraction": 0.04,
                    "source": "registered_pending_crop",
                }
            )
        boxes_df = pd.DataFrame(rows)
        boxes_df.insert(0, "reference_roi", "")
        boxes_df.insert(0, "reference_used", False)
        boxes_df.insert(0, "reaction_time_min", reaction_time)
        boxes_df.insert(0, "corrected_image_path", "")
        boxes_df.insert(0, "raw_image_path", str(raw_path))
        boxes_df.insert(0, "strip_id", strip_id)
        boxes_df.insert(0, "set_id", set_id)
        boxes_df.insert(0, "group_id", group_id)
        boxes_df.insert(0, "date", str(date_value))
        boxes_df.insert(0, "strip_uid", strip_uid)
        boxes_df["crop_image_path"] = ""
        upsert_crop_metadata(boxes_df)
        db_save_strip(
            DB_PATH,
            strip_uid=strip_uid,
            strip_id=strip_id,
            date=str(date_value),
            group_id=group_id,
            set_id=set_id,
            reaction_time_min=reaction_time,
            raw_image_path=raw_path,
            corrected_image_path="",
            correction_mode="registered_raw",
            notes=strip_notes,
            project_root=PROJECT_DATA,
        )

        st.session_state.current_strip = {"strip_uid": strip_uid, "date": str(date_value), "group_id": group_id, "set_id": set_id, "strip_id": strip_id}
        st.success("Strip registered. Continue to Crop to apply color correction and generate fixed-size tube crops.")
        st.image(str(raw_path), caption="Registered raw strip image", use_container_width=True)
        return {"strip_uid": strip_uid, "date": str(date_value), "group_id": group_id, "set_id": set_id, "strip_id": strip_id}
    return None


def page_home() -> None:
    st.header("Home")
    st.write("Main pipeline: mask-based tube/hydrogel/liquid segmentation, feature extraction, and Target On/Off classification.")

    status = project_status()
    cols = st.columns(6)
    cols[0].metric("Registered strips", status["registered_strips"])
    cols[1].metric("Cropped tubes", status["cropped_tubes"])
    cols[2].metric("Annotated tubes", status["annotated_tubes"])
    cols[3].metric("Mask-corrected tubes", status["mask_corrected_tubes"])
    cols[4].metric("Mask feature rows", status["mask_feature_rows"])
    cols[5].metric("Trained model", "Yes" if status["model_exists"] else "No")
    mask_cols = st.columns(4)
    mask_cols[0].metric("Masked tubes", status["mask_record_tubes"])
    mask_cols[1].metric("Mask rows", status["mask_records"])
    mask_cols[2].metric("Mask types/tube", status["mask_types_per_tube"])
    mask_cols[3].metric("Legacy ROI tubes", status["tubes_with_roi_template"])
    st.caption("Mask rows are stored per tube and per mask type, so one tube can create about 11 mask rows.")
    st.caption(f"Current project directory: {status['project_directory']}")
    st.caption(f"Current database: {status['database_path']}")
    st.caption(f"Current output directory: {status['output_directory']}")
    if status.get("active_model_label"):
        st.caption(f"Active model: {status['active_model_label']}")

    st.subheader("Main Mask-Based Workflow")
    main_pages = [
        "Upload",
        "Crop",
        "Masking",
        "Review",
        "Annotate",
        "Score",
        "Models",
        "Predict",
        "Settings",
    ]
    for row_start in range(0, len(main_pages), 3):
        row_pages = main_pages[row_start : row_start + 3]
        cols = st.columns(len(row_pages))
        for col, page_name in zip(cols, row_pages):
            col.button(page_name, use_container_width=True, on_click=go_to_page, args=(page_name,))

    st.caption("Legacy manual ROI tools are available inside Settings.")


def page_upload_register() -> None:
    page_header("Upload", "Register strip images. The app keeps strip_uid as the internal unique identifier.")
    register_strip_ui("register")


def page_color_correction() -> None:
    page_header(
        "Crop",
        "Apply optional reference/background RGB correction, then detect and save fixed-size tube crops for mask building.",
    )
    selected = select_registered_strip()
    if not selected:
        return
    crop_rows = crop_rows_for_strip(selected["date"], selected["set_id"], selected["strip_id"], strip_uid=selected["strip_uid"])
    color_brightness_correction_section(
        selected["date"],
        selected["set_id"],
        selected["strip_id"],
        crop_rows,
        group_id=selected["group_id"],
        strip_uid=selected["strip_uid"],
    )
    refreshed = crop_rows_for_strip(selected["date"], selected["set_id"], selected["strip_id"], strip_uid=selected["strip_uid"])
    tube_crop_review_section(
        selected["date"],
        selected["set_id"],
        selected["strip_id"],
        refreshed,
        group_id=selected["group_id"],
        strip_uid=selected["strip_uid"],
    )


def color_brightness_correction_section(
    date_value: str,
    set_id: str,
    strip_id: str,
    crop_rows: pd.DataFrame,
    group_id: str = "",
    strip_uid: str = "",
) -> None:
    st.subheader("Color Correction")
    st.caption(
        "Optional manual per-channel correction from a selected reference ROI. "
        "Raw images are preserved; corrected images are saved separately and used by the tube cropping step below."
    )
    if crop_rows.empty:
        st.info("Register the strip before applying color correction.")
        return
    first = crop_rows.iloc[0]
    group_id = normalize_group_id(first.get("group_id", group_id))
    strip_uid = str(first.get("strip_uid", strip_uid) or "").strip() or strip_uid_for(date_value, group_id, set_id, strip_id)

    raw_path = Path(str(crop_rows.iloc[0].get("raw_image_path", "")))
    current_path = image_path_from_crop_rows(crop_rows)
    if not raw_path.exists() or current_path is None:
        st.warning("Raw/current strip image is missing.")
        return

    current_cols = st.columns(2)
    with current_cols[0]:
        st.image(str(current_path), caption="Current downstream strip image", use_container_width=True)
    with current_cols[1]:
        st.image(str(raw_path), caption="Original raw strip image", use_container_width=True)

    raw_rgb = read_rgb(raw_path)
    image_h, image_w = raw_rgb.shape[:2]
    canvas_width = min(900, image_w)
    canvas_height = max(1, int(round(image_h * canvas_width / max(image_w, 1))))
    canvas_image = Image.fromarray(raw_rgb).resize((canvas_width, canvas_height))

    st.write("Draw one rectangle on the raw image for the reference ROI.")
    canvas_result = st_canvas(
        fill_color="rgba(255, 80, 80, 0.08)",
        stroke_width=2,
        stroke_color="#ff5050",
        background_image=canvas_image,
        update_streamlit=True,
        height=canvas_height,
        width=canvas_width,
        drawing_mode="rect",
        key=f"manual_color_canvas_{strip_uid}",
    )
    drawn_roi = rect_from_canvas_json(canvas_result.json_data, canvas_width, canvas_height)

    with st.expander("Numeric ROI fallback"):
        use_numeric_roi = st.checkbox("Use numeric x/y/w/h instead of drawn rectangle", key=f"use_numeric_color_roi_{strip_uid}")
        numeric_cols = st.columns(4)
        numeric_x = numeric_cols[0].number_input("x", min_value=0, max_value=max(0, image_w - 1), value=0, step=1, key=f"color_roi_x_{strip_uid}")
        numeric_y = numeric_cols[1].number_input("y", min_value=0, max_value=max(0, image_h - 1), value=0, step=1, key=f"color_roi_y_{strip_uid}")
        numeric_w = numeric_cols[2].number_input("w", min_value=1, max_value=image_w, value=min(100, image_w), step=1, key=f"color_roi_w_{strip_uid}")
        numeric_h = numeric_cols[3].number_input("h", min_value=1, max_value=image_h, value=min(100, image_h), step=1, key=f"color_roi_h_{strip_uid}")

    if use_numeric_roi:
        roi_frac = roi_pixels_to_fraction(int(numeric_x), int(numeric_y), int(numeric_w), int(numeric_h), raw_rgb.shape[:2])
    else:
        roi_frac = drawn_roi

    target_cols = st.columns(3)
    target_r = target_cols[0].number_input("Target R", min_value=0, max_value=255, value=128, step=1, key=f"manual_target_r_{strip_uid}")
    target_g = target_cols[1].number_input("Target G", min_value=0, max_value=255, value=128, step=1, key=f"manual_target_g_{strip_uid}")
    target_b = target_cols[2].number_input("Target B", min_value=0, max_value=255, value=128, step=1, key=f"manual_target_b_{strip_uid}")
    target_rgb = (int(target_r), int(target_g), int(target_b))

    preview_payload = None
    if roi_frac is None:
        st.info("Draw a reference rectangle, or enable numeric ROI fallback.")
    else:
        before_stats = roi_rgb_stats(raw_rgb, roi_frac)
        corrected_preview, gains = apply_manual_channel_correction(raw_rgb, before_stats["mean"], target_rgb)
        after_stats = roi_rgb_stats(corrected_preview, roi_frac)
        preview_payload = {
            "before_stats": before_stats,
            "after_stats": after_stats,
            "corrected_preview": corrected_preview,
            "gains": gains,
        }
        roi_payload = reference_roi_payload(roi_frac, raw_rgb.shape[:2])
        st.write(f"Reference ROI: `{roi_payload}`")

        metric_cols = st.columns(4)
        metric_cols[0].metric("Measured mean R", f"{before_stats['mean'][0]:.1f}")
        metric_cols[1].metric("Measured mean G", f"{before_stats['mean'][1]:.1f}")
        metric_cols[2].metric("Measured mean B", f"{before_stats['mean'][2]:.1f}")
        metric_cols[3].metric("Mean RGB", f"[{before_stats['mean'][0]:.1f}, {before_stats['mean'][1]:.1f}, {before_stats['mean'][2]:.1f}]")
        std_cols = st.columns(3)
        std_cols[0].metric("ROI std R", f"{before_stats['std'][0]:.1f}")
        std_cols[1].metric("ROI std G", f"{before_stats['std'][1]:.1f}")
        std_cols[2].metric("ROI std B", f"{before_stats['std'][2]:.1f}")

        for warning in color_correction_warnings(before_stats, gains):
            st.warning(warning)

        st.write(f"Target RGB: `{list(target_rgb)}`")
        st.write(f"Channel gains: `[{gains[0]:.3f}, {gains[1]:.3f}, {gains[2]:.3f}]`")
        st.write(
            "Measured RGB after preview correction: "
            f"`[{after_stats['mean'][0]:.1f}, {after_stats['mean'][1]:.1f}, {after_stats['mean'][2]:.1f}]`"
        )

        preview_cols = st.columns(2)
        with preview_cols[0]:
            st.image(draw_reference_roi_overlay(raw_rgb, roi_frac), caption="Raw image with reference ROI", use_container_width=True)
        with preview_cols[1]:
            st.image(draw_reference_roi_overlay(corrected_preview, roi_frac), caption="Corrected preview with reference ROI", use_container_width=True)

    button_cols = st.columns(3)
    apply_disabled = roi_frac is None
    if button_cols[0].button("Apply correction to this strip", type="primary", disabled=apply_disabled):
        _, warnings = apply_manual_color_correction_to_strip(
            date_value,
            set_id,
            strip_id,
            roi_frac,
            target_rgb,
            group_id=group_id,
            strip_uid=strip_uid,
        )
        st.success("Manual color correction saved. Use Tube Cropping below to detect/review boxes and save fixed-size crops.")
        for warning in warnings:
            st.warning(warning)
        st.rerun()
    if button_cols[1].button("Use raw image without correction"):
        use_raw_image_for_strip(
            date_value,
            set_id,
            strip_id,
            correction_mode="use_raw_without_correction",
            group_id=group_id,
            strip_uid=strip_uid,
        )
        st.success("Raw image selected for downstream analysis. Use Tube Cropping below to detect/review boxes and save fixed-size crops.")
        st.rerun()
    if button_cols[2].button("Reset correction"):
        use_raw_image_for_strip(
            date_value,
            set_id,
            strip_id,
            correction_mode="reset_correction",
            group_id=group_id,
            strip_uid=strip_uid,
            remove_corrected_file=True,
        )
        st.success("Correction reset. Raw image selected and corrected image file removed if it existed.")
        st.rerun()

    strips = strip_options_from_crop_metadata()
    if not strips.empty:
        st.markdown("**Batch correction**")
        labels = strips["label"].tolist()
        selected_labels = st.multiselect(
            "Selected strips",
            labels,
            default=[],
            key=f"batch_color_correction_{strip_uid}",
        )
        if st.button("Apply same reference ROI and target RGB to selected strips", disabled=apply_disabled or not selected_labels):
            applied = 0
            for label in selected_labels:
                row = strips.loc[strips["label"] == label].iloc[0]
                try:
                    apply_manual_color_correction_to_strip(
                        str(row["date"]),
                        str(row["set_id"]),
                        str(row["strip_id"]),
                        roi_frac,
                        target_rgb,
                        group_id=str(row.get("group_id", "")),
                        strip_uid=str(row.get("strip_uid", "")),
                    )
                    applied += 1
                except Exception as exc:
                    st.warning(f"Skipped {label}: {exc}")
            st.success(f"Applied manual correction to {applied} strip(s).")
            st.rerun()


def tube_crop_review_section(
    date_value: str,
    set_id: str,
    strip_id: str,
    crop_rows: pd.DataFrame,
    group_id: str = "",
    strip_uid: str = "",
    allow_auto_detection: bool = True,
) -> None:
    st.subheader("Tube Cropping")
    st.caption(
        "Tube boxes are detected on the current downstream strip image. Saved tube crops are resized to a fixed "
        "256 x 512 px size so later mask generation and feature extraction use consistent geometry."
    )
    image_path = image_path_from_crop_rows(crop_rows)
    if crop_rows.empty or image_path is None:
        st.info("Register the strip and choose raw/corrected image before tube cropping.")
        return

    first = crop_rows.iloc[0]
    group_id = normalize_group_id(first.get("group_id", group_id))
    strip_uid = str(first.get("strip_uid", strip_uid) or "").strip() or strip_uid_for(date_value, group_id, set_id, strip_id)
    with Image.open(image_path) as strip_image:
        image_w, image_h = strip_image.size

    initial_tube_count = inferred_tube_count(crop_rows)
    expected_count = int(
        st.number_input(
            "Tubes in image",
            min_value=1,
            max_value=24,
            value=initial_tube_count,
            step=1,
            key=f"tube_crop_expected_count_{strip_uid}",
            help="Set this to the actual number of tubes visible in the strip image before detection or ML crop prediction.",
        )
    )

    rerun_detection = False
    force_detection = False
    if allow_auto_detection:
        detect_cols = st.columns([1, 1, 2])
        rerun_detection = detect_cols[0].button("Auto-detect tube boxes", type="primary", key=f"detect_tubes_{strip_uid}")
        force_detection = detect_cols[1].button("Re-detect tube boxes", key=f"redetect_tubes_{strip_uid}")
        detect_cols[2].metric("Saved crop size", "256 x 512 px")
    else:
        st.metric("Saved crop size", "256 x 512 px")
        st.caption(
            "Prediction uses the ML-assisted crop model. The older OpenCV auto-detect crop button is hidden here."
        )

    st.subheader("Crop Model")
    st.caption(
        "Optional ML-assisted rectangular crop box prediction. The model learns reviewed box geometry plus a visual "
        "tube template from saved crop images, then predicts fixed-size boxes that you review before saving."
    )
    from src.crop_model import crop_model_training_summary, predict_crop_boxes, train_crop_box_model

    crop_meta = load_crop_metadata(CROP_METADATA_PATH)
    training_summary = crop_model_training_summary(crop_meta)
    summary_cols = st.columns(5)
    summary_cols[0].metric("Training crop rows", training_summary["training_rows"])
    summary_cols[1].metric("Training strips", training_summary["training_strips"])
    median_w = training_summary.get("median_width_px")
    median_h = training_summary.get("median_height_px")
    summary_cols[2].metric("Learned median width", "" if pd.isna(median_w) else f"{median_w:.0f}px")
    summary_cols[3].metric("Learned median height", "" if pd.isna(median_h) else f"{median_h:.0f}px")
    summary_cols[4].metric("Image crops learned", training_summary.get("visual_training_crops", 0))

    train_cols = st.columns(3)
    crop_trees = train_cols[0].number_input("Crop model trees", 50, 800, 300, 50, key=f"crop_model_trees_{strip_uid}")
    crop_depth = train_cols[1].number_input("Crop model max depth", 2, 50, 12, 1, key=f"crop_model_depth_{strip_uid}")
    if train_cols[2].button(
        "Train crop model",
        disabled=training_summary["training_rows"] < 8,
        key=f"train_crop_model_{strip_uid}",
    ):
        try:
            metadata = train_crop_box_model(
                crop_meta,
                CROP_MODEL_DIR,
                n_estimators=int(crop_trees),
                max_depth=int(crop_depth),
            )
            st.success(f"Trained crop model: {metadata['model_id']}")
            st.rerun()
        except Exception as exc:
            st.error(f"Crop model training failed: {exc}")

    crop_models = load_crop_model_table()
    if crop_models.empty:
        st.info("No trained crop model yet. Save/review crop boxes for at least one full strip, then train.")
    else:
        def safe_model_int(value, fallback: int = 0) -> int:
            try:
                if pd.isna(value):
                    return fallback
                return int(float(value))
            except (TypeError, ValueError):
                return fallback

        def safe_model_float(value, fallback: float) -> float:
            try:
                if pd.isna(value):
                    return fallback
                return float(value)
            except (TypeError, ValueError):
                return fallback

        model_labels = {
            (
                f"{row.get('model_id')} | {row.get('training_date', '')} | "
                f"{safe_model_int(row.get('training_strips', 0))} strips | "
                f"{safe_model_int(row.get('visual_training_crops', 0))} image crops"
            ): row
            for _, row in crop_models.iterrows()
        }
        selected_crop_model_label = st.selectbox("Crop model", list(model_labels.keys()), key=f"crop_model_select_{strip_uid}")
        selected_crop_model = model_labels[selected_crop_model_label]
        if has_valid_crop_boxes(crop_rows, expected_count=expected_count):
            suggested_w = int(pd.to_numeric(crop_rows["w"], errors="coerce").dropna().median())
            suggested_h = int(pd.to_numeric(crop_rows["h"], errors="coerce").dropna().median())
        else:
            suggested_w = int(round(safe_model_float(selected_crop_model.get("median_width_px"), image_w * 0.09)))
            suggested_h = int(round(safe_model_float(selected_crop_model.get("median_height_px"), image_h * 0.82)))
        suggested_w = max(8, min(suggested_w, image_w))
        suggested_h = max(16, min(suggested_h, image_h))
        size_cols = st.columns(3)
        fixed_crop_w = size_cols[0].number_input(
            "Rectangle width on strip image (px)",
            min_value=8,
            max_value=image_w,
            value=suggested_w,
            step=1,
            key=f"crop_model_width_{strip_uid}",
        )
        fixed_crop_h = size_cols[1].number_input(
            "Rectangle height on strip image (px)",
            min_value=16,
            max_value=image_h,
            value=suggested_h,
            step=1,
            key=f"crop_model_height_{strip_uid}",
        )
        size_cols[2].caption(
            f"All {expected_count} predicted boxes use this same rectangle size. Choose the tightest size that contains each tube."
        )
        if st.button("Predict fixed-size tube boxes with crop model", type="primary", key=f"predict_crop_boxes_{strip_uid}"):
            try:
                predicted_boxes = predict_crop_boxes(
                    image_path,
                    selected_crop_model.get("model_path", ""),
                    rectangle_size_px=(int(fixed_crop_w), int(fixed_crop_h)),
                    expected_count=expected_count,
                )
            except Exception as exc:
                st.error(f"Crop prediction failed: {exc}")
            else:
                predicted = boxes_to_dataframe(predicted_boxes)
                for column in [
                    "strip_uid",
                    "date",
                    "group_id",
                    "set_id",
                    "strip_id",
                    "raw_image_path",
                    "corrected_image_path",
                    "reaction_time_min",
                    "reference_used",
                    "reference_roi",
                ]:
                    predicted[column] = first.get(column, "")
                predicted["crop_image_path"] = ""
                upsert_crop_metadata(predicted[CROP_METADATA_COLUMNS])
                draw_tube_overlay(image_path, predicted.to_dict("records"), overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid))
                st.success("Predicted fixed-size rectangular crop boxes. Review them below, then save crops.")
                st.rerun()

    if allow_auto_detection and (rerun_detection or force_detection or not has_valid_crop_boxes(crop_rows, expected_count=expected_count)):
        if not has_valid_crop_boxes(crop_rows, expected_count=expected_count) and not (rerun_detection or force_detection):
            st.info("No valid crop boxes are saved yet. Click Auto-detect tube boxes.")
        if rerun_detection or force_detection:
            boxes, warnings = detect_tube_boxes(image_path, expected_count=expected_count)
            boxes_df = boxes_to_dataframe(boxes)
            for column in [
                "strip_uid",
                "date",
                "group_id",
                "set_id",
                "strip_id",
                "raw_image_path",
                "corrected_image_path",
                "reaction_time_min",
                "reference_used",
                "reference_roi",
            ]:
                boxes_df[column] = first.get(column, "")
            boxes_df["crop_image_path"] = ""
            upsert_crop_metadata(boxes_df[CROP_METADATA_COLUMNS])
            overlay = draw_tube_overlay(image_path, boxes_df.to_dict("records"), overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid))
            st.image(overlay, caption="Detected tube boxes", use_container_width=True)
            for warning in warnings:
                st.warning(warning)
            crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)

    if not has_valid_crop_boxes(crop_rows, expected_count=expected_count):
        if not allow_auto_detection:
            st.info(
                "No valid crop boxes are saved yet. Use the Crop Model section above to predict fixed-size tube boxes, "
                "then review and save the crops."
            )
        return

    editable = crop_rows[["tube_position", "x", "y", "w", "h", "exclude", "bottom_trim_fraction", "source"]].copy()
    for column in ["tube_position", "x", "y", "w", "h"]:
        editable[column] = pd.to_numeric(editable[column], errors="coerce").fillna(0).astype(int)
    editable["bottom_trim_fraction"] = pd.to_numeric(editable["bottom_trim_fraction"], errors="coerce").fillna(0.04)
    st.caption("Review the crop boxes. Manual edits are allowed, but every saved crop will be resized to the same analysis size.")
    edited = st.data_editor(
        editable,
        hide_index=True,
        num_rows="dynamic",
        column_config={
            "tube_position": st.column_config.NumberColumn("Tube", disabled=False),
            "exclude": st.column_config.CheckboxColumn("Exclude"),
            "bottom_trim_fraction": st.column_config.NumberColumn("Bottom label trim", min_value=0.0, max_value=0.35, step=0.01),
            "source": st.column_config.TextColumn("Source", disabled=True),
        },
        key=f"tube_crop_editor_{strip_uid}",
    )

    edited_clean = edited.copy()
    for column in ["tube_position", "x", "y", "w", "h"]:
        edited_clean[column] = pd.to_numeric(edited_clean[column], errors="coerce")
    edited_clean = edited_clean.dropna(subset=["tube_position", "x", "y", "w", "h"])
    edited_clean = edited_clean[(edited_clean["w"] > 0) & (edited_clean["h"] > 0)].copy()
    for column in ["tube_position", "x", "y", "w", "h"]:
        edited_clean[column] = edited_clean[column].astype(int)
    if edited_clean.empty:
        st.warning("No valid crop boxes are available to preview or save.")
        return
    if len(edited_clean) != expected_count:
        st.warning(f"Expected {expected_count} tube boxes, but {len(edited_clean)} valid box(es) are currently defined.")

    overlay_path = draw_tube_overlay(image_path, edited_clean.to_dict("records"), overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid))
    st.image(overlay_path, caption="Current tube crop boxes", use_container_width=True)

    margin_px = st.number_input("Crop margin (pixels)", min_value=0, max_value=80, value=8, step=1, key=f"crop_margin_{strip_uid}")
    if st.button("Save fixed-size tube crops", type="primary", key=f"save_crops_{strip_uid}", disabled=len(edited_clean) != expected_count):
        updated = edited_clean.copy()
        for column in [
            "strip_uid",
            "date",
            "group_id",
            "set_id",
            "strip_id",
            "raw_image_path",
            "corrected_image_path",
            "reaction_time_min",
            "reference_used",
            "reference_roi",
        ]:
            updated[column] = first.get(column, "")
        cropped = crop_all_tubes(
            image_path,
            updated,
            CROPS_DIR,
            date_token(date_value),
            set_id,
            strip_id,
            group_id=group_id,
            strip_uid=strip_uid,
            margin_px=int(margin_px),
            target_size=(256, 512),
        )
        upsert_crop_metadata(cropped[CROP_METADATA_COLUMNS])
        save_initial_manifest_from_crops(cropped[CROP_METADATA_COLUMNS])
        draw_tube_overlay(image_path, cropped.to_dict("records"), overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid))
        st.success(f"Saved {len(cropped)} fixed-size tube crop(s).")
        crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)

    crop_paths = [path for path in crop_rows.get("crop_image_path", []) if is_existing_path(path)]
    if crop_paths:
        st.subheader("Saved Tube Crops")
        columns = st.columns(4)
        for idx, path in enumerate(crop_paths):
            with columns[idx % 4]:
                st.image(path, caption=Path(path).stem, use_container_width=True)


def page_crop_review() -> None:
    page_header("Crop Review")
    selected = select_registered_strip()
    if not selected:
        return
    date_value = selected["date"]
    group_id = selected["group_id"]
    set_id = selected["set_id"]
    strip_id = selected["strip_id"]
    strip_uid = selected["strip_uid"]
    crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
    image_path = image_path_from_crop_rows(crop_rows)
    if image_path is None:
        st.error("The registered raw/corrected image could not be found.")
        return

    color_brightness_correction_section(date_value, set_id, strip_id, crop_rows, group_id=group_id, strip_uid=strip_uid)
    crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
    image_path = image_path_from_crop_rows(crop_rows)
    if image_path is None:
        st.error("The registered raw/corrected image could not be found after color correction refresh.")
        return

    st.caption("Adjust coordinates as needed. Marking Exclude here will carry into manifest metadata.")
    editable = crop_rows[["tube_position", "x", "y", "w", "h", "exclude", "bottom_trim_fraction", "source"]].copy()
    edited = st.data_editor(
        editable,
        hide_index=True,
        num_rows="fixed",
        column_config={
            "tube_position": st.column_config.NumberColumn("Tube", disabled=True),
            "exclude": st.column_config.CheckboxColumn("Exclude"),
            "bottom_trim_fraction": st.column_config.NumberColumn("Bottom label trim", min_value=0.0, max_value=0.35, step=0.01),
            "source": st.column_config.TextColumn("Source", disabled=True),
        },
        key=f"crop_editor_{strip_uid}",
    )

    preview_path = draw_tube_overlay(image_path, edited.to_dict("records"), overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid))
    st.image(preview_path, caption="Current crop boxes", use_container_width=True)

    margin_px = st.number_input("Crop margin (pixels)", min_value=0, max_value=80, value=8, step=1)
    if st.button("Save crop boxes and crop tubes", type="primary"):
        updated = edited.copy()
        for column in ["strip_uid", "date", "group_id", "set_id", "strip_id", "raw_image_path", "corrected_image_path", "reaction_time_min", "reference_used", "reference_roi"]:
            updated[column] = crop_rows.iloc[0].get(column, "")
        cropped = crop_all_tubes(
            image_path,
            updated,
            CROPS_DIR,
            date_token(date_value),
            set_id,
            strip_id,
            group_id=group_id,
            strip_uid=strip_uid,
            margin_px=margin_px,
        )
        upsert_crop_metadata(cropped[CROP_METADATA_COLUMNS])
        save_initial_manifest_from_crops(cropped[CROP_METADATA_COLUMNS])
        draw_tube_overlay(image_path, cropped.to_dict("records"), overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid))
        st.success(f"Saved crop metadata and {len(cropped)} tube crops.")

    refreshed = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
    crop_paths = [path for path in refreshed.get("crop_image_path", []) if is_existing_path(path)]
    if crop_paths:
        st.subheader("Saved Tube Crops")
        columns = st.columns(4)
        for idx, path in enumerate(crop_paths):
            with columns[idx % 4]:
                st.image(path, caption=Path(path).stem, use_container_width=True)


def page_roi_editor() -> None:
    page_header("ROI Editor", "Draw strip-level Liquid/Pellet ROI templates and optional per-tube overrides.")
    selected = select_registered_strip()
    if not selected:
        return
    date_value = selected["date"]
    group_id = selected["group_id"]
    set_id = selected["set_id"]
    strip_id = selected["strip_id"]
    strip_uid = selected["strip_uid"]
    crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
    if crop_rows.empty or not crop_rows["crop_image_path"].map(is_existing_path).any():
        st.info("Save tube crops on Crop Review before editing ROIs.")
        return
    roi_template_editor(date_value, set_id, strip_id, crop_rows, group_id=group_id, strip_uid=strip_uid)


def roi_overlay_path_for_sample(sample_id: str) -> Path:
    return ROI_QC_DIR / f"{sample_id}_roi_overlay.png"


def mask_overlay_path_for_sample(sample_id: str) -> Path:
    return MASK_OVERLAY_DIR / f"{sample_id}_mask_overlay.png"


def analysis_crop_path_for_sample(sample_id: str) -> Path:
    return ANALYSIS_CROPS_DIR / f"{sample_id}_analysis.png"


def mask_records_for_sample(mask_records: pd.DataFrame, sample_id: str) -> pd.DataFrame:
    if mask_records.empty or "sample_id" not in mask_records.columns:
        return pd.DataFrame()
    return mask_records[mask_records["sample_id"].astype(str) == str(sample_id)].copy()


def mask_record_summary(mask_records: pd.DataFrame, sample_id: str) -> dict:
    rows = mask_records_for_sample(mask_records, sample_id)
    if rows.empty:
        return {
            "source": "missing mask",
            "tube_body_status": "missing",
            "hydrogel_status": "missing",
            "valid_liquid_status": "missing",
            "review_status": "missing",
            "has_required_masks": False,
        }
    by_type = {str(row.get("mask_type", "")): row.to_dict() for _, row in rows.iterrows()}

    def status(mask_type: str) -> str:
        record = by_type.get(mask_type, {})
        return str(record.get("annotation_status") or record.get("mask_status") or "missing")

    created_by = sorted(
        {
            str(value)
            for value in rows.get("created_by", pd.Series(dtype=str)).fillna("").astype(str)
            if str(value).strip()
        }
    )
    statuses = set(rows.get("annotation_status", pd.Series(dtype=str)).fillna("").astype(str))
    statuses |= set(rows.get("mask_status", pd.Series(dtype=str)).fillna("").astype(str))
    if "accepted" in statuses:
        review_status = "accepted"
    elif "manually_corrected" in statuses:
        review_status = "manually_corrected"
    elif "excluded" in statuses:
        review_status = "excluded"
    elif "needs_manual_correction" in statuses:
        review_status = "needs_manual_correction"
    elif "difficult" in statuses:
        review_status = "difficult"
    elif "outdated" in statuses:
        review_status = "outdated"
    elif "pending_review" in statuses:
        review_status = "pending_review"
    elif "model_predicted" in statuses:
        review_status = "model_predicted"
    elif "auto" in statuses:
        review_status = "auto"
    else:
        review_status = "saved"
    return {
        "source": ", ".join(created_by) or "saved mask records",
        "tube_body_status": status("tube_body"),
        "hydrogel_status": status("hydrogel"),
        "valid_liquid_status": status("valid_liquid"),
        "review_status": review_status,
        "has_required_masks": "tube_body" in by_type and "hydrogel" in by_type,
    }


def mask_readiness_for_sample_ids(sample_ids: list[str]) -> dict:
    sample_ids = [str(sample_id) for sample_id in sample_ids if str(sample_id).strip()]
    sample_set = set(sample_ids)
    # Review note: these loaders are cached by DB mtime; keep this function table-based so Predict can call it
    # several times without opening SQLite for every widget rerun.
    mask_records = load_mask_records(DB_PATH)
    mask_features = load_mask_features(DB_PATH)
    mask_scores = load_mask_scores(DB_PATH)

    samples_with_required_masks = set()
    reviewed_samples = set()
    if not mask_records.empty and {"sample_id", "mask_type"}.issubset(mask_records.columns):
        records = mask_records[mask_records["sample_id"].astype(str).isin(sample_set)].copy()
        for sample_id, group in records.groupby(records["sample_id"].astype(str)):
            mask_types = set(group["mask_type"].fillna("").astype(str))
            if {"tube_body", "hydrogel"}.issubset(mask_types):
                samples_with_required_masks.add(sample_id)
            statuses = set(group.get("mask_status", pd.Series(dtype=str)).fillna("").astype(str))
            statuses |= set(group.get("annotation_status", pd.Series(dtype=str)).fillna("").astype(str))
            if statuses & {"accepted", "manually_corrected"}:
                reviewed_samples.add(sample_id)

    feature_samples = set()
    if not mask_features.empty and "sample_id" in mask_features.columns:
        features = mask_features[mask_features["sample_id"].astype(str).isin(sample_set)].copy()
        if "feature_status" not in features.columns:
            features["feature_status"] = "computed"
        feature_samples = set(
            features.loc[
                features["feature_status"].fillna("computed").astype(str).eq("computed"),
                "sample_id",
            ].astype(str)
        )

    score_samples = set()
    if not mask_scores.empty and "sample_id" in mask_scores.columns:
        scores = mask_scores[mask_scores["sample_id"].astype(str).isin(sample_set)].copy()
        if "score_status" not in scores.columns:
            scores["score_status"] = "computed"
        score_samples = set(
            scores.loc[
                scores["score_status"].fillna("computed").astype(str).eq("computed"),
                "sample_id",
            ].astype(str)
        )

    return {
        "total": len(sample_ids),
        "with_required_masks": len(samples_with_required_masks),
        "reviewed": len(reviewed_samples),
        "with_features": len(feature_samples),
        "with_scores": len(score_samples),
        "missing_masks": sorted(sample_set - samples_with_required_masks),
        "unreviewed": sorted(samples_with_required_masks - reviewed_samples),
        "missing_features": sorted(sample_set - feature_samples),
        "missing_scores": sorted(sample_set - score_samples),
    }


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


def normalize_mask_prediction_mode(model_bundle: dict, prediction_mode: str) -> str:
    if prediction_mode != "threshold_model" or model_bundle.get("workflow_type") != "mask_based":
        return prediction_mode
    for mode in [
        "combined_liquid_release_score_threshold",
        "hydrogel_referenced_release_score_threshold",
        "liquid_only_composite_score_threshold",
        "mask_based_release_threshold",
    ]:
        if mode in model_bundle:
            return mode
    return prediction_mode


def prediction_uses_mask_pipeline(model_bundle: dict, prediction_mode: str) -> bool:
    prediction_mode = normalize_mask_prediction_mode(model_bundle, prediction_mode)
    if prediction_mode in MASK_PREDICTION_MODES:
        return True
    threshold_info = model_bundle.get(prediction_mode, model_bundle.get("threshold_model", {}))
    score_column = str(threshold_info.get("score_column", ""))
    if score_column in MASK_PIPELINE_COLUMNS or score_column.endswith("_mask_norm"):
        return True
    feature_columns = {str(column) for column in model_bundle.get("feature_columns", [])}
    if feature_columns & MASK_PIPELINE_COLUMNS or any(column.endswith("_mask_norm") for column in feature_columns):
        return prediction_mode in {"logistic_regression", "random_forest", "svm"}
    return model_bundle.get("workflow_type") == "mask_based" and prediction_mode in {"logistic_regression", "random_forest", "svm"}


def render_tube_roi_override_editor(row: pd.Series | dict, base_template: dict | None = None) -> None:
    data = row.to_dict() if isinstance(row, pd.Series) else row
    crop_path = str(data.get("crop_image_path", ""))
    if not is_existing_path(crop_path):
        st.warning("Crop image is missing, so this tube ROI cannot be edited yet.")
        return

    date_value = str(data.get("date", ""))
    group_id = normalize_group_id(data.get("group_id", ""))
    set_id = str(data.get("set_id", ""))
    strip_id = str(data.get("strip_id", ""))
    strip_uid = str(data.get("strip_uid", "") or "").strip() or strip_uid_for(date_value, group_id, set_id, strip_id)
    position = int(data.get("tube_position", 0))
    sample_id = str(
        data.get(
            "sample_id",
            sample_id_for(date_value, set_id, strip_id, position, group_id=group_id, strip_uid=strip_uid),
        )
    )

    overrides = load_tube_roi_overrides()
    template = _template_for_editor(
        overrides,
        date_value,
        set_id,
        strip_id,
        crop_path,
        tube_position=position,
        group_id=group_id,
        strip_uid=strip_uid,
    )
    if base_template and not has_required_rois(template):
        inherited = dict(base_template)
        inherited.update({key: value for key, value in template.items() if str(value).strip()})
        template = inherited
        template["roi_template_id"] = roi_template_id_for_tube(date_value, set_id, strip_id, position, group_id=group_id, strip_uid=strip_uid)
        template["strip_uid"] = strip_uid
        template["group_id"] = group_id
        template["tube_position"] = position
        template["scope"] = "tube"
        template["source_crop_image_path"] = crop_path

    st.markdown("**Tube ROI override editor**")
    roi_choice = st.radio(
        "ROI to draw for this tube",
        ["Liquid ROI", "Pellet ROI", "Tube body mask"],
        horizontal=True,
        key=f"annotation_override_choice_{sample_id}",
    )
    if roi_choice == "Tube body mask":
        updated_template, saved = _tube_body_mask_editor(
            crop_path,
            template,
            key=f"annotation_tube_mask_{sample_id}",
            title="Tube-specific tube body polygon mask",
        )
    else:
        updated_template, saved = _roi_editor_canvas(
            crop_path,
            roi_choice,
            template,
            key=f"annotation_override_canvas_{sample_id}_{roi_choice}",
        )
    if saved:
        updated_template["date"] = date_value
        updated_template["strip_uid"] = strip_uid
        updated_template["group_id"] = group_id
        updated_template["set_id"] = set_id
        updated_template["strip_id"] = strip_id
        updated_template["tube_position"] = position
        updated_template["scope"] = "tube"
        updated_template["source_crop_image_path"] = crop_path
        overrides = upsert_template(overrides, updated_template)
        save_roi_templates(overrides, TUBE_ROI_OVERRIDE_PATH)
        sync_roi_templates_to_db(overrides, overrides=True)
        update_manifest_roi_template_ids(
            date_value,
            set_id,
            strip_id,
            updated_template["roi_template_id"],
            tube_position=position,
            strip_uid=strip_uid,
        )
        if has_required_rois(updated_template):
            save_roi_overlay_for_template(crop_path, updated_template, roi_overlay_path_for_sample(sample_id))
        st.success(f"Saved tube ROI override for pos{position:02d}.")


def page_tube_annotation() -> None:
    page_header("Annotate")
    selected = select_registered_strip()
    if not selected:
        return
    date_value = selected["date"]
    group_id = selected["group_id"]
    set_id = selected["set_id"]
    strip_id = selected["strip_id"]
    strip_uid = selected["strip_uid"]
    crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
    if crop_rows.empty or not crop_rows["crop_image_path"].map(is_existing_path).any():
        st.info("Save tube crops on Crop Review before annotating.")
        return

    save_initial_manifest_from_crops(crop_rows)
    manifest = load_manifest(MANIFEST_PATH)
    strip_rows = manifest_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
    mask_records = load_mask_records(DB_PATH)
    rows_to_save = []

    for _, row in strip_rows.iterrows():
        position = int(row["tube_position"])
        sample_id = str(row["sample_id"])
        template, roi_source = roi_template_source_for_row(row)
        crop_path = str(row.get("crop_image_path", ""))
        legacy_overlay_path = roi_overlay_path_for_sample(sample_id)
        legacy_overlay_available = False
        if is_existing_path(crop_path) and has_required_rois(template):
            try:
                save_roi_overlay_for_template(crop_path, template, legacy_overlay_path)
                legacy_overlay_available = True
            except Exception as exc:
                st.warning(f"Could not render legacy ROI overlay for {sample_id}: {exc}")
        mask_summary = mask_record_summary(mask_records, sample_id)
        mask_overlay_path = mask_overlay_path_for_sample(sample_id)
        analysis_crop_path = analysis_crop_path_for_sample(sample_id)
        mask_overlay_available = mask_overlay_path.exists()
        analysis_crop_available = analysis_crop_path.exists()

        with st.expander(f"Tube position: pos{position:02d} | {sample_id}", expanded=position == 1):
            col_img, col_meta = st.columns([1.15, 1.85])
            with col_img:
                st.caption(f"Mask source = {mask_summary['source']}")
                st.caption(f"Mask review = {mask_summary['review_status']}")
                st.caption(
                    f"Tube body = {mask_summary['tube_body_status']}; "
                    f"Hydrogel = {mask_summary['hydrogel_status']}; "
                    f"Valid liquid = {mask_summary['valid_liquid_status']}"
                )
                if is_existing_path(crop_path):
                    crop_tab, analysis_tab, mask_tab = st.tabs(["Crop", "Analysis crop", "Mask overlay"])
                    with crop_tab:
                        st.image(crop_path, caption=f"pos{position:02d} crop", use_container_width=True)
                    with analysis_tab:
                        if analysis_crop_available:
                            st.image(str(analysis_crop_path), caption="256 x 512 analysis crop used for masking", use_container_width=True)
                        else:
                            st.info("No analysis crop found yet. Run Masking for this tube.")
                    with mask_tab:
                        if mask_overlay_available:
                            st.image(str(mask_overlay_path), caption="Tube body, hydrogel/pellet, hydrogel exclusion, and valid liquid", use_container_width=True)
                        else:
                            st.warning("Mask overlay is missing. Run Masking, then Review this tube.")
                else:
                    st.warning("Cropped tube image is missing.")

                if not mask_summary["has_required_masks"] or not mask_overlay_available:
                    st.warning("Mask is not defined for this strip/tube. Mask-based feature extraction may be invalid.")
                    if st.button("Open Masking", key=f"open_masking_{sample_id}"):
                        st.session_state["advanced_mask_review_sample"] = sample_id
                        go_to_page("Masking")
                        st.rerun()
                elif mask_summary["review_status"] in {"pending_review", "auto", "model_predicted"}:
                    st.info("Mask exists but has not been accepted yet. Open Review if it needs confirmation.")
                    if st.button("Open Review", key=f"open_review_{sample_id}"):
                        st.session_state["advanced_mask_review_sample"] = sample_id
                        go_to_page("Review")
                        st.rerun()

                with st.expander("Legacy Manual ROI fallback", expanded=False):
                    st.caption(f"Legacy ROI source = {roi_source}")
                    st.caption(
                        "Legacy tube body mask = defined"
                        if template_to_tube_body_mask_spec(template) is not None
                        else "Legacy tube body mask = missing; rectangular ROI fallback"
                    )
                    if legacy_overlay_available:
                        st.image(str(legacy_overlay_path), caption="Legacy rectangular ROI overlay", use_container_width=True)
                    else:
                        st.caption("No legacy rectangular ROI overlay is available.")
                    edit_key = f"edit_roi_{sample_id}"
                    if st.button("Edit legacy ROI for this tube", key=f"{edit_key}_button"):
                        st.session_state[edit_key] = True
            with col_meta:
                st.markdown(f"**Tube position:** pos{position:02d}")
                sample_name = st.text_input("Sample name", value=str(row.get("sample_name", "") or ""), key=f"{sample_id}_name")
                role = st.selectbox(
                    "Role",
                    ROLES,
                    index=ROLES.index(row["role"]) if row.get("role") in ROLES else ROLES.index("Clinical Sample"),
                    key=f"{sample_id}_role",
                )
                if role in {"Standard / Calibration", "Strong Positive Control"}:
                    concentration_m = st.text_input(
                        "Concentration (M)",
                        value=str(row.get("concentration_M", "") or ""),
                        key=f"{sample_id}_conc_m",
                    )
                else:
                    concentration_m = ""
                concentration_label = concentration_label_for_role(role, concentration_m)
                st.text_input(
                    "Concentration label",
                    value=concentration_label,
                    disabled=True,
                    key=f"{sample_id}_conc_label",
                )
                if role == "Clinical Sample":
                    existing_target = str(row.get("target_label", "") or "").strip()
                    target_label = existing_target if existing_target in {"0", "0.0", "1", "1.0"} else ""
                else:
                    target_label = target_label_for_role(role)
                st.text_input(
                    "Target label",
                    value=target_label,
                    disabled=True,
                    key=f"{sample_id}_target_label",
                )
                if role == "Standard / Calibration" and not str(concentration_m).strip():
                    st.warning("Standard / Calibration samples require concentration_M.")
                if role == "Strong Positive Control" and not str(concentration_m).strip():
                    st.caption("Concentration is optional for Strong Positive Control, but recommended.")
                qc_status = st.selectbox(
                    "QC status",
                    QC_OPTIONS,
                    index=QC_OPTIONS.index(row.get("qc_status", "ok"))
                    if row.get("qc_status", "ok") in QC_OPTIONS
                    else 0,
                    key=f"{sample_id}_qc",
                )
                notes = st.text_area("Notes", value=str(row.get("notes", "") or ""), key=f"{sample_id}_notes")
                if qc_status == "exclude":
                    st.warning("This tube will be excluded from scoring, training, and plotting.")

            if st.session_state.get(f"edit_roi_{sample_id}", False):
                render_tube_roi_override_editor(row, template)

        updated = row.to_dict()
        updated.update(
            {
                "role": role,
                "sample_name": sample_name,
                "concentration_label": concentration_label,
                "concentration_M": concentration_m,
                "target_label": target_label,
                "qc_status": qc_status,
                "notes": notes,
            }
        )
        rows_to_save.append(updated)

    if rows_to_save:
        save_manifest(upsert_rows(manifest, rows_to_save), MANIFEST_PATH)
        st.success(f"Autosaved annotations to {MANIFEST_PATH}")
        with st.expander("Manifest preview"):
            st.dataframe(manifest_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid), use_container_width=True)


def page_feature_extraction() -> None:
    page_header("Legacy Manual ROI Feature Extraction")
    manifest = load_manifest(MANIFEST_PATH)
    if manifest.empty:
        st.info("No manifest rows found yet.")
        return

    st.write("Extract interpretable dye-release features from saved Liquid/Pellet ROIs and generate ROI QC overlays.")
    strip_options = strip_options_from_frame(manifest)
    selected_strips = strip_checkbox_selector("Select strips for feature extraction/scoring", strip_options, "feature_strip_select")
    selected_manifest = filter_by_strip_uids(manifest, selected_strips) if selected_strips else manifest.iloc[0:0].copy()
    st.caption(f"Selected {len(selected_strips)} strip(s), {len(selected_manifest)} tube row(s).")
    missing_rois = missing_roi_template_rows(selected_manifest)
    if not missing_rois.empty:
        st.warning(
            f"{len(missing_rois)} non-excluded tube(s) are missing required Liquid/Pellet ROI templates. "
            "Save the strip ROI template on ROI Editor before extracting features."
        )
    missing_masks = missing_tube_body_mask_rows(selected_manifest)
    if not missing_masks.empty:
        st.warning(
            f"{len(missing_masks)} non-excluded tube(s) do not have a tube body mask. "
            "Feature extraction will fall back to rectangular ROI behavior for those tubes."
        )
    if st.button("Run feature extraction and score calculation", type="primary", disabled=not selected_strips):
        if not missing_rois.empty:
            st.error("Feature extraction stopped because required ROIs are missing.")
            return
        features = extract_features_from_manifest(
            selected_manifest,
            None,
            ROI_QC_DIR,
            ROI_TEMPLATE_PATH,
            TUBE_ROI_OVERRIDE_PATH,
        )
        all_features = _save_selected_features(features, selected_strips)
        scores, _ = _save_selected_scores(all_features, selected_strips)
        sync_features_to_db(features)

        if not features.empty:
            updated_manifest = manifest.copy()
            qc_map = features.set_index("sample_id")["qc_status"].to_dict()
            updated_manifest["qc_status"] = updated_manifest.apply(
                lambda r: qc_map.get(r["sample_id"], r.get("qc_status", "")),
                axis=1,
            )
            save_manifest(updated_manifest, MANIFEST_PATH)

        st.success(f"Saved {len(features)} feature rows and {len(scores)} score rows for selected strip(s).")

    if FEATURE_CSV.exists():
        features = pd.read_csv(FEATURE_CSV)
        st.subheader("Image Features")
        st.dataframe(features, use_container_width=True)
        overlay_paths = [p for p in features.get("roi_overlay_path", []) if is_existing_path(p)]
        if overlay_paths:
            selected_overlay = st.selectbox("ROI QC overlay", overlay_paths, format_func=lambda p: Path(p).stem)
            st.image(selected_overlay, use_container_width=True)


def load_scoring_table() -> pd.DataFrame:
    if not SCORE_CSV.exists():
        return pd.DataFrame()
    scores = pd.read_csv(SCORE_CSV)
    if FEATURE_CSV.exists():
        features = pd.read_csv(FEATURE_CSV)
        keep = [
            column
            for column in [
                "sample_id",
                "strip_uid",
                "date",
                "group_id",
                "set_id",
                "strip_id",
                "blue_release_score",
                "bottom_retention_score",
            ]
            if column in features.columns
        ]
        if keep:
            feature_subset = features[keep].copy()
            duplicate_columns = [column for column in feature_subset.columns if column != "sample_id" and column in scores.columns]
            feature_subset = feature_subset.drop(columns=duplicate_columns)
            scores = scores.merge(feature_subset, on="sample_id", how="left")
    if "blue_release_score" not in scores.columns and "raw_score" in scores.columns:
        scores["blue_release_score"] = scores["raw_score"]
    if "bottom_retention_score" not in scores.columns and "secondary_raw_score" in scores.columns:
        scores["bottom_retention_score"] = scores["secondary_raw_score"]
    if "role" in scores.columns:
        scores = scores[scores["role"] != "Exclude"].copy()
    if "qc_status" in scores.columns:
        scores = scores[scores["qc_status"].fillna("").astype(str).str.lower() != "exclude"].copy()
    return scores


def default_score_metric(scores: pd.DataFrame) -> str:
    for candidate in ["normalized_score", "ntc_normalized_score", "blue_release_score"]:
        if candidate in scores.columns:
            return candidate
    return "raw_score" if "raw_score" in scores.columns else scores.columns[-1]


def filter_scoring_table(scores: pd.DataFrame, filter_mode: str) -> pd.DataFrame:
    if scores.empty:
        return scores
    if "role" in scores.columns:
        scores = scores[scores["role"] != "Exclude"].copy()
    if "qc_status" in scores.columns:
        scores = scores[scores["qc_status"].fillna("").astype(str).str.lower() != "exclude"].copy()
    if filter_mode == "calibration only":
        return scores[scores["role"].isin(["NTC", "Standard / Calibration", "Strong Positive Control"])].copy()
    if filter_mode == "clinical only":
        return scores[scores["role"] == "Clinical Sample"].copy()
    return scores.copy()


def _score_selection_summary(features: pd.DataFrame, selected_strips: list[str]) -> pd.DataFrame:
    if features.empty:
        return pd.DataFrame()
    rows = filter_by_strip_uids(features, selected_strips)
    if "role" in rows.columns:
        rows = rows[rows["role"] != "Exclude"].copy()
    if "qc_status" in rows.columns:
        rows = rows[rows["qc_status"].fillna("").astype(str).str.lower() != "exclude"].copy()
    return rows


def _selected_score_counts(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return {"tubes": 0, "ntc": 0, "target_calibration": 0, "clinical": 0}
    target_label = pd.to_numeric(rows.get("target_label", pd.Series(index=rows.index)), errors="coerce")
    role = rows.get("role", pd.Series("", index=rows.index)).fillna("").astype(str)
    return {
        "tubes": int(len(rows)),
        "ntc": int((role == "NTC").sum()),
        "target_calibration": int((role.isin(["Standard / Calibration", "Strong Positive Control"]) & (target_label == 1)).sum()),
        "clinical": int((role == "Clinical Sample").sum()),
    }


def _clear_scores_for_sample_ids(sample_ids: list[str]) -> None:
    if not sample_ids:
        return
    with get_connection(DB_PATH) as conn:
        for start in range(0, len(sample_ids), 500):
            chunk = sample_ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            conn.execute(f"DELETE FROM image_scores WHERE sample_id IN ({placeholders})", chunk)


def _save_selected_scores(features: pd.DataFrame, selected_strips: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_scores = compute_image_scores(features, selected_strip_ids=selected_strips)
    selected = {str(strip) for strip in selected_strips}
    existing = pd.read_csv(SCORE_CSV) if SCORE_CSV.exists() else pd.DataFrame()
    if not existing.empty:
        if "strip_uid" in existing.columns:
            existing = existing[~existing["strip_uid"].astype(str).isin(selected)].copy()
        else:
            existing = filter_by_strip_uids(existing, [uid for uid in strip_options_from_frame(existing)["strip_uid"].tolist() if uid not in selected])
    combined = pd.concat([existing, selected_scores], ignore_index=True) if not existing.empty else selected_scores.copy()
    if combined.empty and len(combined.columns) == 0:
        combined = pd.DataFrame(columns=["sample_id", "strip_id"])
    SCORE_CSV.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(SCORE_CSV, index=False)

    selected_sample_ids = selected_scores.get("sample_id", pd.Series(dtype=str)).dropna().astype(str).tolist()
    source_sample_ids = (
        filter_by_strip_uids(features, selected_strips)["sample_id"].dropna().astype(str).tolist()
        if "sample_id" in features.columns
        else selected_sample_ids
    )
    _clear_scores_for_sample_ids(source_sample_ids)
    sync_scores_to_db(selected_scores)
    return selected_scores, combined


def page_scoring(
    title: str = "Legacy Scoring",
    caption: str = "Review target on/off scoring and concentration response plots from rectangular manual ROI features.",
) -> None:
    page_header(title, caption)
    if not FEATURE_CSV.exists():
        st.info("Run Feature Extraction first to create image features.")
        return
    features = pd.read_csv(FEATURE_CSV)
    if features.empty:
        st.info("No scored feature rows are available yet.")
        return

    strip_options = strip_options_from_frame(features)
    selected_strips = strip_checkbox_selector("Select strips to score", strip_options, "scoring_strip_select")
    selected_feature_rows = _score_selection_summary(features, selected_strips)
    counts = _selected_score_counts(selected_feature_rows)
    stat_cols = st.columns(5)
    stat_cols[0].metric("Selected strips", len(selected_strips))
    stat_cols[1].metric("Tubes included", counts["tubes"])
    stat_cols[2].metric("NTC tubes", counts["ntc"])
    stat_cols[3].metric("Target calibration", counts["target_calibration"])
    stat_cols[4].metric("Clinical samples", counts["clinical"])

    if selected_strips:
        group_key = "strip_uid" if "strip_uid" in selected_feature_rows.columns else "strip_id"
        for strip, strip_rows in selected_feature_rows.groupby(group_key, dropna=False):
            label_rows = strip_options[strip_options["strip_uid"].astype(str) == str(strip)]
            strip_label = label_rows["label"].iloc[0] if not label_rows.empty else str(strip)
            roles = strip_rows.get("role", pd.Series("", index=strip_rows.index)).fillna("").astype(str)
            if not (roles == "NTC").any():
                st.warning(f"Selected strip `{strip_label}` has no NTC. NTC-normalized score cannot be calculated reliably.")
            if not (roles == "Strong Positive Control").any():
                st.caption(f"Selected strip `{strip_label}` has no Strong Positive Control. The app will use NTC-delta scoring for that strip.")

    button_cols = st.columns(3)
    if button_cols[0].button("Score selected strips", type="primary", disabled=not selected_strips):
        selected_scores, _ = _save_selected_scores(features, selected_strips)
        st.success(f"Saved/updated {len(selected_scores)} score rows for {len(selected_strips)} selected strip(s).")
    if button_cols[1].button("Score all strips"):
        scores_all = compute_image_scores(features, SCORE_CSV)
        sync_scores_to_db(scores_all)
        st.success(f"Saved {len(scores_all)} score rows for all strips.")
    if button_cols[2].button("Clear previous scores for selected strips and recalculate", disabled=not selected_strips):
        selected_scores, _ = _save_selected_scores(features, selected_strips)
        st.success(f"Cleared and recalculated {len(selected_scores)} score rows for selected strip(s).")

    scores = load_scoring_table()
    if scores.empty:
        st.info("No image scores exist yet. Use the scoring buttons above.")
        return
    if selected_strips:
        scores = filter_by_strip_uids(scores, selected_strips)

    score_options = [
        option
        for option in ["blue_release_score", "bottom_retention_score", "ntc_normalized_score", "normalized_score"]
        if option in scores.columns
    ]
    default_metric = default_score_metric(scores)
    metric = st.selectbox(
        "Score metric",
        score_options,
        index=score_options.index(default_metric) if default_metric in score_options else 0,
    )
    filter_mode = st.radio("Data filter", ["all", "calibration only", "clinical only"], horizontal=True)
    filtered = filter_scoring_table(scores, filter_mode)
    st.dataframe(filtered, use_container_width=True)

    if SCORE_CSV.exists():
        target_tab, concentration_tab = st.tabs(["Target On/Off scoring", "Score by concentration"])
        with target_tab:
            st.write("Compare no-target controls against target-containing labeled rows using `target_label`.")
            target_plot = plot_target_onoff_score(
                filtered,
                PLOT_DIR / "target_onoff_score.png",
                score_col=metric,
            )
            distribution_plot = plot_target_onoff_score_distribution(
                filtered,
                PLOT_DIR / "target_onoff_score_distribution.png",
                score_col=metric,
            )
            roc_plot = plot_target_onoff_roc(
                filtered,
                PLOT_DIR / "target_onoff_roc.png",
                score_col=metric,
            )
            cols = st.columns(2)
            if target_plot:
                cols[0].image(target_plot, caption="NTC vs Target", use_container_width=True)
            else:
                cols[0].info("No target on/off plot available for the current filter.")
            if distribution_plot:
                cols[1].image(distribution_plot, caption="Score distribution", use_container_width=True)
            else:
                cols[1].info("No distribution plot available for the current filter.")
            if roc_plot:
                st.image(roc_plot, caption="Optional ROC curve", use_container_width=False)
            else:
                st.caption("ROC curve appears when both classes have enough samples.")

        with concentration_tab:
            st.write("Group calibration rows by auto-generated concentration labels. NTC is included only as the No target categorical group.")
            score_plot = plot_score_by_concentration(
                filtered,
                PLOT_DIR / "score_by_concentration.png",
                score_col=metric,
            )
            concentration_plot = plot_score_vs_log_concentration(
                filtered,
                PLOT_DIR / "score_vs_log_concentration.png",
                score_col=metric,
            )
            cols = st.columns(2)
            if score_plot:
                cols[0].image(score_plot, caption="Score by concentration", use_container_width=True)
            else:
                cols[0].info("No categorical concentration plot available for the current filter.")
            if concentration_plot:
                cols[1].image(concentration_plot, caption="Score vs log concentration", use_container_width=True)
            else:
                cols[1].info("No log concentration plot available for the current filter.")


def _mask_record_path(mask_row: pd.Series | dict) -> Path | None:
    data = mask_row.to_dict() if isinstance(mask_row, pd.Series) else mask_row
    value = str(data.get("mask_path", "") or "").strip()
    if not value or value.lower() == "nan":
        return None
    path = Path(value)
    return path if path.is_absolute() else PROJECT_DATA / path


def _mask_record_lookup(mask_records: pd.DataFrame) -> dict[tuple[str, str], dict]:
    if mask_records.empty:
        return {}
    return {
        (str(row["sample_id"]), str(row["mask_type"])): row.to_dict()
        for _, row in mask_records.iterrows()
    }


def sample_has_protected_masks(mask_records: pd.DataFrame, sample_id: str) -> bool:
    rows = mask_records_for_sample(mask_records, sample_id)
    if rows.empty:
        return False
    protected = {"accepted", "manually_corrected"}
    statuses = set(rows.get("mask_status", pd.Series(dtype=str)).fillna("").astype(str))
    annotations = set(rows.get("annotation_status", pd.Series(dtype=str)).fillna("").astype(str))
    return bool((statuses | annotations) & protected)


def archive_mask_files_for_sample(sample_id: str, reason: str = "before_overwrite") -> int:
    mask_records = load_mask_records(DB_PATH)
    rows = mask_records_for_sample(mask_records, sample_id)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    archive_dir = MASK_ARCHIVE_DIR / str(sample_id) / timestamp

    def display_path(path: Path) -> str:
        try:
            return path.resolve().relative_to(PROJECT_DATA.resolve()).as_posix()
        except (OSError, ValueError):
            return str(path)

    files_to_archive: list[tuple[Path, dict]] = []
    for _, row in rows.iterrows():
        path = _mask_record_path(row)
        if path is None or not path.exists():
            continue
        files_to_archive.append(
            (
                path,
                {
                    "mask_type": str(row.get("mask_type", "")),
                    "mask_status": str(row.get("mask_status", "")),
                    "annotation_status": str(row.get("annotation_status", "")),
                },
            )
        )
    for extra_path in [mask_overlay_path_for_sample(sample_id), analysis_crop_path_for_sample(sample_id)]:
        if extra_path.exists():
            files_to_archive.append((extra_path, {"mask_type": "preview", "mask_status": "saved", "annotation_status": ""}))
    if not files_to_archive:
        return 0

    archive_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for path, metadata in files_to_archive:
        target = archive_dir / path.name
        shutil.copy2(path, target)
        manifest_rows.append(
            {
                **metadata,
                "source_path": display_path(path),
                "archive_path": display_path(target),
            }
        )
    (archive_dir / "archive_manifest.json").write_text(
        json.dumps(
            {
                "sample_id": sample_id,
                "reason": reason,
                "archived_at": datetime.now().isoformat(timespec="seconds"),
                "records": manifest_rows,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return len(manifest_rows)


def _project_relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_DATA.resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def _project_path_from_stored(value: str) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_DATA / path


def save_mask_snapshot_for_samples(sample_ids: list[str], snapshot_name: str) -> dict:
    sample_ids = [str(sample_id) for sample_id in sample_ids if str(sample_id).strip()]
    if not sample_ids:
        return {"snapshot_id": "", "copied_files": 0, "sample_count": 0}
    mask_records = load_mask_records(DB_PATH)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    snapshot_token = clean_token(snapshot_name, "mask_snapshot")
    snapshot_id = f"{timestamp}_{snapshot_token}"
    snapshot_dir = MASK_ARCHIVE_DIR / "snapshots" / snapshot_id
    manifest_rows = []
    for sample_id in sample_ids:
        rows = mask_records_for_sample(mask_records, sample_id)
        for _, row in rows.iterrows():
            source_path = _mask_record_path(row)
            if source_path is None or not source_path.exists():
                continue
            target_path = snapshot_dir / sample_id / source_path.name
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target_path)
            manifest_rows.append(
                {
                    "file_kind": "mask",
                    "sample_id": sample_id,
                    "strip_uid": str(row.get("strip_uid", "")),
                    "mask_type": str(row.get("mask_type", "")),
                    "mask_status": str(row.get("mask_status", "")),
                    "annotation_status": str(row.get("annotation_status", "")),
                    "created_by": str(row.get("created_by", "")),
                    "model_version": str(row.get("model_version", "")),
                    "source_path": _project_relative_path(source_path),
                    "archive_path": _project_relative_path(target_path),
                }
            )
        for extra_path, file_kind in [
            (mask_overlay_path_for_sample(sample_id), "mask_overlay"),
            (analysis_crop_path_for_sample(sample_id), "analysis_crop"),
        ]:
            if not extra_path.exists():
                continue
            target_path = snapshot_dir / sample_id / extra_path.name
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(extra_path, target_path)
            manifest_rows.append(
                {
                    "file_kind": file_kind,
                    "sample_id": sample_id,
                    "strip_uid": "",
                    "mask_type": "",
                    "mask_status": "saved",
                    "annotation_status": "",
                    "created_by": "",
                    "model_version": "",
                    "source_path": _project_relative_path(extra_path),
                    "archive_path": _project_relative_path(target_path),
                }
            )
    if not manifest_rows:
        return {"snapshot_id": "", "copied_files": 0, "sample_count": 0}

    manifest = {
        "snapshot_id": snapshot_id,
        "snapshot_name": snapshot_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "sample_ids": sample_ids,
        "records": manifest_rows,
    }
    (snapshot_dir / "snapshot_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {
        "snapshot_id": snapshot_id,
        "copied_files": len(manifest_rows),
        "sample_count": len(set(row["sample_id"] for row in manifest_rows)),
    }


def list_mask_snapshots() -> pd.DataFrame:
    rows = []
    snapshot_root = MASK_ARCHIVE_DIR / "snapshots"
    if not snapshot_root.exists():
        return pd.DataFrame()
    for manifest_path in snapshot_root.glob("*/snapshot_manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        records = manifest.get("records", [])
        sample_ids = manifest.get("sample_ids", [])
        rows.append(
            {
                "snapshot_id": str(manifest.get("snapshot_id", manifest_path.parent.name)),
                "snapshot_name": str(manifest.get("snapshot_name", "")),
                "created_at": str(manifest.get("created_at", "")),
                "sample_count": len(set(str(sample_id) for sample_id in sample_ids)),
                "file_count": len(records),
                "manifest_path": str(manifest_path),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("created_at", ascending=False).reset_index(drop=True)


def restore_mask_snapshot(snapshot_id: str, sample_ids: list[str] | None = None) -> dict:
    manifest_path = MASK_ARCHIVE_DIR / "snapshots" / str(snapshot_id) / "snapshot_manifest.json"
    if not manifest_path.exists():
        return {"restored_files": 0, "updated_mask_records": 0, "sample_count": 0}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = None if sample_ids is None else {str(sample_id) for sample_id in sample_ids if str(sample_id).strip()}
    restored_files = 0
    updated_records = 0
    affected_samples = set()
    for record in manifest.get("records", []):
        sample_id = str(record.get("sample_id", ""))
        if selected is not None and sample_id not in selected:
            continue
        archive_path = _project_path_from_stored(str(record.get("archive_path", "")))
        source_path = _project_path_from_stored(str(record.get("source_path", "")))
        if not archive_path.exists():
            continue
        source_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(archive_path, source_path)
        restored_files += 1
        affected_samples.add(sample_id)
        if record.get("file_kind") == "mask":
            db_save_mask_record(
                DB_PATH,
                sample_id=sample_id,
                strip_uid=str(record.get("strip_uid", "")),
                mask_type=str(record.get("mask_type", "")),
                mask_path=source_path,
                mask_status=str(record.get("mask_status", "saved") or "saved"),
                annotation_status=str(record.get("annotation_status", "")),
                created_by=str(record.get("created_by", "")),
                model_version=str(record.get("model_version", "")),
                project_root=PROJECT_DATA,
            )
            updated_records += 1
    if affected_samples:
        with get_connection(DB_PATH) as conn:
            for sample_id in affected_samples:
                conn.execute("UPDATE mask_features SET feature_status = 'outdated' WHERE sample_id = ?", (sample_id,))
                conn.execute("UPDATE mask_scores SET score_status = 'outdated' WHERE sample_id = ?", (sample_id,))
    return {
        "restored_files": restored_files,
        "updated_mask_records": updated_records,
        "sample_count": len(affected_samples),
    }


def _advanced_selection_table(
    manifest_rows: pd.DataFrame,
    mask_records: pd.DataFrame,
    mask_features: pd.DataFrame | None = None,
    mask_scores: pd.DataFrame | None = None,
) -> pd.DataFrame:
    lookup = _mask_record_lookup(mask_records)
    feature_status_by_sample = {}
    if mask_features is not None and not mask_features.empty:
        for _, row in mask_features.iterrows():
            feature_status_by_sample[str(row["sample_id"])] = str(row.get("feature_status", "computed") or "computed")
    score_status_by_sample = {}
    if mask_scores is not None and not mask_scores.empty:
        for _, row in mask_scores.iterrows():
            score_status_by_sample[str(row["sample_id"])] = str(row.get("score_status", "computed") or "computed")
    rows = []
    for _, row in manifest_rows.iterrows():
        sample_id = str(row.get("sample_id", ""))
        hydrogel = lookup.get((sample_id, "hydrogel"), {})
        tube_body = lookup.get((sample_id, "tube_body"), {})
        rows.append(
            {
                "use": True,
                "sample_id": sample_id,
                "strip_uid": str(row.get("strip_uid", "")),
                "tube_position": int(row.get("tube_position", 0)),
                "role": row.get("role", ""),
                "qc_status": row.get("qc_status", ""),
                "tube_body_status": tube_body.get("mask_status", "missing"),
                "hydrogel_status": hydrogel.get("mask_status", "missing"),
                "feature_status": feature_status_by_sample.get(sample_id, "missing"),
                "score_status": score_status_by_sample.get(sample_id, "missing"),
            }
        )
    return pd.DataFrame(rows)


def _save_mask_output_records(sample_row: pd.Series | dict, outputs: dict, status: str = "auto") -> None:
    data = sample_row.to_dict() if isinstance(sample_row, pd.Series) else sample_row
    sample_id = str(data.get("sample_id", ""))
    strip_uid = str(data.get("strip_uid", ""))
    analysis_crop = outputs.get("analysis_crop_path")
    if analysis_crop:
        try:
            analysis_crop_value = Path(analysis_crop).resolve().relative_to(PROJECT_DATA.resolve()).as_posix()
        except (OSError, ValueError):
            analysis_crop_value = str(analysis_crop)
        with get_connection(DB_PATH) as conn:
            conn.execute("UPDATE tubes SET analysis_crop_path = ? WHERE sample_id = ?", (analysis_crop_value, sample_id))
    for mask_type in ADVANCED_MASK_TYPES:
        path = outputs.get(f"{mask_type}_path")
        if path:
            db_save_mask_record(
                DB_PATH,
                sample_id=sample_id,
                strip_uid=strip_uid,
                mask_type=mask_type,
                mask_path=path,
                mask_status=status,
                annotation_status="pending_review" if status == "auto" else status,
                created_by="segmentation_model" if status == "model_predicted" else "rule_based",
                model_version=str(outputs.get("model_id", "segmentation_model_v1" if status == "model_predicted" else "rule_based_mask_v1")),
                project_root=PROJECT_DATA,
            )
    with get_connection(DB_PATH) as conn:
        conn.execute("UPDATE mask_features SET feature_status = 'outdated' WHERE sample_id = ?", (sample_id,))
        conn.execute("UPDATE mask_scores SET score_status = 'outdated' WHERE sample_id = ?", (sample_id,))


def _update_existing_mask_status(sample_id: str, strip_uid: str, status: str, annotation_status: str) -> int:
    mask_records = load_mask_records(DB_PATH)
    rows = mask_records[mask_records["sample_id"].astype(str) == str(sample_id)] if not mask_records.empty else pd.DataFrame()
    updated = 0
    for _, row in rows.iterrows():
        path = _mask_record_path(row)
        if path is None or not path.exists():
            continue
        db_save_mask_record(
            DB_PATH,
            sample_id=sample_id,
            strip_uid=strip_uid,
            mask_type=str(row.get("mask_type", "")),
            mask_path=path,
            mask_status=status,
            annotation_status=annotation_status,
            created_by=str(row.get("created_by", "")) or "user",
            model_version=str(row.get("model_version", "")),
            project_root=PROJECT_DATA,
        )
        updated += 1
    return updated


def _draw_point_mask_editor(caption: str, image_path: Path, key: str) -> list[dict] | None:
    image = Image.open(image_path).convert("RGB").resize((256, 512))
    st.caption(caption)
    canvas_result = st_canvas(
        fill_color="rgba(255, 90, 90, 0.35)",
        stroke_width=2,
        stroke_color="#ff5050",
        background_image=image,
        update_streamlit=True,
        height=512,
        width=256,
        drawing_mode="circle",
        display_toolbar=True,
        key=key,
    )
    raw_points = mask_points_from_canvas_json(canvas_result.json_data, 256, 512)
    return sort_polygon_points_clockwise(raw_points) if raw_points else None


def _save_corrected_polygon_mask(sample_id: str, strip_uid: str, mask_type: str, points: list[dict]) -> Path:
    from src.mask_analysis import mask_path, polygon_points_to_mask, save_mask_png

    archive_mask_files_for_sample(sample_id, reason=f"before_manual_{mask_type}_correction")
    mask = polygon_points_to_mask((512, 256), points)
    path = save_mask_png(mask, mask_path(PROJECT_DATA, sample_id, mask_type))
    db_save_mask_record(
        DB_PATH,
        sample_id=sample_id,
        strip_uid=strip_uid,
        mask_type=mask_type,
        mask_path=path,
        mask_status="manually_corrected",
        annotation_status="manually_corrected",
        created_by="user",
        model_version="manual_polygon_v1",
        project_root=PROJECT_DATA,
    )
    with get_connection(DB_PATH) as conn:
        conn.execute("UPDATE mask_features SET feature_status = 'outdated' WHERE sample_id = ?", (sample_id,))
        conn.execute("UPDATE mask_scores SET score_status = 'outdated' WHERE sample_id = ?", (sample_id,))
    return path


def _write_mask_feature_score_exports() -> None:
    features = load_mask_features(DB_PATH)
    scores = load_mask_scores(DB_PATH)
    if not features.empty:
        MASK_FEATURE_CSV.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(MASK_FEATURE_CSV, index=False)
    if not scores.empty:
        MASK_SCORE_CSV.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(MASK_SCORE_CSV, index=False)


def _save_mask_scores_from_features(sample_id: str, features: dict) -> None:
    db_save_mask_scores(
        DB_PATH,
        sample_id=sample_id,
        mask_based_release_score=features.get("mask_based_release_score"),
        area_balanced_release_score=features.get("area_balanced_release_score"),
        upper_lower_density_ratio=features.get("upper_lower_density_ratio"),
        hydrogel_area_fraction=features.get("hydrogel_area_fraction"),
        valid_liquid_area_fraction=features.get("valid_liquid_area_fraction"),
        upper_blue_density=features.get("upper_blue_density"),
        lower_blue_density=features.get("lower_blue_density"),
        balanced_upper_blue_density=features.get("balanced_upper_blue_density"),
        balanced_lower_blue_density=features.get("balanced_lower_blue_density"),
        valid_upper_area=features.get("valid_upper_area"),
        valid_lower_area=features.get("valid_lower_area"),
        final_upper_area=features.get("final_upper_area"),
        final_lower_area=features.get("final_lower_area"),
        area_balance_scale=features.get("area_balance_scale"),
        insufficient_area_flag=features.get("insufficient_area_flag"),
        valid_liquid_blue_density=features.get("valid_liquid_blue_density"),
        liquid_B_ratio=features.get("liquid_B_ratio"),
        liquid_blue_area_fraction=features.get("liquid_blue_area_fraction"),
        liquid_deltaE_vs_NTC=features.get("liquid_deltaE_vs_NTC"),
        liquid_blue_p50=features.get("liquid_blue_p50"),
        liquid_blue_p75=features.get("liquid_blue_p75"),
        liquid_blue_p90=features.get("liquid_blue_p90"),
        hydrogel_blue_density=features.get("hydrogel_blue_density"),
        release_retention_ratio=features.get("release_retention_ratio"),
        log_release_retention_ratio=features.get("log_release_retention_ratio"),
        liquid_blue_fraction=features.get("liquid_blue_fraction"),
        area_matched_liquid_blue_density=features.get("area_matched_liquid_blue_density"),
        area_matched_liquid_hydrogel_blue_ratio=features.get("area_matched_liquid_hydrogel_blue_ratio"),
        area_matched_liquid_B_ratio=features.get("area_matched_liquid_B_ratio"),
        hydrogel_B_ratio=features.get("hydrogel_B_ratio"),
        area_matched_liquid_minus_hydrogel_B_ratio=features.get("area_matched_liquid_minus_hydrogel_B_ratio"),
        deltaE_area_matched_liquid_vs_hydrogel=features.get("deltaE_area_matched_liquid_vs_hydrogel"),
        liquid_only_composite_score=features.get("liquid_only_composite_score"),
        hydrogel_referenced_release_score=features.get("hydrogel_referenced_release_score"),
        combined_liquid_release_score=features.get("combined_liquid_release_score"),
        mask_composite_normalization=features.get("mask_composite_normalization", ""),
        qc_flags=json.loads(features.get("mask_qc_flags", "[]")) if isinstance(features.get("mask_qc_flags"), str) else features.get("mask_qc_flags", []),
    )


def _refresh_mask_composites_for_samples(sample_ids: list[str], write_scores: bool = True) -> pd.DataFrame:
    mask_features = load_mask_features(DB_PATH)
    if mask_features.empty or not sample_ids:
        return pd.DataFrame()
    manifest = load_manifest(MANIFEST_PATH)
    rows = mask_features[mask_features["sample_id"].astype(str).isin([str(value) for value in sample_ids])].copy()
    if rows.empty:
        return rows
    metadata_columns = [
        column
        for column in ["sample_id", "strip_uid", "role", "target_label", "sample_name", "tube_position", "qc_status"]
        if column in manifest.columns
    ]
    if metadata_columns:
        stale_metadata_columns = [
            column
            for column in rows.columns
            if column.endswith("_manifest") or (column in metadata_columns and column != "sample_id")
        ]
        if stale_metadata_columns:
            rows = rows.drop(columns=stale_metadata_columns)
        rows = rows.merge(manifest[metadata_columns].drop_duplicates("sample_id"), on="sample_id", how="left")
    rows = apply_mask_composite_scores(rows)
    for _, row in rows.iterrows():
        values = row.drop(labels=[column for column in ["role", "target_label", "sample_name", "tube_position", "qc_status"] if column in row.index]).to_dict()
        db_save_mask_features(DB_PATH, sample_id=str(row["sample_id"]), feature_values=values)
        if write_scores:
            _save_mask_scores_from_features(str(row["sample_id"]), row.to_dict())
    return rows


def compute_mask_features_and_scores_for_rows(
    rows: pd.DataFrame,
    *,
    central_width_fraction: float = 0.50,
    upper_y_range: tuple[float, float] = (0.30, 0.50),
    lower_y_range: tuple[float, float] = (0.55, 0.75),
    hydrogel_dilation_px: int = 8,
    min_area_px: int = 200,
    use_area_balancing: bool = True,
    write_scores: bool = True,
) -> dict:
    from src.mask_analysis import compute_features_for_saved_masks

    computed = 0
    scored = 0
    skipped = 0
    current_mask_records = load_mask_records(DB_PATH)
    for _, row in rows.iterrows():
        if row_is_excluded(row):
            skipped += 1
            continue
        sample_id = str(row["sample_id"])
        if not current_mask_records.empty:
            sample_mask_rows = current_mask_records[current_mask_records["sample_id"].astype(str) == sample_id]
            if not sample_mask_rows.empty and sample_mask_rows["mask_status"].fillna("").astype(str).eq("excluded").any():
                skipped += 1
                continue
        try:
            features, masks, out_overlay = compute_features_for_saved_masks(
                PROJECT_DATA,
                sample_id,
                central_width_fraction=float(central_width_fraction),
                upper_y_range=upper_y_range,
                lower_y_range=lower_y_range,
                hydrogel_dilation_px=int(hydrogel_dilation_px),
                min_area_px=int(min_area_px),
                use_area_balancing=bool(use_area_balancing),
            )
        except FileNotFoundError:
            skipped += 1
            continue
        db_save_mask_features(DB_PATH, sample_id=sample_id, feature_values=features)
        if write_scores:
            _save_mask_scores_from_features(sample_id, features)
            scored += 1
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
            path = MASK_DIR / mask_type / f"{sample_id}_{mask_type}.png"
            if path.exists():
                db_save_mask_record(
                    DB_PATH,
                    sample_id=sample_id,
                    strip_uid=str(row.get("strip_uid", "")),
                    mask_type=mask_type,
                    mask_path=path,
                    mask_status="auto",
                    annotation_status="computed",
                    created_by="rule_based",
                    model_version="rule_based_mask_v1",
                    project_root=PROJECT_DATA,
                )
        computed += 1
    if computed:
        _refresh_mask_composites_for_samples(rows["sample_id"].astype(str).tolist(), write_scores=write_scores)
    _write_mask_feature_score_exports()
    return {"computed": computed, "scored": scored, "skipped": skipped}


def clinical_mask_rows_from_crops(
    crop_rows: pd.DataFrame,
    date_value: str,
    group_id: str,
    set_id: str,
    strip_id: str,
    strip_uid: str,
    role_rows: list[dict] | None = None,
) -> pd.DataFrame:
    if crop_rows.empty:
        return crop_rows.copy()
    rows = crop_rows.copy()
    role_lookup = {
        int(row.get("tube_position", 0)): row
        for row in (role_rows or [])
        if str(row.get("tube_position", "")).strip()
    }
    sample_ids = []
    roles = []
    sample_names = []
    notes = []
    for _, row in rows.iterrows():
        position = int(row.get("tube_position", 0))
        sample_ids.append(
            sample_id_for(
                date_value,
                set_id,
                strip_id,
                position,
                group_id=group_id,
                strip_uid=strip_uid,
            )
        )
        role_row = role_lookup.get(position, {})
        roles.append(role_row.get("role", "Clinical Sample"))
        sample_names.append(role_row.get("sample_name", f"tube_{position:02d}"))
        notes.append(role_row.get("notes", ""))
    rows["sample_id"] = sample_ids
    rows["strip_uid"] = strip_uid
    rows["date"] = date_value
    rows["group_id"] = group_id
    rows["set_id"] = set_id
    rows["strip_id"] = strip_id
    rows["role"] = roles
    rows["sample_name"] = sample_names
    rows["notes"] = notes
    return rows


def clinical_mask_workflow_section(mask_rows: pd.DataFrame, strip_uid: str) -> dict:
    settings = {
        "central_width_fraction": 0.50,
        "upper_y_range": (0.30, 0.50),
        "lower_y_range": (0.55, 0.75),
        "hydrogel_dilation_px": 8,
        "min_area_px": 200,
        "use_area_balancing": True,
    }
    if mask_rows.empty:
        st.info("Save tube crops before generating masks.")
        return settings

    active_rows = mask_rows[~mask_rows.apply(row_is_excluded, axis=1)].copy()
    if active_rows.empty:
        st.info("All tubes are marked Exclude, so no prediction masks are needed.")
        return settings

    sample_ids = active_rows["sample_id"].astype(str).tolist()
    status = mask_readiness_for_sample_ids(sample_ids)
    status_cols = st.columns(5)
    status_cols[0].metric("Tubes", status["total"])
    status_cols[1].metric("Masked", status["with_required_masks"])
    status_cols[2].metric("Reviewed", status["reviewed"])
    status_cols[3].metric("Features", status["with_features"])
    status_cols[4].metric("Scores", status["with_scores"])

    model_table = load_segmentation_model_table()
    source_options = ["Rule-based auto masks"]
    if not model_table.empty:
        source_options.append("Trained mask model")
    mask_source = st.radio(
        "Mask source",
        source_options,
        index=1 if "Trained mask model" in source_options else 0,
        horizontal=True,
        key=f"clinical_mask_source_{strip_uid}",
        help="Use the trained segmentation model when available. Rule-based masks remain available as a fallback.",
    )
    selected_model_path = None
    if mask_source == "Trained mask model":
        model_labels = {
            f"{row.get('model_id')} | {row.get('training_date', '')}": row
            for _, row in model_table.iterrows()
        }
        selected_model_label = st.selectbox(
            "Segmentation model",
            list(model_labels.keys()),
            key=f"clinical_segmentation_model_{strip_uid}",
        )
        selected_model_path = model_labels[selected_model_label].get("model_path", "")
    else:
        st.caption("Rule-based masking uses relative blue enrichment inside the tube body.")

    threshold_factor = 1.0
    min_hydrogel_area = 80
    with st.expander("Mask settings", expanded=False):
        if mask_source == "Rule-based auto masks":
            rule_cols = st.columns(2)
            threshold_factor = rule_cols[0].slider(
                "Hydrogel threshold factor",
                0.2,
                3.0,
                1.0,
                0.1,
                key=f"clinical_hydrogel_threshold_{strip_uid}",
            )
            min_hydrogel_area = rule_cols[1].number_input(
                "Minimum hydrogel area px",
                10,
                5000,
                80,
                10,
                key=f"clinical_min_hydrogel_area_{strip_uid}",
            )
        setting_cols = st.columns(3)
        settings["central_width_fraction"] = setting_cols[0].slider(
            "Central liquid width fraction",
            0.10,
            1.0,
            0.50,
            0.05,
            key=f"clinical_central_width_{strip_uid}",
        )
        settings["hydrogel_dilation_px"] = int(
            setting_cols[1].number_input(
                "Hydrogel exclusion dilation px",
                0,
                40,
                8,
                1,
                key=f"clinical_hydrogel_dilation_{strip_uid}",
            )
        )
        settings["min_area_px"] = int(
            setting_cols[2].number_input(
                "Minimum valid area px",
                10,
                10000,
                200,
                10,
                key=f"clinical_min_area_{strip_uid}",
            )
        )
        show_compatibility_settings = st.checkbox(
            "Show upper/lower compatibility settings",
            value=False,
            key=f"clinical_show_upper_lower_settings_{strip_uid}",
        )
        if show_compatibility_settings:
            band_cols = st.columns(4)
            upper_start = band_cols[0].slider("Upper band start", 0.00, 1.00, 0.30, 0.01, key=f"clinical_upper_start_{strip_uid}")
            upper_end = band_cols[1].slider("Upper band end", 0.00, 1.00, 0.50, 0.01, key=f"clinical_upper_end_{strip_uid}")
            lower_start = band_cols[2].slider("Lower band start", 0.00, 1.00, 0.55, 0.01, key=f"clinical_lower_start_{strip_uid}")
            lower_end = band_cols[3].slider("Lower band end", 0.00, 1.00, 0.75, 0.01, key=f"clinical_lower_end_{strip_uid}")
            settings["upper_y_range"] = (float(upper_start), float(upper_end))
            settings["lower_y_range"] = (float(lower_start), float(lower_end))
            settings["use_area_balancing"] = st.checkbox(
                "Compute area-balanced compatibility masks",
                value=True,
                key=f"clinical_area_balancing_{strip_uid}",
            )

    mask_records = load_mask_records(DB_PATH)
    protected_sample_ids = [sample_id for sample_id in sample_ids if sample_has_protected_masks(mask_records, sample_id)]
    reviewed_mode = "Skip reviewed masks"
    if protected_sample_ids:
        reviewed_mode = st.radio(
            "Reviewed mask handling",
            ["Skip reviewed masks", "Overwrite reviewed masks after saving a snapshot"],
            index=0,
            horizontal=True,
            key=f"clinical_reviewed_mask_mode_{strip_uid}",
        )
    overwrite_protected = reviewed_mode.startswith("Overwrite")

    generate_disabled = active_rows.empty or (mask_source == "Trained mask model" and not selected_model_path)
    if st.button(
        "Generate masks for this clinical strip",
        type="primary",
        disabled=generate_disabled,
        key=f"clinical_generate_masks_{strip_uid}",
    ):
        from src.mask_analysis import ensure_mask_dirs, process_auto_masks_for_row

        ensure_mask_dirs(PROJECT_DATA)
        archived_files = 0
        if protected_sample_ids and overwrite_protected:
            snapshot_summary = save_mask_snapshot_for_samples(
                protected_sample_ids,
                f"before_clinical_prediction_masking_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            )
            archived_files = int(snapshot_summary.get("copied_files", 0) or 0)
        processed = 0
        skipped_protected = 0
        warnings = 0
        segmentation_bundle = None
        if mask_source == "Trained mask model":
            from src.mask_model import load_segmentation_model, predict_masks_for_row

            try:
                segmentation_bundle = load_segmentation_model(PROJECT_DATA, selected_model_path)
            except Exception as exc:
                st.error(f"Could not load segmentation model: {exc}")
                return
        for _, row in active_rows.iterrows():
            sample_id = str(row.get("sample_id", ""))
            if sample_has_protected_masks(mask_records, sample_id) and not overwrite_protected:
                skipped_protected += 1
                continue
            if mask_source == "Trained mask model":
                outputs = predict_masks_for_row(
                    row,
                    PROJECT_DATA,
                    model_path=selected_model_path,
                    model_bundle=segmentation_bundle,
                    central_width_fraction=float(settings["central_width_fraction"]),
                    upper_y_range=settings["upper_y_range"],
                    lower_y_range=settings["lower_y_range"],
                    hydrogel_dilation_px=int(settings["hydrogel_dilation_px"]),
                    min_area_px=int(settings["min_area_px"]),
                    use_area_balancing=bool(settings["use_area_balancing"]),
                )
                _save_mask_output_records(row, outputs, status="model_predicted")
            else:
                template, _source = roi_template_source_for_row(row)
                tube_body_spec = template_to_tube_body_mask_spec(template) if template is not None else None
                outputs = process_auto_masks_for_row(
                    row,
                    PROJECT_DATA,
                    tube_body_spec,
                    threshold_factor=float(threshold_factor),
                    min_hydrogel_area_px=int(min_hydrogel_area),
                    central_width_fraction=float(settings["central_width_fraction"]),
                    upper_y_range=settings["upper_y_range"],
                    lower_y_range=settings["lower_y_range"],
                    hydrogel_dilation_px=int(settings["hydrogel_dilation_px"]),
                    min_area_px=int(settings["min_area_px"]),
                    use_area_balancing=bool(settings["use_area_balancing"]),
                )
                _save_mask_output_records(row, outputs, status="auto")
            if outputs.get("qc_flags"):
                warnings += 1
            processed += 1
        message = f"Generated masks for {processed} tube(s); {warnings} tube(s) have QC flags."
        if skipped_protected:
            message += f" Skipped {skipped_protected} reviewed tube(s)."
        if archived_files:
            message += f" Saved snapshot with {archived_files} previous mask/preview file(s)."
        st.success(message)
        st.rerun()

    st.markdown("**Review clinical masks**")
    mask_records = load_mask_records(DB_PATH)
    review_rows = []
    for _, row in active_rows.sort_values("tube_position").iterrows():
        sample_id = str(row["sample_id"])
        summary = mask_record_summary(mask_records, sample_id)
        analysis_path = analysis_crop_path_for_sample(sample_id)
        overlay_path = mask_overlay_path_for_sample(sample_id)
        review_rows.append(
            {
                "sample_id": sample_id,
                "strip_uid": str(row.get("strip_uid", "")),
                "tube_position": int(row.get("tube_position", 0)),
                "review_status": summary["review_status"],
                "tube_body_status": summary["tube_body_status"],
                "hydrogel_status": summary["hydrogel_status"],
                "has_overlay": overlay_path.exists(),
                "has_analysis_crop": analysis_path.exists(),
            }
        )
    review_table = pd.DataFrame(review_rows)
    if review_table.empty:
        return settings
    review_cols = st.columns(4)
    review_cols[0].metric("Preview tubes", len(review_table))
    review_cols[1].metric("With overlays", int(review_table["has_overlay"].sum()))
    review_cols[2].metric("Accepted", int(review_table["review_status"].eq("accepted").sum()))
    review_cols[3].metric(
        "Needs correction",
        int(review_table["review_status"].isin(["needs_manual_correction", "difficult", "outdated"]).sum()),
    )

    gallery_cols = st.columns([1, 1])
    preview_count = int(
        gallery_cols[0].selectbox(
            "Preview count",
            [4, 8, 12],
            index=0,
            key=f"clinical_mask_preview_count_{strip_uid}",
        )
    )
    cards_per_row = int(
        gallery_cols[1].selectbox(
            "Preview columns",
            [2, 3, 4],
            index=0,
            key=f"clinical_mask_preview_columns_{strip_uid}",
        )
    )
    page_rows = review_table.iloc[:preview_count].copy()
    visible_decisions = []
    for offset in range(0, len(page_rows), cards_per_row):
        row_cols = st.columns(cards_per_row)
        for col, (_, preview_row) in zip(row_cols, page_rows.iloc[offset:offset + cards_per_row].iterrows()):
            sample_id = str(preview_row["sample_id"])
            with col:
                st.markdown(f"**pos{int(preview_row['tube_position']):02d}**")
                st.caption(f"Status: {preview_row['review_status']}")
                image_cols = st.columns(2)
                analysis_path = analysis_crop_path_for_sample(sample_id)
                overlay_path = mask_overlay_path_for_sample(sample_id)
                if analysis_path.exists():
                    image_cols[0].image(str(analysis_path), caption="Crop", use_container_width=True)
                else:
                    image_cols[0].warning("No crop")
                if overlay_path.exists():
                    image_cols[1].image(str(overlay_path), caption="Mask", use_container_width=True)
                else:
                    image_cols[1].warning("No mask")
                decision = st.radio(
                    "Decision",
                    ["No change", "Accept", "Needs correction", "Exclude"],
                    index=0,
                    horizontal=True,
                    disabled=not overlay_path.exists(),
                    key=f"clinical_mask_decision_{sample_id}_{strip_uid}",
                )
                visible_decisions.append(
                    {
                        "sample_id": sample_id,
                        "strip_uid": str(preview_row["strip_uid"]),
                        "decision": decision,
                        "has_overlay": bool(preview_row.get("has_overlay", False)),
                    }
                )
    action_cols = st.columns([1, 1, 2])
    if action_cols[0].button(
        "Apply visible decisions",
        type="primary",
        disabled=not visible_decisions,
        key=f"clinical_apply_mask_decisions_{strip_uid}",
    ):
        accepted = excluded = correction = updated = skipped = 0
        for decision_row in visible_decisions:
            decision = str(decision_row["decision"])
            if decision == "No change":
                continue
            if not decision_row["has_overlay"]:
                skipped += 1
                continue
            sample_id = str(decision_row["sample_id"])
            row_strip_uid = str(decision_row["strip_uid"])
            if decision == "Accept":
                updated += _update_existing_mask_status(sample_id, row_strip_uid, "accepted", "accepted")
                accepted += 1
            elif decision == "Exclude":
                updated += _update_existing_mask_status(sample_id, row_strip_uid, "excluded", "excluded")
                excluded += 1
            elif decision == "Needs correction":
                updated += _update_existing_mask_status(sample_id, row_strip_uid, "outdated", "needs_manual_correction")
                correction += 1
        st.success(
            f"Applied decisions: {accepted} accepted, {excluded} excluded, "
            f"{correction} marked for correction ({updated} mask record updates, {skipped} skipped)."
        )
        st.rerun()
    if action_cols[1].button(
        "Accept all visible",
        disabled=page_rows.empty,
        key=f"clinical_accept_visible_masks_{strip_uid}",
    ):
        updated = 0
        for _, preview_row in page_rows.iterrows():
            if bool(preview_row.get("has_overlay", False)):
                updated += _update_existing_mask_status(
                    str(preview_row["sample_id"]),
                    str(preview_row["strip_uid"]),
                    "accepted",
                    "accepted",
                )
        st.success(f"Accepted visible masks ({updated} mask record updates).")
        st.rerun()
    if action_cols[2].button(
        "Refresh visible overlays",
        disabled=page_rows.empty,
        key=f"clinical_refresh_mask_overlays_{strip_uid}",
    ):
        from src.mask_analysis import compute_features_for_saved_masks

        refreshed = 0
        skipped = 0
        for _, preview_row in page_rows.iterrows():
            try:
                compute_features_for_saved_masks(PROJECT_DATA, str(preview_row["sample_id"]))
                refreshed += 1
            except FileNotFoundError:
                skipped += 1
        st.success(f"Refreshed overlays for {refreshed} tube(s). Skipped {skipped}.")
        st.rerun()

    correction_candidates = review_table[
        review_table["review_status"].isin(["needs_manual_correction", "difficult", "outdated"])
    ]["sample_id"].astype(str).tolist()
    correction_options = correction_candidates or review_table["sample_id"].astype(str).tolist()
    with st.expander("Manual polygon correction", expanded=bool(correction_candidates)):
        if not correction_options:
            st.info("No clinical tubes are available for correction.")
        else:
            selected_sample = st.selectbox(
                "Tube to correct",
                correction_options,
                key=f"clinical_mask_correction_sample_{strip_uid}",
            )
            sample_row = active_rows[active_rows["sample_id"].astype(str) == selected_sample].iloc[0]
            preview_cols = st.columns(2)
            analysis_path = analysis_crop_path_for_sample(selected_sample)
            overlay_path = mask_overlay_path_for_sample(selected_sample)
            if analysis_path.exists():
                preview_cols[0].image(str(analysis_path), caption="Analysis crop", use_container_width=True)
            else:
                preview_cols[0].info("Generate masks first so the analysis crop exists.")
            if overlay_path.exists():
                preview_cols[1].image(str(overlay_path), caption="Current mask overlay", use_container_width=True)
            else:
                preview_cols[1].info("No mask overlay saved yet.")
            if analysis_path.exists():
                edit_target = st.radio(
                    "Mask to edit",
                    ["tube_body", "hydrogel"],
                    horizontal=True,
                    key=f"clinical_edit_target_{strip_uid}_{selected_sample}",
                )
                points = _draw_point_mask_editor(
                    f"Mark 4-8 points around the {edit_target.replace('_', ' ')} region, then save.",
                    analysis_path,
                    key=f"clinical_{selected_sample}_{edit_target}_canvas",
                )
                if points:
                    st.caption(f"Detected {len(points)} point(s).")
                if st.button(
                    "Save corrected polygon mask",
                    disabled=points is None or len(points) < 3,
                    key=f"clinical_save_corrected_mask_{strip_uid}_{selected_sample}",
                ):
                    _save_corrected_polygon_mask(selected_sample, str(sample_row["strip_uid"]), edit_target, points)
                    st.success(f"Saved manually corrected {edit_target} mask.")
                    st.rerun()

    return settings


def build_default_prediction_manifest_rows(
    crop_rows: pd.DataFrame,
    *,
    date_value: str,
    group_id: str,
    set_id: str,
    strip_id: str,
    strip_uid: str,
) -> list[dict]:
    if crop_rows.empty:
        return []
    existing_manifest = load_manifest(MANIFEST_PATH)
    existing_by_sample = (
        existing_manifest.set_index("sample_id").to_dict("index")
        if not existing_manifest.empty and "sample_id" in existing_manifest.columns
        else {}
    )
    templates = load_all_roi_templates()
    rows = []
    for _, crop_row in crop_rows.sort_values("tube_position").iterrows():
        position = int(crop_row["tube_position"])
        sample_id = sample_id_for(
            date_value,
            set_id,
            strip_id,
            position,
            group_id=group_id,
            strip_uid=strip_uid,
        )
        existing = existing_by_sample.get(sample_id, {})
        role = default_prediction_role(position, crop_row)
        tube_roi_id = roi_template_id_for_tube(date_value, set_id, strip_id, position, group_id=group_id, strip_uid=strip_uid)
        roi_template_id = (
            tube_roi_id
            if has_required_rois(get_template_by_id(templates, tube_roi_id))
            else roi_template_id_for_strip(date_value, set_id, strip_id, group_id=group_id, strip_uid=strip_uid)
        )
        rows.append(
            build_manifest_row(
                strip_uid=strip_uid,
                date=date_value,
                group_id=group_id,
                set_id=set_id,
                strip_id=strip_id,
                tube_position=position,
                raw_image_path=str(crop_row.get("raw_image_path", "")),
                corrected_image_path=str(crop_row.get("corrected_image_path", "")),
                crop_image_path=str(crop_row.get("crop_image_path", "")),
                role=role,
                sample_name=str(existing.get("sample_name", "") or f"tube_{position:02d}"),
                concentration_M="",
                reaction_time_min=crop_row.get("reaction_time_min", ""),
                reference_used=str(crop_row.get("reference_used", "")).lower() in {"true", "1", "yes"},
                reference_roi=crop_row.get("reference_roi", ""),
                qc_status="exclude" if role == "Exclude" else str(existing.get("qc_status", "") or "ok"),
                notes=str(existing.get("notes", "") or ""),
                roi_template_id=roi_template_id,
            )
        )
    return rows


def predict_from_prediction_manifest(
    prediction_manifest: pd.DataFrame,
    *,
    date_value: str,
    group_id: str,
    set_id: str,
    strip_id: str,
    strip_uid: str,
    model_bundle: dict,
    prediction_model_choice: str,
    lower: float,
    upper: float,
    clinical_mask_settings: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    messages: list[str] = []
    prediction_model_choice = normalize_mask_prediction_mode(model_bundle, prediction_model_choice)
    if not prediction_uses_mask_pipeline(model_bundle, prediction_model_choice):
        raise ValueError("Batch prediction requires an active mask-based model or mask-based threshold mode.")

    table = prediction_manifest.copy()
    required_mask_rows = table[~table.apply(row_is_excluded, axis=1)].copy()
    selected_prediction_ids = required_mask_rows["sample_id"].astype(str).tolist()
    prediction_mask_status = mask_readiness_for_sample_ids(selected_prediction_ids)
    if prediction_mask_status["missing_masks"]:
        raise ValueError(f"Missing tube-body/hydrogel masks for {len(prediction_mask_status['missing_masks'])} tube(s).")
    if prediction_mask_status["missing_features"] or prediction_mask_status["missing_scores"]:
        summary = compute_mask_features_and_scores_for_rows(
            required_mask_rows,
            central_width_fraction=float(clinical_mask_settings["central_width_fraction"]),
            upper_y_range=clinical_mask_settings["upper_y_range"],
            lower_y_range=clinical_mask_settings["lower_y_range"],
            hydrogel_dilation_px=int(clinical_mask_settings["hydrogel_dilation_px"]),
            min_area_px=int(clinical_mask_settings["min_area_px"]),
            use_area_balancing=bool(clinical_mask_settings["use_area_balancing"]),
            write_scores=True,
        )
        messages.append(
            f"Computed mask features for {summary['computed']} tube(s), scored {summary['scored']}, skipped {summary['skipped']}."
        )

    mask_feature_table = load_mask_features(DB_PATH)
    if mask_feature_table.empty or "sample_id" not in mask_feature_table.columns:
        raise ValueError("Mask-based features have not been saved for this strip.")
    if "feature_status" not in mask_feature_table.columns:
        mask_feature_table["feature_status"] = "computed"
    mask_feature_table = mask_feature_table[
        mask_feature_table["sample_id"].astype(str).isin(selected_prediction_ids)
        & mask_feature_table["feature_status"].fillna("computed").astype(str).eq("computed")
    ].copy()
    missing_mask_features = sorted(set(selected_prediction_ids) - set(mask_feature_table["sample_id"].astype(str)))
    if missing_mask_features:
        raise ValueError(f"Saved mask features are missing or outdated for {len(missing_mask_features)} tube(s).")

    mask_columns = [column for column in mask_feature_table.columns if column == "sample_id" or column not in table.columns]
    table = table.merge(mask_feature_table[mask_columns], on="sample_id", how="left")
    mask_score_table = load_mask_scores(DB_PATH)
    if not mask_score_table.empty:
        mask_score_table = mask_score_table[mask_score_table["sample_id"].astype(str).isin(selected_prediction_ids)].copy()
        mask_score_columns = [column for column in mask_score_table.columns if column == "sample_id" or column not in table.columns]
        table = table.merge(mask_score_table[mask_score_columns], on="sample_id", how="left")
    table = apply_mask_composite_scores(table)

    required_score = model_bundle.get(prediction_model_choice, {}).get("score_column", "")
    if required_score and required_score not in table.columns:
        raise ValueError(f"The selected prediction mode needs `{required_score}`, but it was not available.")

    clinical = table[table["role"] == "Clinical Sample"].copy()
    if clinical.empty:
        messages.append("No Clinical Sample tube(s) were available after assigning control and exclude roles.")
        return pd.DataFrame(), table, messages
    predictions = predict_with_model(
        clinical,
        model_bundle,
        lower_probability_threshold=lower,
        upper_probability_threshold=upper,
        prediction_mode=prediction_model_choice,
    )
    prediction_path = REPORT_DIR / f"{strip_prefix(date_value, group_id, set_id, strip_id, strip_uid)}_predictions.csv"
    predictions.to_csv(prediction_path, index=False)
    active_model = load_project_summary(DB_PATH, PROJECT_DATA).get("active_model") or {}
    for _, prediction in predictions.iterrows():
        db_save_prediction_result(
            DB_PATH,
            model_id=active_model.get("model_id"),
            sample_id=str(prediction.get("sample_id", "")),
            strip_uid=db_strip_id(date_value, set_id, strip_id, group_id=group_id, strip_uid=strip_uid),
            strip_id=strip_id,
            normalized_score=prediction.get("normalized_score"),
            positive_probability=prediction.get("positive_probability"),
            final_call=prediction.get("final_call", ""),
            qc_status=prediction.get("qc_status", ""),
        )
    messages.append(f"Saved predictions to {prediction_path}")
    return predictions, table, messages


def batch_prediction_section(existing_strips: pd.DataFrame) -> None:
    st.subheader("Batch Predict Registered Strips")
    st.caption(
        "Batch prediction uses saved crops and masks. Roles are assigned automatically as pos01 NTC, "
        "pos02 Standard / Calibration, and remaining non-excluded positions Clinical Sample."
    )
    selected_strip_uids = strip_checkbox_selector(
        "Select registered strips for batch prediction",
        existing_strips,
        "batch_predict_strip_select",
        default_selected=False,
    )
    if not selected_strip_uids:
        st.info("Select one or more registered strips.")
        return

    current_model_path = active_model_path()
    if not current_model_path.exists():
        st.error("No active model is available for batch prediction.")
        return
    model_bundle = load_model_bundle(current_model_path)
    available_modes = [
        mode
        for mode in available_prediction_modes(model_bundle)
        if mode in MASK_PREDICTION_MODES or mode in {"logistic_regression", "random_forest", "svm"}
    ]
    if not available_modes:
        st.error("The active model does not expose any mask-based prediction modes.")
        return
    default_mode = "logistic_regression" if "logistic_regression" in available_modes else available_modes[0]
    prediction_model_choice = st.selectbox(
        "Batch prediction model",
        available_modes,
        index=available_modes.index(default_mode),
        format_func=lambda value: {
            "liquid_only_composite_score_threshold": "Liquid-only composite threshold",
            "hydrogel_referenced_release_score_threshold": "Hydrogel-referenced release threshold",
            "combined_liquid_release_score_threshold": "Combined liquid-release threshold",
            "logistic_regression": "Logistic regression",
            "random_forest": "Random forest",
            "svm": "SVM",
        }.get(value, value),
    )
    lower = probability_threshold_slider("Batch Negative / Borderline probability threshold", "batch_predict_lower", 0.4)
    upper = probability_threshold_slider("Batch Borderline / Positive probability threshold", "batch_predict_upper", 0.6)
    clinical_mask_settings = {
        "central_width_fraction": 0.50,
        "upper_y_range": (0.30, 0.50),
        "lower_y_range": (0.55, 0.75),
        "hydrogel_dilation_px": 8,
        "min_area_px": 200,
        "use_area_balancing": True,
    }
    if not st.button("Run batch clinical prediction", type="primary"):
        return

    manifest = load_manifest(MANIFEST_PATH)
    all_predictions = []
    summaries = []
    for strip_uid in selected_strip_uids:
        strip_row = existing_strips[existing_strips["strip_uid"].astype(str) == str(strip_uid)]
        if strip_row.empty:
            summaries.append({"strip_uid": strip_uid, "status": "skipped", "message": "Strip metadata not found."})
            continue
        strip = strip_row.iloc[0]
        date_value = str(strip["date"])
        group_id = str(strip.get("group_id", "default_group"))
        set_id = str(strip["set_id"])
        strip_id = str(strip["strip_id"])
        label = strip_display_label(strip)
        crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=str(strip_uid))
        if crop_rows.empty or not crop_rows.get("crop_image_path", pd.Series(dtype=str)).map(is_existing_path).any():
            summaries.append({"strip": label, "strip_uid": strip_uid, "status": "skipped", "message": "Saved crops are missing."})
            continue
        rows = build_default_prediction_manifest_rows(
            crop_rows,
            date_value=date_value,
            group_id=group_id,
            set_id=set_id,
            strip_id=strip_id,
            strip_uid=str(strip_uid),
        )
        manifest = upsert_rows(manifest, rows)
        save_manifest(manifest, MANIFEST_PATH)
        prediction_manifest = pd.DataFrame(rows)
        try:
            predictions, _, messages = predict_from_prediction_manifest(
                prediction_manifest,
                date_value=date_value,
                group_id=group_id,
                set_id=set_id,
                strip_id=strip_id,
                strip_uid=str(strip_uid),
                model_bundle=model_bundle,
                prediction_model_choice=prediction_model_choice,
                lower=lower,
                upper=upper,
                clinical_mask_settings=clinical_mask_settings,
            )
        except ValueError as exc:
            summaries.append({"strip": label, "strip_uid": strip_uid, "status": "error", "message": str(exc)})
            continue
        if predictions.empty:
            summaries.append(
                {
                    "strip": label,
                    "strip_uid": strip_uid,
                    "status": "no clinical samples",
                    "clinical_predictions": 0,
                    "message": " ".join(messages),
                }
            )
            continue
        predictions = predictions.copy()
        predictions["strip_uid"] = str(strip_uid)
        predictions["strip_label"] = label
        all_predictions.append(predictions)
        summaries.append(
            {
                "strip": label,
                "strip_uid": strip_uid,
                "status": "predicted",
                "clinical_predictions": len(predictions),
                "message": " ".join(messages),
            }
        )

    save_manifest(manifest, MANIFEST_PATH)
    summary_df = pd.DataFrame(summaries)
    st.subheader("Batch Summary")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)
    if all_predictions:
        combined = pd.concat(all_predictions, ignore_index=True, sort=False)
        batch_path = REPORT_DIR / f"batch_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        combined.to_csv(batch_path, index=False)
        st.subheader("Batch Final Calls")
        st.dataframe(combined, use_container_width=True)
        st.success(f"Saved batch predictions to {batch_path}")


def _mask_model_training_section(mask_records: pd.DataFrame) -> None:
    st.subheader("Train Mask Model")
    from src.mask_model import active_segmentation_model, eligible_training_samples

    eligible_masks = eligible_training_samples(mask_records, PROJECT_DATA)
    active_mask_model = active_segmentation_model(PROJECT_DATA)
    accepted_statuses = {"accepted", "manually_corrected"}
    paired_samples = 0
    accepted_samples = 0
    missing_file_samples = 0
    if not mask_records.empty:
        from src.mask_analysis import analysis_crop_path, resolve_project_path

        for sample_id, group in mask_records.groupby("sample_id"):
            statuses = set(group.get("mask_status", pd.Series(dtype=str)).fillna("").astype(str))
            annotations = set(group.get("annotation_status", pd.Series(dtype=str)).fillna("").astype(str))
            has_accepted = bool((statuses | annotations) & accepted_statuses)
            by_type = {str(row["mask_type"]): row for _, row in group.iterrows()}
            has_pair = "tube_body" in by_type and "hydrogel" in by_type
            if has_accepted:
                accepted_samples += 1
            if has_pair:
                paired_samples += 1
            if has_accepted and has_pair:
                tube_path = resolve_project_path(by_type["tube_body"]["mask_path"], PROJECT_DATA)
                hydrogel_path = resolve_project_path(by_type["hydrogel"]["mask_path"], PROJECT_DATA)
                image_path = analysis_crop_path(PROJECT_DATA, str(sample_id))
                if not tube_path.exists() or not hydrogel_path.exists() or not image_path.exists():
                    missing_file_samples += 1
    train_cols = st.columns(4)
    train_cols[0].metric("Accepted/corrected label sets", len(eligible_masks))
    train_cols[1].metric("Segmentation models", len(load_segmentation_model_table()))
    train_cols[2].metric("Active model", active_mask_model.get("model_id", "none") if active_mask_model else "none")
    train_cols[3].metric("Model type", active_mask_model.get("model_type", "none") if active_mask_model else "none")
    with st.expander("Train pixel RandomForest mask model"):
        st.caption(
            "Uses accepted or manually corrected tube_body and hydrogel masks as pixel labels. "
            "Classes are background/outside tube, tube body/liquid, and hydrogel/pellet. "
            "New models include relative blue-ratio features, so hydrogel prediction is less dependent on absolute brightness."
        )
        model_cols = st.columns(3)
        max_pixels = model_cols[0].number_input("Max pixels per class per crop", 500, 20000, 3000, 500)
        n_estimators = model_cols[1].number_input("Random forest trees", 20, 500, 120, 20)
        max_depth = model_cols[2].number_input("Max tree depth", 4, 60, 18, 1)
        if eligible_masks.empty:
            st.warning("Training is disabled because no complete accepted/corrected tube-body + hydrogel mask label set is available.")
            if mask_records.empty:
                st.info("No mask records exist yet. Generate masks in Masking first.")
            elif accepted_samples == 0:
                st.info("Mask records exist, but none are accepted or manually corrected. Open Review and click Accept mask or save corrected polygons.")
            elif paired_samples == 0:
                st.info("Accepted/corrected masks exist, but no sample has both a tube_body mask and a hydrogel mask.")
            elif missing_file_samples:
                st.info(f"{missing_file_samples} accepted paired sample(s) are missing mask PNG files or analysis crop images. Regenerate masks for those tubes.")
            else:
                st.info("Mask records were found, but the eligibility check could not build usable training labels.")
            st.caption(
                f"Debug counts: total mask rows={len(mask_records)}, accepted/corrected samples={accepted_samples}, "
                f"samples with tube_body+hydrogel={paired_samples}, eligible samples={len(eligible_masks)}."
            )
        if st.button("Train mask model", disabled=eligible_masks.empty):
            from src.mask_model import train_pixel_mask_model

            try:
                metadata = train_pixel_mask_model(
                    PROJECT_DATA,
                    mask_records,
                    max_pixels_per_class_per_image=int(max_pixels),
                    n_estimators=int(n_estimators),
                    max_depth=int(max_depth),
                )
                st.success(f"Trained and activated segmentation model: {metadata['model_id']}")
                st.json(
                    {
                        "model_path": metadata.get("model_path"),
                        "annotated_tube_count": metadata.get("annotated_tube_count"),
                        "used_tube_count": metadata.get("used_tube_count"),
                        "performance_summary": metadata.get("performance_summary"),
                    }
                )
            except Exception as exc:
                st.error(f"Mask model training failed: {exc}")


def page_advanced_mask_scoring(
    title: str = "Masking",
    caption: str | None = None,
    show_training: bool = True,
    show_generation: bool = True,
    show_review: bool = True,
    show_feature_scoring: bool = True,
) -> None:
    page_header(
        title,
        caption
        or "Default mask-based workflow: generate or predict tube-body/hydrogel/liquid masks, review them, and compute mask-derived features.",
    )
    st.info(
        "This page only processes selected tubes after you click a button. It saves mask PNG files and mask-based "
        "features separately from the legacy manual ROI features."
    )
    manifest = load_manifest(MANIFEST_PATH)
    if manifest.empty:
        st.info("No annotated tubes are available yet.")
        return
    manifest = manifest[manifest["crop_image_path"].map(is_existing_path)].copy()
    if manifest.empty:
        st.info("No cropped tube images are available yet.")
        return

    strip_options = strip_options_from_frame(manifest)
    selected_strip_uids = strip_checkbox_selector(
        "Select strips for mask-based processing",
        strip_options,
        "advanced_mask_strip_select",
        default_selected=False,
    )
    selected_manifest = filter_by_strip_uids(manifest, selected_strip_uids) if selected_strip_uids else manifest.iloc[0:0].copy()
    mask_records = load_mask_records(DB_PATH)
    if show_training:
        _mask_model_training_section(mask_records)
    if selected_manifest.empty:
        st.info("Select at least one strip.")
        return

    selected_manifest = selected_manifest[~selected_manifest.apply(row_is_excluded, axis=1)].copy()
    selection = _advanced_selection_table(selected_manifest, mask_records, load_mask_features(DB_PATH), load_mask_scores(DB_PATH))
    edited = st.data_editor(
        selection,
        hide_index=True,
        use_container_width=True,
        key="advanced_mask_tube_selector",
        column_config={
            "use": st.column_config.CheckboxColumn("Use", default=True),
            "sample_id": st.column_config.TextColumn("Sample ID", disabled=True),
            "strip_uid": st.column_config.TextColumn("strip_uid", disabled=True),
            "tube_position": st.column_config.NumberColumn("Tube", disabled=True),
            "tube_body_status": st.column_config.TextColumn("Tube body", disabled=True),
            "hydrogel_status": st.column_config.TextColumn("Hydrogel", disabled=True),
            "feature_status": st.column_config.TextColumn("Features", disabled=True),
            "score_status": st.column_config.TextColumn("Scores", disabled=True),
        },
    )
    selected_sample_ids = edited.loc[edited["use"], "sample_id"].astype(str).tolist()
    selected_rows = selected_manifest[selected_manifest["sample_id"].astype(str).isin(selected_sample_ids)].copy()
    mask_record_tubes = mask_records["sample_id"].astype(str).nunique() if not mask_records.empty and "sample_id" in mask_records.columns else 0
    mask_types_per_tube = mask_records["mask_type"].astype(str).nunique() if not mask_records.empty and "mask_type" in mask_records.columns else 0
    count_cols = st.columns(5)
    count_cols[0].metric("Selected strips", len(selected_strip_uids))
    count_cols[1].metric("Selected tubes", len(selected_rows))
    count_cols[2].metric("Tubes with masks", mask_record_tubes)
    count_cols[3].metric("Mask rows", len(mask_records), help="Rows are stored per sample and per mask type.")
    count_cols[4].metric("Mask score rows", len(load_mask_scores(DB_PATH)))
    st.caption(f"Mask storage currently uses {mask_types_per_tube or len(ADVANCED_MASK_TYPES)} mask types per tube.")
    protected_sample_ids = [
        sample_id
        for sample_id in selected_sample_ids
        if sample_has_protected_masks(mask_records, sample_id)
    ]
    overwrite_protected_masks = False
    snapshot_before_overwrite = False
    if show_generation:
        with st.expander("Mask Save and Load", expanded=bool(protected_sample_ids)):
            st.caption(
                "Use snapshots to save the current reviewed masks, test new mask models on the same tube images, "
                "and restore the saved labels afterward."
            )
            snapshot_name = st.text_input(
                "Snapshot name",
                value=f"mask_labels_{datetime.now().strftime('%Y%m%d_%H%M')}",
                key="mask_snapshot_name",
            )
            snapshot_cols = st.columns(2)
            if snapshot_cols[0].button(
                "Save selected masks as snapshot",
                disabled=not selected_sample_ids,
                key="save_selected_mask_snapshot",
            ):
                summary = save_mask_snapshot_for_samples(selected_sample_ids, snapshot_name)
                if summary["copied_files"]:
                    st.success(
                        f"Saved snapshot `{summary['snapshot_id']}` with {summary['copied_files']} file(s) "
                        f"from {summary['sample_count']} tube(s)."
                    )
                else:
                    st.warning("No mask files were available to snapshot for the selected tubes.")
            snapshots = list_mask_snapshots()
            if snapshots.empty:
                snapshot_cols[1].info("No saved mask snapshots yet.")
            else:
                labels = {
                    (
                        f"{row['created_at']} | {row['snapshot_name']} | "
                        f"{int(row['sample_count'])} tube(s) | {row['snapshot_id']}"
                    ): row
                    for _, row in snapshots.iterrows()
                }
                selected_snapshot_label = st.selectbox(
                    "Load snapshot",
                    list(labels.keys()),
                    key="load_mask_snapshot_select",
                )
                restore_selected_only = st.checkbox(
                    "Restore only currently selected tubes",
                    value=True,
                    key="restore_selected_mask_snapshot_only",
                )
                if st.button("Restore snapshot masks", key="restore_mask_snapshot"):
                    selected_snapshot = labels[selected_snapshot_label]
                    restore_ids = selected_sample_ids if restore_selected_only else None
                    summary = restore_mask_snapshot(str(selected_snapshot["snapshot_id"]), restore_ids)
                    st.success(
                        f"Restored {summary['restored_files']} file(s) and "
                        f"{summary['updated_mask_records']} mask record(s) for {summary['sample_count']} tube(s)."
                    )
                    st.rerun()
        if protected_sample_ids:
            st.info(
                f"{len(protected_sample_ids)} selected tube(s) already have accepted or manually corrected masks. "
                "For model testing, the app can save a snapshot first, then overwrite the working masks."
            )
            reviewed_mode = st.radio(
                "Reviewed mask handling during generation",
                [
                    "Overwrite working masks after saving a snapshot",
                    "Skip reviewed masks",
                ],
                index=0,
                horizontal=True,
                key="reviewed_mask_generation_mode",
            )
            overwrite_protected_masks = reviewed_mode.startswith("Overwrite")
            snapshot_before_overwrite = overwrite_protected_masks
            if overwrite_protected_masks:
                st.caption(
                    "Generation will replace the current working mask files, but the previous reviewed labels can be restored "
                    "from the automatic snapshot."
                )
            else:
                st.caption("Reviewed labels will be left untouched and those tubes will not receive new test predictions.")

    threshold_factor = 1.0
    min_hydrogel_area = 80
    central_width = 0.50
    dilation_px = 8
    upper_start = 0.30
    upper_end = 0.50
    lower_start = 0.55
    lower_end = 0.75
    min_area = 200
    use_area_balancing = True
    mask_source = "Rule-based auto masks"
    selected_model_path = None
    if show_generation or show_feature_scoring:
        st.subheader("Mask Settings" if show_generation else "Scoring Mask Settings")
        if show_generation:
            model_table = load_segmentation_model_table()
            mask_source = st.radio(
                "Mask generation source",
                ["Rule-based auto masks", "Trained mask model"],
                horizontal=True,
                disabled=model_table.empty,
                help="Rule-based masks remain available. The trained model uses accepted/manually corrected labels.",
            )
            if model_table.empty:
                st.caption("No trained mask model is available yet; rule-based auto masks will be used.")
                mask_source = "Rule-based auto masks"
            else:
                model_labels = {
                    f"{row.get('model_id')} | {row.get('training_date', '')}": row
                    for _, row in model_table.iterrows()
                }
                selected_model_label = st.selectbox("Segmentation model", list(model_labels.keys()))
                selected_model_metadata = model_labels[selected_model_label]
                selected_model_path = selected_model_metadata.get("model_path", "")
                feature_list = selected_model_metadata.get("feature_list", [])
                if isinstance(feature_list, str):
                    try:
                        feature_list = json.loads(feature_list)
                    except json.JSONDecodeError:
                        feature_list = []
                if "relative_blue_excess_z" not in set(feature_list or []):
                    st.warning(
                        "This segmentation model was trained before relative blue features were added. "
                        "It can still run, but retraining is recommended for better hydrogel/pellet detection."
                    )
            if mask_source == "Rule-based auto masks":
                rule_cols = st.columns(2)
                threshold_factor = rule_cols[0].slider("Hydrogel threshold factor", 0.2, 3.0, 1.0, 0.1)
                min_hydrogel_area = rule_cols[1].number_input("Minimum hydrogel area px", 10, 5000, 80, 10)
                st.caption(
                    "Rule-based hydrogel detection now thresholds relative blue enrichment inside the tube body "
                    "`blue_excess / (R + G + B)` rather than raw absolute blue intensity."
                )
            else:
                st.caption(
                    "The trained mask model predicts tube-body and hydrogel masks directly. "
                    "Retrain the mask model to use the new relative blue-ratio features. "
                    "Older saved models still run with their original feature list."
                )
        st.markdown("**Hydrogel and valid-liquid mask settings**")
        settings_cols = st.columns(3)
        central_width = settings_cols[0].slider("Central liquid width fraction", 0.10, 1.0, 0.50, 0.05)
        dilation_px = settings_cols[1].number_input("Hydrogel exclusion dilation px", 0, 40, 8, 1)
        min_area = settings_cols[2].number_input("Minimum valid area px", 10, 10000, 200, 10)
        st.caption(
            "Main scoring uses the hydrogel mask and valid liquid mask. Upper/lower bands are kept only as secondary "
            "compatibility columns."
        )
        with st.expander("Secondary upper/lower compatibility settings", expanded=False):
            band_cols = st.columns(4)
            upper_start = band_cols[0].slider("Upper band start", 0.00, 1.00, 0.30, 0.01)
            upper_end = band_cols[1].slider("Upper band end", 0.00, 1.00, 0.50, 0.01)
            lower_start = band_cols[2].slider("Lower band start", 0.00, 1.00, 0.55, 0.01)
            lower_end = band_cols[3].slider("Lower band end", 0.00, 1.00, 0.75, 0.01)
            use_area_balancing = st.checkbox(
                "Compute area-balanced upper/lower compatibility masks",
                value=True,
                help="Kept for backward-compatible secondary columns, not for the main hydrogel/non-hydrogel score.",
            )
            if upper_end <= upper_start or lower_end <= lower_start:
                st.warning("Band end must be greater than band start.")

    if show_generation and st.button("Generate masks for selected tubes", type="primary", disabled=selected_rows.empty):
        from src.mask_analysis import ensure_mask_dirs, process_auto_masks_for_row

        ensure_mask_dirs(PROJECT_DATA)
        processed = 0
        warnings = 0
        skipped_protected = 0
        archived_files = 0
        if protected_sample_ids and overwrite_protected_masks and snapshot_before_overwrite:
            snapshot_summary = save_mask_snapshot_for_samples(
                protected_sample_ids,
                f"before_{mask_source.lower().replace(' ', '_')}_test",
            )
            archived_files += int(snapshot_summary.get("copied_files", 0) or 0)
        segmentation_bundle = None
        if mask_source == "Trained mask model":
            from src.mask_model import load_segmentation_model, predict_masks_for_row

            try:
                segmentation_bundle = load_segmentation_model(PROJECT_DATA, selected_model_path)
            except Exception as exc:
                st.error(f"Could not load segmentation model: {exc}")
                return
        for _, row in selected_rows.iterrows():
            sample_id = str(row.get("sample_id", ""))
            if sample_has_protected_masks(mask_records, sample_id):
                if not overwrite_protected_masks:
                    skipped_protected += 1
                    continue
            if mask_source == "Trained mask model":
                outputs = predict_masks_for_row(
                    row,
                    PROJECT_DATA,
                    model_path=selected_model_path,
                    model_bundle=segmentation_bundle,
                    central_width_fraction=float(central_width),
                    upper_y_range=(float(upper_start), float(upper_end)),
                    lower_y_range=(float(lower_start), float(lower_end)),
                    hydrogel_dilation_px=int(dilation_px),
                    min_area_px=int(min_area),
                    use_area_balancing=bool(use_area_balancing),
                )
                _save_mask_output_records(row, outputs, status="model_predicted")
            else:
                template, source = roi_template_source_for_row(row)
                tube_body_spec = template_to_tube_body_mask_spec(template) if template is not None else None
                outputs = process_auto_masks_for_row(
                    row,
                    PROJECT_DATA,
                    tube_body_spec,
                    threshold_factor=float(threshold_factor),
                    min_hydrogel_area_px=int(min_hydrogel_area),
                    central_width_fraction=float(central_width),
                    upper_y_range=(float(upper_start), float(upper_end)),
                    lower_y_range=(float(lower_start), float(lower_end)),
                    hydrogel_dilation_px=int(dilation_px),
                    min_area_px=int(min_area),
                    use_area_balancing=bool(use_area_balancing),
                )
                _save_mask_output_records(row, outputs, status="auto")
            if outputs["qc_flags"]:
                warnings += 1
            processed += 1
        message = f"Generated masks for {processed} tube(s); {warnings} tube(s) have QC flags."
        if skipped_protected:
            message += f" Skipped {skipped_protected} protected reviewed tube(s)."
        if archived_files:
            message += f" Archived {archived_files} previous mask/preview file(s)."
        st.success(message)
        st.rerun()

    if show_review:
        st.subheader("Mask Review")
        if selected_rows.empty:
            return
        review_rows = []
        sorted_review_rows = selected_rows.sort_values(["strip_uid", "tube_position"]).copy()
        for _, row in sorted_review_rows.iterrows():
            sample_id = str(row["sample_id"])
            summary = mask_record_summary(mask_records, sample_id)
            analysis_path = analysis_crop_path_for_sample(sample_id)
            overlay_path = mask_overlay_path_for_sample(sample_id)
            review_rows.append(
                {
                    "accept": False,
                    "exclude": False,
                    "manual_correction": False,
                    "sample_id": sample_id,
                    "tube_position": int(row.get("tube_position", 0)),
                    "role": str(row.get("role", "")),
                    "review_status": summary["review_status"],
                    "tube_body_status": summary["tube_body_status"],
                    "hydrogel_status": summary["hydrogel_status"],
                    "has_analysis_crop": analysis_path.exists(),
                    "has_overlay": overlay_path.exists(),
                    "strip_uid": str(row.get("strip_uid", "")),
                }
            )
        review_table = pd.DataFrame(review_rows)
        total_review = len(review_table)
        review_cols = st.columns(4)
        review_cols[0].metric("Review tubes", total_review)
        review_cols[1].metric("With overlays", int(review_table["has_overlay"].sum()) if not review_table.empty else 0)
        review_cols[2].metric("Accepted", int(review_table["review_status"].eq("accepted").sum()) if not review_table.empty else 0)
        review_cols[3].metric(
            "Needs correction",
            int(review_table["review_status"].isin(["needs_manual_correction", "difficult", "outdated"]).sum()) if not review_table.empty else 0,
        )

        st.markdown("**Batch preview**")
        gallery_cols = st.columns([1, 1, 1])
        # Review note: image preview is the slowest part of this page, so the default stays small.
        preview_page_size = int(gallery_cols[0].selectbox("Preview count", [4, 8, 12, 16, 24], index=0, key="mask_review_preview_count"))
        cards_per_row = int(gallery_cols[1].selectbox("Columns", [2, 3, 4], index=0, key="mask_review_preview_columns"))
        max_page = max(1, int(np.ceil(total_review / preview_page_size)))
        preview_page = int(gallery_cols[2].number_input("Page", min_value=1, max_value=max_page, value=1, step=1, key="mask_review_preview_page"))
        start = (preview_page - 1) * preview_page_size
        end = start + preview_page_size
        page_rows = review_table.iloc[start:end].copy()
        st.caption(
            f"Showing {len(page_rows)} of {total_review} selected tubes. "
            "Choose a review decision directly under each image, then apply the visible decisions."
        )

        visible_decisions = []
        for offset in range(0, len(page_rows), cards_per_row):
            row_cols = st.columns(cards_per_row)
            for col, (_, preview_row) in zip(row_cols, page_rows.iloc[offset:offset + cards_per_row].iterrows()):
                sample_id = str(preview_row["sample_id"])
                with col:
                    st.markdown(f"**pos{int(preview_row['tube_position']):02d}**")
                    st.caption(f"{sample_id}")
                    st.caption(f"Review: {preview_row['review_status']}")
                    image_cols = st.columns(2)
                    analysis_path = analysis_crop_path_for_sample(sample_id)
                    overlay_path = mask_overlay_path_for_sample(sample_id)
                    if analysis_path.exists():
                        image_cols[0].image(str(analysis_path), caption="Analysis crop", use_container_width=True)
                    else:
                        image_cols[0].warning("No crop")
                    if overlay_path.exists():
                        image_cols[1].image(str(overlay_path), caption="Hydrogel / valid-liquid overlay", use_container_width=True)
                    else:
                        image_cols[1].warning("No overlay")
                    decision = st.radio(
                        "Mask decision",
                        ["No change", "Accept", "Needs correction", "Exclude"],
                        index=0,
                        horizontal=True,
                        disabled=not overlay_path.exists(),
                        key=f"mask_card_decision_{sample_id}_{preview_page}",
                    )
                    visible_decisions.append(
                        {
                            "sample_id": sample_id,
                            "strip_uid": str(preview_row["strip_uid"]),
                            "decision": decision,
                            "has_overlay": bool(preview_row.get("has_overlay", False)),
                        }
                    )

        visible_action_cols = st.columns([1, 1, 2])
        if visible_action_cols[0].button(
            "Apply visible decisions",
            type="primary",
            disabled=not visible_decisions,
            key="apply_visible_mask_card_decisions",
        ):
            accepted = excluded = correction = updated = skipped = 0
            for decision_row in visible_decisions:
                decision = str(decision_row["decision"])
                if decision == "No change":
                    continue
                if not decision_row["has_overlay"]:
                    skipped += 1
                    continue
                sample_id = str(decision_row["sample_id"])
                strip_uid = str(decision_row["strip_uid"])
                if decision == "Accept":
                    updated += _update_existing_mask_status(sample_id, strip_uid, "accepted", "accepted")
                    accepted += 1
                elif decision == "Exclude":
                    updated += _update_existing_mask_status(sample_id, strip_uid, "excluded", "excluded")
                    excluded += 1
                elif decision == "Needs correction":
                    updated += _update_existing_mask_status(sample_id, strip_uid, "outdated", "needs_manual_correction")
                    correction += 1
            st.success(
                f"Applied visible decisions: {accepted} accepted, {excluded} excluded, "
                f"{correction} flagged for correction ({updated} mask record updates, {skipped} skipped)."
            )
            st.rerun()
        if visible_action_cols[1].button(
            "Refresh visible overlays",
            disabled=page_rows.empty,
            key="refresh_visible_hydrogel_liquid_overlays",
        ):
            from src.mask_analysis import compute_features_for_saved_masks

            refreshed = 0
            skipped = 0
            for _, preview_row in page_rows.iterrows():
                sample_id = str(preview_row["sample_id"])
                try:
                    compute_features_for_saved_masks(PROJECT_DATA, sample_id)
                    refreshed += 1
                except FileNotFoundError:
                    skipped += 1
            st.success(f"Refreshed hydrogel/valid-liquid overlays for {refreshed} tube(s). Skipped {skipped}.")
            st.rerun()
        visible_action_cols[2].caption(
            "Tip: use the card controls for visual triage. The table below is still available for larger bulk edits."
        )

        review_scope = st.radio(
            "Decision table scope",
            ["Displayed previews", "All selected tubes"],
            horizontal=True,
            key="mask_review_decision_scope",
        )
        decision_table = page_rows.copy() if review_scope == "Displayed previews" else review_table.copy()
        edited_review = st.data_editor(
            decision_table,
            hide_index=True,
            use_container_width=True,
            key=f"mask_review_batch_editor_{review_scope}",
            column_config={
                "accept": st.column_config.CheckboxColumn("Accept", default=False),
                "exclude": st.column_config.CheckboxColumn("Exclude", default=False),
                "manual_correction": st.column_config.CheckboxColumn("Needs correction", default=False),
                "sample_id": st.column_config.TextColumn("Sample ID", disabled=True),
                "tube_position": st.column_config.NumberColumn("Tube", disabled=True),
                "role": st.column_config.TextColumn("Role", disabled=True),
                "review_status": st.column_config.TextColumn("Status", disabled=True),
                "tube_body_status": st.column_config.TextColumn("Tube body", disabled=True),
                "hydrogel_status": st.column_config.TextColumn("Hydrogel", disabled=True),
                "has_analysis_crop": st.column_config.CheckboxColumn("Analysis crop", disabled=True),
                "has_overlay": st.column_config.CheckboxColumn("Overlay", disabled=True),
                "strip_uid": st.column_config.TextColumn("strip_uid", disabled=True),
            },
            disabled=[
                "sample_id",
                "tube_position",
                "role",
                "review_status",
                "tube_body_status",
                "hydrogel_status",
                "has_analysis_crop",
                "has_overlay",
                "strip_uid",
            ],
        )
        action_cols = st.columns(3)
        if action_cols[0].button("Apply checked decisions", type="primary", disabled=edited_review.empty):
            decision_cols = ["accept", "exclude", "manual_correction"]
            decision_counts = edited_review[decision_cols].fillna(False).astype(bool).sum(axis=1)
            conflicts = edited_review[decision_counts > 1]
            if not conflicts.empty:
                st.error("Each tube can have only one checked decision. Clear conflicting checks and try again.")
                st.dataframe(conflicts[["sample_id", *decision_cols]], use_container_width=True)
            else:
                accepted = excluded = correction = updated = 0
                for _, decision in edited_review.iterrows():
                    sample_id = str(decision["sample_id"])
                    strip_uid = str(decision["strip_uid"])
                    if bool(decision.get("accept", False)):
                        updated += _update_existing_mask_status(sample_id, strip_uid, "accepted", "accepted")
                        accepted += 1
                    elif bool(decision.get("exclude", False)):
                        updated += _update_existing_mask_status(sample_id, strip_uid, "excluded", "excluded")
                        excluded += 1
                    elif bool(decision.get("manual_correction", False)):
                        updated += _update_existing_mask_status(sample_id, strip_uid, "outdated", "needs_manual_correction")
                        correction += 1
                st.success(
                    f"Applied review decisions: {accepted} accepted, {excluded} excluded, "
                    f"{correction} flagged for correction ({updated} mask record updates)."
                )
                st.rerun()
        if action_cols[1].button("Accept displayed previews", disabled=page_rows.empty):
            updated = 0
            for _, preview_row in page_rows.iterrows():
                if bool(preview_row.get("has_overlay", False)):
                    updated += _update_existing_mask_status(
                        str(preview_row["sample_id"]),
                        str(preview_row["strip_uid"]),
                        "accepted",
                        "accepted",
                    )
            st.success(f"Accepted displayed previews ({updated} mask record updates).")
            st.rerun()

        correction_candidates = review_table[
            review_table["review_status"].isin(["needs_manual_correction", "difficult", "outdated"])
        ]["sample_id"].astype(str).tolist()
        all_sample_options = review_table["sample_id"].astype(str).tolist()
        correction_options = correction_candidates or all_sample_options
        with st.expander("Manual polygon correction", expanded=bool(correction_candidates)):
            if not correction_options:
                st.info("No selected tubes are available for correction.")
            else:
                selected_sample = st.selectbox(
                    "Tube to correct",
                    correction_options,
                    key="advanced_mask_review_correction_sample",
                )
                sample_row = selected_rows[selected_rows["sample_id"].astype(str) == selected_sample].iloc[0]
                analysis_path = analysis_crop_path_for_sample(selected_sample)
                overlay = mask_overlay_path_for_sample(selected_sample)
                preview_cols = st.columns(2)
                if analysis_path.exists():
                    preview_cols[0].image(str(analysis_path), caption="Analysis crop", use_container_width=True)
                else:
                    preview_cols[0].info("Generate masks first so the analysis crop exists.")
                if overlay.exists():
                    preview_cols[1].image(str(overlay), caption="Current hydrogel / valid-liquid overlay", use_container_width=True)
                else:
                    preview_cols[1].info("No mask overlay saved yet.")
                if analysis_path.exists():
                    edit_target = st.radio("Mask to edit", ["tube_body", "hydrogel"], horizontal=True, key="advanced_edit_target")
                    points = _draw_point_mask_editor(
                        f"Mark 4-8 points around the {edit_target.replace('_', ' ')} region, then save.",
                        analysis_path,
                        key=f"advanced_{selected_sample}_{edit_target}_canvas",
                    )
                    if points:
                        st.caption(f"Detected {len(points)} point(s).")
                    if st.button("Save corrected polygon mask", disabled=points is None or len(points) < 3):
                        _save_corrected_polygon_mask(selected_sample, str(sample_row["strip_uid"]), edit_target, points)
                        st.success(f"Saved manually corrected {edit_target} mask. Recompute mask-based features/scores for this tube.")
                        st.rerun()

    if not show_feature_scoring:
        st.caption("Feature calculation and score plots are available after tube annotation on the Score page.")
        return

    st.subheader("Scores")
    st.markdown(
        """
        **Default scores**
        - `valid_liquid_blue_density`: mean blue-excess signal inside the valid liquid mask. Higher values indicate stronger blue dye in liquid.
        - `liquid_blue_p90`: 90th percentile of blue-excess signal inside the valid liquid mask. This highlights strong blue regions without using raw total intensity.
        - `release_retention_ratio`: valid-liquid blue density divided by hydrogel blue density. Higher values indicate more dye released into liquid relative to retained hydrogel signal.
        """
    )
    compute_cols = st.columns(2)
    compute_features_clicked = compute_cols[0].button("Compute mask-based features for selected tubes", disabled=selected_rows.empty)
    compute_scores_clicked = compute_cols[1].button("Compute mask-based scores for selected tubes", disabled=selected_rows.empty)
    if compute_features_clicked or compute_scores_clicked:
        summary = compute_mask_features_and_scores_for_rows(
            selected_rows,
            central_width_fraction=float(central_width),
            upper_y_range=(float(upper_start), float(upper_end)),
            lower_y_range=(float(lower_start), float(lower_end)),
            hydrogel_dilation_px=int(dilation_px),
            min_area_px=int(min_area),
            use_area_balancing=bool(use_area_balancing),
            write_scores=compute_scores_clicked,
        )
        if compute_scores_clicked:
            st.success(
                f"Computed mask-based features for {summary['computed']} tube(s) and scores for {summary['scored']} tube(s). "
                f"Skipped {summary['skipped']} tube(s) without analysis crops."
            )
        else:
            st.success(
                f"Computed mask-based features for {summary['computed']} tube(s). "
                f"Skipped {summary['skipped']} tube(s) without analysis crops."
            )
        st.rerun()

    mask_features = load_mask_features(DB_PATH)
    mask_scores = load_mask_scores(DB_PATH)
    if not mask_scores.empty:
        st.subheader("Mask-Based Feature Scores")
        joined = mask_scores.merge(mask_features, on="sample_id", how="left", suffixes=("", "_feature"))
        joined = joined[joined["sample_id"].astype(str).isin(selected_sample_ids)]
        plot_table = selected_manifest.merge(joined, on="sample_id", how="inner", suffixes=("", "_mask"))
        critical_scores = [
            ("valid_liquid_blue_density", "Valid liquid blue density"),
            ("liquid_blue_p90", "Liquid blue p90"),
            ("release_retention_ratio", "Release retention ratio"),
        ]
        st.caption("Default plots use the three main mask-derived scores. Detailed per-sample tables are hidden below.")
        for score_col, score_label in critical_scores:
            if score_col not in joined.columns:
                continue
            st.markdown(f"**{score_label}**")
            plot_cols = st.columns(2)
            plot_jobs = [
                (
                    "Target On/Off",
                    plot_target_onoff_score,
                    PLOT_DIR / f"{score_col}_target_onoff.png",
                    plot_cols[0],
                ),
                (
                    "Concentration",
                    plot_score_by_concentration,
                    PLOT_DIR / f"{score_col}_by_concentration.png",
                    plot_cols[1],
                ),
            ]
            for label, func, path, col in plot_jobs:
                output = func(plot_table, path, score_col=score_col)
                if output:
                    col.image(output, caption=f"{score_label}: {label}", use_container_width=True)
                else:
                    col.info(f"Not enough data for {label.lower()} plot.")

        feature_groups = {
            "Liquid-only features": [
                "valid_liquid_blue_density",
                "liquid_B_ratio",
                "liquid_blue_area_fraction",
                "liquid_deltaE_vs_NTC",
                "liquid_blue_p50",
                "liquid_blue_p75",
                "liquid_blue_p90",
            ],
            "Hydrogel-referenced color features": [
                "hydrogel_blue_density",
                "release_retention_ratio",
                "log_release_retention_ratio",
                "liquid_blue_fraction",
            ],
            "Area-matched liquid-vs-hydrogel features": [
                "area_matched_liquid_blue_density",
                "area_matched_liquid_hydrogel_blue_ratio",
                "area_matched_liquid_B_ratio",
                "hydrogel_B_ratio",
                "area_matched_liquid_minus_hydrogel_B_ratio",
                "deltaE_area_matched_liquid_vs_hydrogel",
            ],
        }
        with st.expander("Show detailed per-sample mask feature tables"):
            default_score_columns = [
                column
                for column in ["sample_id", "valid_liquid_blue_density", "liquid_blue_p90", "release_retention_ratio"]
                if column in joined.columns
            ]
            if len(default_score_columns) > 1:
                st.markdown("**Default score summary**")
                st.dataframe(joined[default_score_columns], use_container_width=True)
            for group_name, group_columns in feature_groups.items():
                display_columns = ["sample_id", *[column for column in group_columns if column in joined.columns]]
                if len(display_columns) <= 1:
                    continue
                st.markdown(f"**{group_name}**")
                st.dataframe(joined[display_columns], use_container_width=True)

        with st.expander("Show full mask feature and score table"):
            st.dataframe(joined, use_container_width=True)
        with st.expander("Score explanations and equations"):
            st.markdown(
                """
                Let `blue_excess = max(0, B - (R + G) / 2)` and `eps` be a tiny number to avoid division by zero.

                **Liquid-only features**
                - `valid_liquid_blue_density = sum(blue_excess in valid_liquid_mask) / area(valid_liquid_mask)`.
                - `liquid_B_ratio = mean(B) / (mean(R) + mean(G) + mean(B))` in the valid liquid mask.
                - `liquid_blue_area_fraction = blue-positive liquid pixels / valid_liquid_area`, where blue-positive pixels exceed a local liquid threshold.
                - `liquid_deltaE_vs_NTC = LAB color distance between the sample liquid and the same-strip NTC liquid mean`.
                - `liquid_blue_p50`, `liquid_blue_p75`, `liquid_blue_p90` are the 50th, 75th, and 90th percentiles of `blue_excess` in the valid liquid mask.
                - `liquid_HSV_S_mean` and `liquid_LAB_B_mean` are mean saturation and LAB-B color values in valid liquid when available.

                **Hydrogel-referenced color features**
                - `hydrogel_blue_density = sum(blue_excess in hydrogel_mask) / area(hydrogel_mask)`.
                - `release_retention_ratio = valid_liquid_blue_density / (hydrogel_blue_density + eps)`.
                - `log_release_retention_ratio = log10((valid_liquid_blue_density + eps) / (hydrogel_blue_density + eps))`.
                - `liquid_blue_fraction = liquid_blue_signal / (liquid_blue_signal + hydrogel_blue_signal + eps)`.

                **Area-matched liquid-vs-hydrogel features**
                - `area_matched_liquid_blue_density = sum(blue_excess in area_matched_liquid_mask) / area(area_matched_liquid_mask)`.
                - `area_matched_liquid_hydrogel_blue_ratio = area_matched_liquid_blue_density / (hydrogel_blue_density + eps)`.
                - `area_matched_liquid_B_ratio = mean(B)/(mean(R)+mean(G)+mean(B))` in the area-matched liquid mask.
                - `hydrogel_B_ratio = mean(B)/(mean(R)+mean(G)+mean(B))` in the hydrogel mask.
                - `area_matched_liquid_minus_hydrogel_B_ratio = area_matched_liquid_B_ratio - hydrogel_B_ratio`.
                - `deltaE_area_matched_liquid_vs_hydrogel = LAB color distance between area-matched liquid and hydrogel pixels`.

                **Composite scores**
                - `liquid_only_composite_score`: average of same-strip normalized liquid-only feature components.
                - `hydrogel_referenced_release_score`: average of same-strip normalized hydrogel-referenced components.
                - `combined_liquid_release_score`: average of `liquid_only_composite_score` and `hydrogel_referenced_release_score`.

                **Legacy mask scores kept for comparison**
                - `mask_based_release_score = upper_blue_density / (upper_blue_density + lower_blue_density + eps)`.
                - `area_balanced_release_score = balanced_upper_blue_density / (balanced_upper_blue_density + balanced_lower_blue_density + eps)`.
                - `upper_lower_density_ratio = upper_blue_density / (lower_blue_density + eps)`.

                Hydrogel geometry values such as area fraction, centroid, and extent are QC/context only and should not be used as diagnostic classifier inputs.
                """
            )

    st.subheader("Export Segmentation Training Dataset")
    st.caption("Exports only masks whose mask_status or annotation_status is accepted/manually_corrected.")
    if st.button("Export segmentation training dataset"):
        from src.mask_analysis import export_segmentation_dataset

        export_dir = REPORT_DIR / f"segmentation_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        dataset_dir = export_segmentation_dataset(PROJECT_DATA, load_mask_records(DB_PATH), manifest, export_dir)
        zip_base = shutil.make_archive(str(dataset_dir), "zip", root_dir=dataset_dir)
        st.success(f"Exported segmentation dataset: {zip_base}")
        st.download_button(
            "Download segmentation dataset ZIP",
            data=Path(zip_base).read_bytes(),
            file_name=Path(zip_base).name,
            mime="application/zip",
        )


def page_training(workflow_type: str = "mask_based") -> None:
    is_mask_workflow = workflow_type == "mask_based"
    page_header("Models" if is_mask_workflow else "Legacy Models")
    st.write(
        "Train only after enough independent calibration strips exist. This page uses grouped validation and feature-based ML; CNN models are intentionally disabled."
    )
    if is_mask_workflow:
        st.info(
            "Default training task: Target On/Off classification using mask-based liquid-only and hydrogel-referenced image features. "
            "Hydrogel geometry/position QC columns are not classifier inputs. Concentration regression is not part of this workflow. "
            "Clinical Sample rows are excluded from training and are reserved for prediction."
        )
    else:
        st.info(
            "Legacy baseline: Target On/Off classification using the older rectangular manual ROI features and scores. "
            "Use this only for comparison or backward compatibility."
        )

    manifest = load_manifest(MANIFEST_PATH)
    if manifest.empty:
        st.info("No annotated tubes are available for training yet.")
        return
    table = manifest.copy()
    include_mask_features = is_mask_workflow
    feature_set_name = "mask_based_liquid_hydrogel_features" if is_mask_workflow else "legacy_manual_roi_features"

    if is_mask_workflow:
        mask_features = load_mask_features(DB_PATH)
        if mask_features.empty:
            st.info("Run Score first so mask feature rows are available.")
            return
        if "feature_status" in mask_features.columns:
            mask_features = mask_features[mask_features["feature_status"].fillna("computed").astype(str) == "computed"].copy()
        mask_feature_columns = [column for column in mask_features.columns if column == "sample_id" or column not in table.columns]
        table = table.merge(mask_features[mask_feature_columns], on="sample_id", how="inner")
        mask_scores = load_mask_scores(DB_PATH)
        if not mask_scores.empty:
            mask_score_columns = [column for column in mask_scores.columns if column == "sample_id" or column not in table.columns]
            table = table.merge(mask_scores[mask_score_columns], on="sample_id", how="left")
        table = apply_mask_composite_scores(table)
        st.caption(
            f"Loaded {len(mask_feature_columns) - 1} mask-based measurement column(s) plus mask composite scores. "
            "Classifier inputs are selected below."
        )
    else:
        if not FEATURE_CSV.exists() or not SCORE_CSV.exists():
            st.info("Run Legacy Manual ROI Feature Extraction first.")
            return
        features = pd.read_csv(FEATURE_CSV)
        scores = pd.read_csv(SCORE_CSV)
        table = merge_feature_score_tables(features, scores)
    labeled = labeled_training_rows(table)
    if labeled.empty:
        st.info("No labeled training rows are available.")
        return
    if "role" in table.columns:
        clinical_rows = int(table["role"].fillna("").astype(str).str.strip().eq("Clinical Sample").sum())
        if clinical_rows:
            st.caption(
                f"Training selector excludes {clinical_rows} Clinical Sample row(s). "
                "Only non-clinical labeled controls/standards are used to fit the model."
            )

    strip_options = strip_options_from_frame(labeled)
    selected_strip_uids = strip_checkbox_selector(
        "Training strips",
        strip_options,
        "training_strip_select",
    )
    labeled = filter_by_strip_uids(labeled, selected_strip_uids) if selected_strip_uids else labeled.iloc[0:0].copy()

    group_options = [column for column in ["strip_uid", "set_id", "group_id", "date"] if column in labeled.columns]
    if not group_options:
        group_options = ["strip_uid"]
    group_col = st.selectbox("Grouped validation column", group_options, index=0)
    min_groups = st.number_input("Minimum independent groups required", min_value=3, max_value=20, value=3, step=1)
    ready, messages = training_readiness(labeled, group_col=group_col, min_groups=int(min_groups), min_per_class=3)
    if not ready:
        st.warning("Current dataset is suitable for pipeline testing but not final model training.")
    st.caption("Recommendation: collect about 10 replicate strips or more before treating any model as final.")
    for message in messages:
        st.warning(message)

    strip_label_map = dict(zip(strip_options["strip_uid"].astype(str), strip_options["label"].astype(str)))
    sample_select_table = labeled.copy()
    sample_select_table["use"] = True
    sample_select_table["strip_label"] = sample_select_table.get("strip_uid", pd.Series("", index=sample_select_table.index)).astype(str).map(strip_label_map).fillna("")
    sample_columns = [
        column
        for column in ["use", "sample_id", "strip_label", "tube_position", "role", "target_label", group_col]
        if column in sample_select_table.columns
    ]
    edited_samples = st.data_editor(
        sample_select_table[sample_columns],
        hide_index=True,
        use_container_width=True,
        key=f"training_sample_selector_{group_col}",
        column_config={
            "use": st.column_config.CheckboxColumn("Use", default=True),
            "sample_id": st.column_config.TextColumn("Sample ID", disabled=True),
            "strip_label": st.column_config.TextColumn("Strip", disabled=True),
            "target_label": st.column_config.NumberColumn("Target", disabled=True),
        },
    )
    selected_sample_ids = edited_samples.loc[edited_samples["use"], "sample_id"].astype(str).tolist()
    selected_rows = labeled[labeled["sample_id"].isin(selected_sample_ids)].copy()
    selected_label_counts = selected_rows["target_label"].value_counts()
    selected_group_count = selected_rows[group_col].nunique() if group_col in selected_rows.columns else 0
    count_cols = st.columns(4)
    count_cols[0].metric("Selected samples", f"{len(selected_sample_ids)} / {len(labeled)}")
    count_cols[1].metric("No target", int(selected_label_counts.get(0, 0)))
    count_cols[2].metric("Target", int(selected_label_counts.get(1, 0)))
    count_cols[3].metric(f"{group_col} groups", int(selected_group_count))
    if selected_rows["target_label"].nunique() < 2:
        st.warning("Select at least one No target row and one Target row for Target On/Off training.")

    st.subheader("Model Settings")
    training_feature_columns = None
    logistic_top_feature_count = None
    force_logistic_regression = is_mask_workflow
    logistic_only = is_mask_workflow
    if is_mask_workflow:
        feature_set_choice = st.radio(
            "Classifier feature set",
            ["Logistic top-impact features", "Reduced interpretable panel", "All eligible numeric features"],
            index=0,
            help=(
                "The top-impact option first ranks diagnostic features by logistic-regression coefficient magnitude, "
                "then fits the final active logistic model using only the selected top features."
            ),
        )
        if feature_set_choice == "Logistic top-impact features":
            logistic_top_feature_count = int(
                st.number_input(
                    "Top coefficient-ranked features for final logistic model",
                    min_value=10,
                    max_value=12,
                    value=12,
                    step=1,
                    help=(
                        "The model first fits logistic regression to the diagnostic feature pool, ranks features by "
                        "absolute standardized coefficient, then retrains the final logistic model on this many features."
                    ),
                )
            )
            training_feature_columns = MASK_LOGISTIC_TOP_FEATURE_POOL
            feature_set_name = f"mask_logistic_top_{logistic_top_feature_count}_impact_features"
            available_training_features = candidate_feature_columns(labeled, training_feature_columns)
            missing_training_features = unavailable_feature_columns(labeled, training_feature_columns)
            st.caption(
                f"Logistic coefficient-selection pool: {len(available_training_features)} / "
                f"{len(training_feature_columns)} diagnostic feature(s) available. "
                f"The final model will use the top {logistic_top_feature_count}."
            )
            st.dataframe(
                pd.DataFrame({"candidate_feature": available_training_features}),
                use_container_width=True,
                hide_index=True,
            )
            if missing_training_features:
                st.warning(
                    "Some logistic-selection candidate features are unavailable and will be skipped: "
                    + ", ".join(missing_training_features)
                )
        elif feature_set_choice == "Reduced interpretable panel":
            training_feature_columns = MASK_REDUCED_FEATURE_COLUMNS
            feature_set_name = "mask_reduced_interpretable_features"
            available_training_features = candidate_feature_columns(labeled, training_feature_columns)
            missing_training_features = unavailable_feature_columns(labeled, training_feature_columns)
            st.caption(
                f"Reduced classifier panel: {len(available_training_features)} / "
                f"{len(training_feature_columns)} feature(s) available."
            )
            st.dataframe(
                pd.DataFrame({"feature": available_training_features}),
                use_container_width=True,
                hide_index=True,
            )
            if missing_training_features:
                st.warning(
                    "Some reduced-panel features are unavailable and will be skipped: "
                    + ", ".join(missing_training_features)
                )
        else:
            feature_set_name = "mask_based_all_eligible_numeric_features"
            available_training_features = candidate_feature_columns(labeled)
            st.caption(
                f"Full logistic classifier pool: {len(available_training_features)} eligible numeric feature(s). "
                "No coefficient pre-selection will be applied."
            )
            with st.expander("Show full classifier input pool"):
                st.dataframe(
                    pd.DataFrame({"feature": available_training_features}),
                    use_container_width=True,
                    hide_index=True,
                )
    else:
        available_training_features = candidate_feature_columns(labeled)

    if logistic_only:
        random_forest_max_depth = None
        st.caption(
            "Final active classifier: StandardScaler + LogisticRegression. "
            "Random forest and SVM are not trained for this mask-based model."
        )
    else:
        depth_cols = st.columns(2)
        rf_depth_choice = depth_cols[0].number_input(
            "Random forest max depth",
            min_value=2,
            max_value=100,
            value=18,
            step=1,
            help="Larger values allow more complex trees. Use conservative depths for small pilot datasets.",
        )
        use_unlimited_rf_depth = depth_cols[1].checkbox(
            "Use unlimited random forest depth",
            value=False,
            help="Allows trees to grow until other stopping rules are reached. This can overfit small datasets.",
        )
        random_forest_max_depth = None if use_unlimited_rf_depth else int(rf_depth_choice)

    lower = 0.4
    upper = 0.6
    st.caption(
        "Clinical Positive / Negative / Borderline probability cutoffs are adjusted on the Predict page. "
        "The saved model bundle keeps defaults of Negative <= 0.4, Borderline 0.4-0.6, Positive >= 0.6."
    )

    train_disabled = (
        not ready
        or len(selected_sample_ids) == 0
        or selected_rows["target_label"].nunique() < 2
        or len(available_training_features) == 0
    )
    if st.button("Train feature-based ML models", type="primary", disabled=train_disabled):
        report = train_feature_models(
            labeled,
            selected_sample_ids,
            group_col=group_col,
            output_dir=MODEL_DIR,
            lower_probability_threshold=lower,
            upper_probability_threshold=upper,
            random_forest_max_depth=random_forest_max_depth,
            workflow_type=workflow_type,
            feature_columns=training_feature_columns,
            feature_set_name=feature_set_name,
            logistic_top_feature_count=logistic_top_feature_count,
            force_logistic_regression=force_logistic_regression,
            logistic_only=logistic_only,
        )
        training_id = db_save_training_run(
            DB_PATH,
            model_type="Target On/Off feature-based ML",
            workflow_type=workflow_type,
            feature_set_name=feature_set_name,
            feature_columns=report.get("feature_columns", []),
            target_column="target_label",
            validation_method="grouped_cross_validation",
            group_column=group_col,
            metrics=report.get("metrics", {}),
            selected_strip_uids=selected_strip_uids,
            notes="Concentration response is not used as the main image-based prediction task.",
        )
        db_save_model_record(
            DB_PATH,
            training_id=training_id,
            model_type=report.get("best_model_name", "feature-based ML"),
            workflow_type=workflow_type,
            feature_set_name=feature_set_name,
            selected_features=report.get("feature_columns", []),
            model_path=report.get("model_path", ""),
            selected_features_path=report.get("selected_features_path", ""),
            training_report_path=report.get("training_report_html", report.get("model_path", "")),
            is_active=True,
            project_root=PROJECT_DATA,
        )
        st.success(f"Saved model bundle to {report['model_path']}")
        st.subheader("Target On/Off Metrics")
        metric_rows = []
        for model_name, model_metrics in report["metrics"].items():
            metric_rows.append(
                {
                    "model": model_name,
                    "ROC-AUC": model_metrics.get("roc_auc"),
                    "PR-AUC": model_metrics.get("pr_auc"),
                    "sensitivity": model_metrics.get("sensitivity"),
                    "specificity": model_metrics.get("specificity"),
                    "precision": model_metrics.get("precision"),
                    "F1": model_metrics.get("f1"),
                    "accuracy": model_metrics.get("accuracy"),
                    "decision cutoff used for metrics": model_metrics.get(
                        "threshold",
                        model_metrics.get("classification_threshold"),
                    ),
                    "cutoff meaning": (
                        f"{model_metrics.get('score_column', 'score')} >= cutoff means Target"
                        if model_metrics.get("score_column")
                        else "positive probability >= 0.5 means Target"
                    ),
                    "validation": model_metrics.get("validation_method", "grouped_cross_validation"),
                    "confusion_matrix [[TN, FP], [FN, TP]]": model_metrics.get("confusion_matrix"),
                }
        )
        st.dataframe(pd.DataFrame(metric_rows), use_container_width=True)
        st.caption(
            "For threshold rows, the cutoff is a score cutoff. For logistic regression, random forest, and SVM, "
            "0.5 is only the probability cutoff used to calculate validation metrics."
        )
        st.caption(f"Persistent training report folder: `{report.get('run_dir', MODEL_DIR)}`")
        if report.get("training_report_html"):
            st.caption(f"Training report HTML: `{report['training_report_html']}`")
        st.json(report["metrics"])
        logistic_paths = report.get("logistic_explanation_paths", {})
        logistic_csv = logistic_paths.get("logistic_coefficients_csv", "")
        if is_existing_path(logistic_csv):
            st.subheader("Logistic Regression Coefficients")
            st.dataframe(pd.read_csv(logistic_csv), use_container_width=True)
            st.caption(
                "Positive coefficients push toward Target/Positive. Negative coefficients push toward No target/Negative."
            )
        composite_weights_path = report.get("composite_weights_path", "")
        if is_existing_path(composite_weights_path):
            st.subheader("Composite Score Feature Weights")
            st.dataframe(pd.read_csv(composite_weights_path), use_container_width=True)
        composite_scores_path = report.get("composite_scores_path", "")
        if is_existing_path(composite_scores_path):
            st.subheader("Per-Sample Composite Scores")
            composite_scores = pd.read_csv(composite_scores_path)
            st.dataframe(composite_scores, use_container_width=True)
            st.caption(f"Saved composite score table: `{composite_scores_path}`")
        learning_logs = report.get("learning_log_paths", {})
        if learning_logs.get("learning_log_txt"):
            st.caption(f"Learning log: `{learning_logs['learning_log_txt']}`")
        for key, path in report.get("plot_paths", {}).items():
            if is_existing_path(path):
                st.image(path, caption=key.replace("_", " ").title(), use_container_width=True)
        for key, path in report.get("feature_importance_paths", {}).items():
            if key.endswith("_csv") and is_existing_path(path):
                st.caption(f"Random forest feature importance CSV: `{path}`")


def page_predict_clinical_strip() -> None:
    page_header("Predict")
    st.write(
        "Clinical prediction is self-contained here: image setup, color correction, tube crops, masks, clinical roles, "
        "mask-based scores, and final calls all run on this page."
    )
    current_model_path = active_model_path()
    if not current_model_path.exists():
        st.warning("No saved model found yet. You can still crop and score this strip, but final calls require a trained model.")

    existing_strips = strip_options_from_crop_metadata()
    source_options = ["Upload/register new clinical strip"]
    if not existing_strips.empty:
        source_options.extend(["Use existing registered strip", "Use multiple registered strips"])
    source_mode = st.radio(
        "Clinical strip source",
        source_options,
        index=1 if len(source_options) > 1 else 0,
        horizontal=True,
    )

    current = None
    if source_mode == "Use multiple registered strips":
        batch_prediction_section(existing_strips)
        return
    if source_mode == "Use existing registered strip":
        selected_existing = select_registered_strip("Clinical registered strip")
        if selected_existing:
            current = selected_existing
            st.session_state.current_strip = current
    else:
        registered = register_strip_ui("predict")
        current = registered or st.session_state.get("current_strip")

    if not current:
        return

    date_value = current["date"]
    group_id = current.get("group_id", "default_group")
    set_id = current["set_id"]
    strip_id = current["strip_id"]
    strip_uid = current.get("strip_uid", strip_uid_for(date_value, group_id, set_id, strip_id))
    crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
    if crop_rows.empty:
        return
    image_path = image_path_from_crop_rows(crop_rows)
    if image_path is None:
        return

    has_saved_crops = bool(crop_rows.get("crop_image_path", pd.Series(dtype=str)).map(is_existing_path).any())
    st.subheader("1. Image and Crops")
    setup_cols = st.columns([1, 3])
    setup_cols[0].metric("Saved crops", int(crop_rows.get("crop_image_path", pd.Series(dtype=str)).map(is_existing_path).sum()))
    show_setup = setup_cols[1].checkbox(
        "Show color correction and crop tools",
        value=not has_saved_crops,
        key=f"predict_show_setup_{strip_uid}",
    )
    if show_setup:
        color_brightness_correction_section(date_value, set_id, strip_id, crop_rows, group_id=group_id, strip_uid=strip_uid)
        crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
        image_path = image_path_from_crop_rows(crop_rows)
        if crop_rows.empty or image_path is None:
            return
        tube_crop_review_section(
            date_value,
            set_id,
            strip_id,
            crop_rows,
            group_id=group_id,
            strip_uid=strip_uid,
            allow_auto_detection=False,
        )
        crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
    else:
        st.caption("Image setup tools are hidden. Open this section only when color correction or crop boxes need changes.")

    if crop_rows.empty or not crop_rows.get("crop_image_path", pd.Series(dtype=str)).map(is_existing_path).any():
        st.info("Save fixed-size tube crops before assigning roles or running clinical prediction.")
        return

    st.subheader("2. Clinical Roles")
    edited = crop_rows[["tube_position", "x", "y", "w", "h", "exclude", "bottom_trim_fraction", "source"]].copy()
    show_crops_table = st.checkbox(
        "Show crop metadata table",
        value=False,
        key=f"predict_show_crop_table_{strip_uid}",
    )
    if show_crops_table:
        st.dataframe(edited, hide_index=True, use_container_width=True)
    prediction_sample_ids = [
        sample_id_for(
            date_value,
            set_id,
            strip_id,
            int(row["tube_position"]),
            group_id=group_id,
            strip_uid=strip_uid,
        )
        for _, row in crop_rows.sort_values("tube_position").iterrows()
    ]
    role_rows = []
    show_role_editor = st.checkbox(
        "Show clinical role editor",
        value=True,
        key=f"predict_show_roles_{strip_uid}",
    )
    prediction_role_options = [role for role in ROLES if role != "Strong Positive Control"]
    role_columns = st.columns(4) if show_role_editor else []
    for _, row in edited.sort_values("tube_position").iterrows():
        position = int(row["tube_position"])
        default_role = default_prediction_role(position, row)
        role_key = f"predict_role_{strip_uid}_{position}"
        if st.session_state.get(role_key) == "Strong Positive Control":
            st.session_state[role_key] = "Standard / Calibration"
        if show_role_editor:
            with role_columns[(position - 1) % 4]:
                st.markdown(f"**pos{position:02d}**")
                role = st.selectbox(
                    "Role",
                    prediction_role_options,
                    index=prediction_role_options.index(default_role),
                    key=role_key,
                )
                sample_name = st.text_input("Sample", value=f"tube_{position:02d}", key=f"predict_sample_{strip_uid}_{position}")
                notes = st.text_input("Notes", value="", key=f"predict_notes_{strip_uid}_{position}")
        else:
            role = st.session_state.get(role_key, default_role)
            if role == "Strong Positive Control":
                role = "Standard / Calibration"
            sample_name = st.session_state.get(f"predict_sample_{strip_uid}_{position}", f"tube_{position:02d}")
            notes = st.session_state.get(f"predict_notes_{strip_uid}_{position}", "")
        role_rows.append({"tube_position": position, "role": role, "sample_name": sample_name, "notes": notes})

    mask_rows = clinical_mask_rows_from_crops(crop_rows, date_value, group_id, set_id, strip_id, strip_uid, role_rows)
    active_prediction_ids = mask_rows[~mask_rows.apply(row_is_excluded, axis=1)]["sample_id"].astype(str).tolist()
    mask_status = mask_readiness_for_sample_ids(active_prediction_ids)
    st.subheader("3. Masking")
    mask_summary_cols = st.columns(5)
    mask_summary_cols[0].metric("Tubes", mask_status["total"])
    mask_summary_cols[1].metric("Masked", mask_status["with_required_masks"])
    mask_summary_cols[2].metric("Reviewed", mask_status["reviewed"])
    mask_summary_cols[3].metric("Features", mask_status["with_features"])
    mask_summary_cols[4].metric("Scores", mask_status["with_scores"])
    needs_mask_attention = bool(mask_status["missing_masks"] or mask_status["unreviewed"])
    show_masking = st.checkbox(
        "Show mask generation and review",
        value=needs_mask_attention,
        key=f"predict_show_masking_{strip_uid}",
    )
    clinical_mask_settings = {
        "central_width_fraction": 0.50,
        "upper_y_range": (0.30, 0.50),
        "lower_y_range": (0.55, 0.75),
        "hydrogel_dilation_px": 8,
        "min_area_px": 200,
        "use_area_balancing": True,
    }
    if show_masking:
        clinical_mask_settings = clinical_mask_workflow_section(mask_rows, strip_uid)
        mask_status = mask_readiness_for_sample_ids(active_prediction_ids)
    else:
        if mask_status["missing_masks"]:
            st.warning(f"{len(mask_status['missing_masks'])} tube(s) still need tube-body/hydrogel masks.")
        elif mask_status["unreviewed"]:
            st.info(f"{len(mask_status['unreviewed'])} tube(s) have masks that have not been accepted or corrected yet.")
        elif mask_status["missing_features"] or mask_status["missing_scores"]:
            st.info("Masks are ready. Predict can compute or refresh mask-based features and scores when you run prediction.")
        else:
            st.success("Masks, mask features, and mask scores are ready for this strip.")

    st.subheader("4. Prediction")
    show_prediction_controls = st.checkbox(
        "Show model and threshold settings",
        value=True,
        key=f"predict_show_controls_{strip_uid}",
    )
    prediction_model_choice = "threshold_model"
    current_model_path = active_model_path()
    model_preview = None
    mode_labels = {
        "blue_release_threshold": "Blue-release threshold",
        "composite_score_threshold": "Composite score threshold",
        "mask_based_release_threshold": "Mask-based release threshold",
        "liquid_only_composite_score_threshold": "Liquid-only composite threshold",
        "hydrogel_referenced_release_score_threshold": "Hydrogel-referenced release threshold",
        "combined_liquid_release_score_threshold": "Combined liquid-release threshold",
        "threshold_model": "Threshold model",
        "logistic_regression": "Logistic regression",
        "random_forest": "Random forest",
        "svm": "SVM",
    }
    if current_model_path.exists():
        model_preview = load_model_bundle(current_model_path)
        available_modes = available_prediction_modes(model_preview)
        if model_preview.get("workflow_type") == "mask_based" or ({str(column) for column in model_preview.get("feature_columns", [])} & MASK_PIPELINE_COLUMNS):
            available_modes = [
                mode
                for mode in available_modes
                if mode in MASK_PREDICTION_MODES or mode in {"logistic_regression", "random_forest", "svm"}
            ]
        if not available_modes:
            st.error("The active model does not expose any mask-based prediction modes. Rebuild or reactivate a mask-based model.")
            return
        mask_mode_priority = [
            "logistic_regression",
            "combined_liquid_release_score_threshold",
            "hydrogel_referenced_release_score_threshold",
            "liquid_only_composite_score_threshold",
            "mask_based_release_threshold",
            "random_forest",
            "svm",
            "blue_release_threshold",
            "threshold_model",
        ]
        default_mode = next(
            (mode for mode in mask_mode_priority if mode in available_modes),
            model_preview.get("best_model_name", available_modes[0]),
        )
        default_index = available_modes.index(default_mode) if default_mode in available_modes else 0
        prediction_model_choice = available_modes[default_index]
        if show_prediction_controls:
            prediction_model_choice = st.selectbox(
                "Prediction model",
                available_modes,
                index=default_index,
                format_func=lambda value: mode_labels.get(value, value),
                help="Mask-based modes are preferred for the current pipeline. Legacy blue-release/manual ROI modes remain available for comparison.",
            )
        else:
            st.caption(f"Using `{mode_labels.get(prediction_model_choice, prediction_model_choice)}`. Show settings to change it.")
        normalized_prediction_model_choice = normalize_mask_prediction_mode(model_preview, prediction_model_choice)
        if normalized_prediction_model_choice != prediction_model_choice:
            st.caption(
                f"`{prediction_model_choice}` is an older generic threshold alias. "
                f"Predict will use `{normalized_prediction_model_choice}` for this mask-based model."
            )
            prediction_model_choice = normalized_prediction_model_choice
        if prediction_model_choice in {
            "blue_release_threshold",
            "composite_score_threshold",
            "mask_based_release_threshold",
            "liquid_only_composite_score_threshold",
            "hydrogel_referenced_release_score_threshold",
            "combined_liquid_release_score_threshold",
            "threshold_model",
        }:
            threshold_info = model_preview.get(prediction_model_choice, model_preview.get("threshold_model", {}))
            st.caption(
                f"Threshold mode uses `{threshold_info.get('score_column', 'normalized_score')}` "
                f"with cutoff {float(threshold_info.get('threshold', 0.5)):.4g}."
            )

    if show_prediction_controls:
        lower = probability_threshold_slider("Negative / Borderline probability threshold", "predict_lower", 0.4)
        upper = probability_threshold_slider("Borderline / Positive probability threshold", "predict_upper", 0.6)
    else:
        lower = float(st.session_state.get("predict_lower", 0.4))
        upper = float(st.session_state.get("predict_upper", 0.6))

    if st.button("Run clinical prediction", type="primary"):
        updated = edited.copy()
        for column in ["strip_uid", "date", "group_id", "set_id", "strip_id", "raw_image_path", "corrected_image_path", "reaction_time_min", "reference_used", "reference_roi"]:
            updated[column] = crop_rows.iloc[0].get(column, "")
        cropped = crop_all_tubes(
            image_path,
            updated,
            CROPS_DIR,
            date_token(date_value),
            set_id,
            strip_id,
            group_id=group_id,
            strip_uid=strip_uid,
            margin_px=8,
        )
        upsert_crop_metadata(cropped[CROP_METADATA_COLUMNS])

        role_df = pd.DataFrame(role_rows)
        templates = load_all_roi_templates()
        rows = []
        for _, crop_row in cropped.iterrows():
            position = int(crop_row["tube_position"])
            role_row = role_df[role_df["tube_position"] == position].iloc[0]
            tube_roi_id = roi_template_id_for_tube(date_value, set_id, strip_id, position, group_id=group_id, strip_uid=strip_uid)
            roi_template_id = (
                tube_roi_id
                if has_required_rois(get_template_by_id(templates, tube_roi_id))
                else roi_template_id_for_strip(date_value, set_id, strip_id, group_id=group_id, strip_uid=strip_uid)
            )
            rows.append(
                build_manifest_row(
                    strip_uid=strip_uid,
                    date=date_value,
                    group_id=group_id,
                    set_id=set_id,
                    strip_id=strip_id,
                    tube_position=position,
                    raw_image_path=str(crop_row.get("raw_image_path", "")),
                    corrected_image_path=str(crop_row.get("corrected_image_path", "")),
                    crop_image_path=str(crop_row.get("crop_image_path", "")),
                    role=role_row["role"],
                    sample_name=role_row["sample_name"],
                    concentration_M="",
                    reaction_time_min=crop_row.get("reaction_time_min", ""),
                    reference_used=str(crop_row.get("reference_used", "")).lower() in {"true", "1", "yes"},
                    reference_roi=crop_row.get("reference_roi", ""),
                    qc_status="exclude" if role_row["role"] == "Exclude" or crop_row_is_excluded(crop_row) else "ok",
                    notes=role_row["notes"],
                    roi_template_id=roi_template_id,
                )
            )

        manifest = load_manifest(MANIFEST_PATH)
        manifest = upsert_rows(manifest, rows)
        save_manifest(manifest, MANIFEST_PATH)

        prediction_manifest = pd.DataFrame(rows)
        current_model_path = active_model_path()
        if current_model_path.exists():
            model_bundle = load_model_bundle(current_model_path)
            prediction_model_choice = normalize_mask_prediction_mode(model_bundle, prediction_model_choice)
            use_mask_prediction_table = prediction_uses_mask_pipeline(model_bundle, prediction_model_choice)

            if use_mask_prediction_table:
                table = prediction_manifest.copy()
                required_mask_rows = table[~table.apply(row_is_excluded, axis=1)].copy()
                selected_prediction_ids = required_mask_rows["sample_id"].astype(str).tolist()
                prediction_mask_status = mask_readiness_for_sample_ids(selected_prediction_ids)
                if prediction_mask_status["missing_masks"]:
                    st.error(
                        f"Mask-based prediction needs tube-body/hydrogel masks for "
                        f"{len(prediction_mask_status['missing_masks'])} tube(s). Use the Masking section above, then run prediction again."
                    )
                    return
                if prediction_mask_status["missing_features"] or prediction_mask_status["missing_scores"]:
                    summary = compute_mask_features_and_scores_for_rows(
                        required_mask_rows,
                        central_width_fraction=float(clinical_mask_settings["central_width_fraction"]),
                        upper_y_range=clinical_mask_settings["upper_y_range"],
                        lower_y_range=clinical_mask_settings["lower_y_range"],
                        hydrogel_dilation_px=int(clinical_mask_settings["hydrogel_dilation_px"]),
                        min_area_px=int(clinical_mask_settings["min_area_px"]),
                        use_area_balancing=bool(clinical_mask_settings["use_area_balancing"]),
                        write_scores=True,
                    )
                    st.info(
                        f"Computed mask-based features for {summary['computed']} tube(s) and scores for "
                        f"{summary['scored']} tube(s) inside Predict. Skipped {summary['skipped']} tube(s)."
                    )
                mask_feature_table = load_mask_features(DB_PATH)
                if mask_feature_table.empty or "sample_id" not in mask_feature_table.columns:
                    st.error(
                        "This strip already has mask records, but mask-based features have not been saved yet. "
                        "Feature computation did not complete for this strip."
                    )
                    return
                if "feature_status" not in mask_feature_table.columns:
                    mask_feature_table["feature_status"] = "computed"
                mask_feature_table = mask_feature_table[
                    mask_feature_table["sample_id"].astype(str).isin(selected_prediction_ids)
                    & mask_feature_table["feature_status"].fillna("computed").astype(str).eq("computed")
                ].copy()
                missing_mask_features = sorted(set(selected_prediction_ids) - set(mask_feature_table["sample_id"].astype(str)))
                if missing_mask_features:
                    st.error(
                        "Masks are available, but saved mask-based features are missing or outdated for this clinical strip. "
                        "Feature computation did not complete for those tubes."
                    )
                    st.write(f"Missing mask feature rows: {len(missing_mask_features)}")
                    return
                mask_columns = [column for column in mask_feature_table.columns if column == "sample_id" or column not in table.columns]
                table = table.merge(mask_feature_table[mask_columns], on="sample_id", how="left")
                mask_score_table = load_mask_scores(DB_PATH)
                if not mask_score_table.empty:
                    mask_score_table = mask_score_table[mask_score_table["sample_id"].astype(str).isin(selected_prediction_ids)].copy()
                    mask_score_columns = [column for column in mask_score_table.columns if column == "sample_id" or column not in table.columns]
                    table = table.merge(mask_score_table[mask_score_columns], on="sample_id", how="left")
                table = apply_mask_composite_scores(table)
                st.subheader("Clinical Mask-Based Scores")
                score_columns = [
                    column
                    for column in [
                        "sample_id",
                        "sample_name",
                        "tube_position",
                        "liquid_only_composite_score",
                        "hydrogel_referenced_release_score",
                        "combined_liquid_release_score",
                        "valid_liquid_blue_density",
                        "release_retention_ratio",
                    ]
                    if column in table.columns
                ]
                st.dataframe(table[score_columns], use_container_width=True)
            else:
                missing_prediction_rois = missing_roi_template_rows(prediction_manifest)
                if not missing_prediction_rois.empty:
                    st.error("Prediction stopped because required legacy Liquid/Pellet ROIs are missing for this strip.")
                    return
                features_path = REPORT_DIR / f"{strip_prefix(date_value, group_id, set_id, strip_id, strip_uid)}_prediction_features.csv"
                scores_path = REPORT_DIR / f"{strip_prefix(date_value, group_id, set_id, strip_id, strip_uid)}_prediction_scores.csv"
                features = extract_features_from_manifest(
                    prediction_manifest,
                    features_path,
                    ROI_QC_DIR,
                    ROI_TEMPLATE_PATH,
                    TUBE_ROI_OVERRIDE_PATH,
                )
                scores = compute_image_scores(features, scores_path)
                sync_features_to_db(features)
                sync_scores_to_db(scores)
                table = merge_feature_score_tables(features, scores)
                st.subheader("Clinical Legacy Manual ROI Scores")
                st.dataframe(scores, use_container_width=True)
                table = table.merge(prediction_manifest[["sample_id", "sample_name", "notes"]], on="sample_id", how="left")

            if prediction_model_choice == "composite_score_threshold":
                table, _ = apply_composite_score(table, model_bundle.get("composite_score"), prefer_table_anchors=True)
            if prediction_model_choice == "mask_based_release_threshold" and "mask_based_release_score" not in table.columns:
                st.warning(
                    "The selected mask-based threshold needs mask_based_release_score. "
                    "Run Masking and Score for this clinical strip first, or choose a legacy manual ROI mode."
                )
            required_score = model_bundle.get(prediction_model_choice, {}).get("score_column", "")
            if required_score and required_score not in table.columns:
                if required_score in MASK_PIPELINE_COLUMNS:
                    st.error(
                        f"The selected mask-based prediction mode needs `{required_score}`, but it was not available "
                        "after Predict computed mask features. Check that masks were generated/reviewed for this strip."
                    )
                    return
                st.warning(f"The selected legacy prediction mode needs `{required_score}`. Choose a mask-based mode or update the model.")
            clinical = table[table["role"] == "Clinical Sample"].copy()
            try:
                predictions = predict_with_model(
                    clinical,
                    model_bundle,
                    lower_probability_threshold=lower,
                    upper_probability_threshold=upper,
                    prediction_mode=prediction_model_choice,
                )
            except ValueError as exc:
                st.error(str(exc))
                return
            if prediction_model_choice == "logistic_regression" and "logistic_regression_score" in predictions.columns:
                score_values = pd.to_numeric(predictions["logistic_regression_score"], errors="coerce").clip(0.0, 1.0)
                if score_values.notna().any():
                    score_display = predictions.copy()
                    score_display["logistic_regression_score"] = score_values
                    score_display["logistic_regression_score_exact"] = score_values.map(
                        lambda value: "" if pd.isna(value) else f"{float(value):.17g}"
                    )
                    score_columns = [
                        column
                        for column in [
                            "sample_id",
                            "sample_name",
                            "tube_position",
                            "logistic_regression_score",
                            "logistic_regression_score_exact",
                            "final_call",
                        ]
                        if column in score_display.columns
                    ]
                    st.subheader("Clinical Logistic Regression Score")
                    st.caption(
                        f"Final score is the logistic-regression positive probability before the call: "
                        f"Negative <= {lower:.2f}, Positive >= {upper:.2f}, between is Borderline."
                    )
                    st.dataframe(
                        score_display[score_columns],
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "logistic_regression_score": st.column_config.ProgressColumn(
                                "Final score (0-1)",
                                min_value=0.0,
                                max_value=1.0,
                                format="%.6f",
                            ),
                            "logistic_regression_score_exact": st.column_config.TextColumn("Exact probability"),
                            "final_call": st.column_config.TextColumn("Call"),
                            "sample_id": st.column_config.TextColumn("Sample ID"),
                            "sample_name": st.column_config.TextColumn("Sample"),
                            "tube_position": st.column_config.NumberColumn("Tube"),
                        },
                    )
            prediction_path = REPORT_DIR / f"{strip_prefix(date_value, group_id, set_id, strip_id, strip_uid)}_predictions.csv"
            predictions.to_csv(prediction_path, index=False)
            active_model = load_project_summary(DB_PATH, PROJECT_DATA).get("active_model") or {}
            for _, prediction in predictions.iterrows():
                db_save_prediction_result(
                    DB_PATH,
                    model_id=active_model.get("model_id"),
                    sample_id=str(prediction.get("sample_id", "")),
                    strip_uid=db_strip_id(date_value, set_id, strip_id, group_id=group_id, strip_uid=strip_uid),
                    strip_id=strip_id,
                    normalized_score=prediction.get("normalized_score"),
                    positive_probability=prediction.get("positive_probability"),
                    final_call=prediction.get("final_call", ""),
                    qc_status=prediction.get("qc_status", ""),
                )
            st.subheader("Final Calls")
            st.dataframe(predictions, use_container_width=True)
            st.success(f"Saved predictions to {prediction_path}")


def page_delete_strip_data() -> None:
    page_header("Delete Strip Data", "Preview and remove selected strip instances from the current local project.")
    st.warning(
        "This deletes selected strip data from CSV exports, app.db, and referenced local image/QC files. "
        "Trained model files and training reports are not deleted automatically, but they may have been trained with deleted strips."
    )
    delete_context = load_strip_delete_context()
    strip_options = all_strip_options_for_delete(delete_context)
    if strip_options.empty:
        st.info("No strip data are available to delete.")
        return

    selected_uids = []
    st.subheader("Choose Strips")
    st.caption("Each checkbox is one strip instance. The visible strip_id may repeat, but deletion uses strip_uid.")
    col_a, col_b = st.columns(2)
    if col_a.button("Select all for deletion", key="delete_select_all"):
        for uid in strip_options["strip_uid"].astype(str):
            st.session_state[f"delete_strip_{uid}"] = True
        st.rerun()
    if col_b.button("Clear deletion selection", key="delete_clear_all"):
        for uid in strip_options["strip_uid"].astype(str):
            st.session_state[f"delete_strip_{uid}"] = False
        st.rerun()

    preview_cache = {}
    for _, option in strip_options.iterrows():
        uid = str(option["strip_uid"])
        label = str(option["label"])
        key = f"delete_strip_{uid}"
        if key not in st.session_state:
            st.session_state[key] = False
        checked = st.checkbox(label, key=key)
        data = collect_strip_delete_data(uid, delete_context)
        preview_cache[uid] = data
        preview_strip_delete_card(option, data)
        if checked:
            selected_uids.append(uid)

    if selected_uids:
        selected_samples = sorted({sample_id for uid in selected_uids for sample_id in preview_cache[uid]["sample_ids"]})
        selected_files = sorted({file for uid in selected_uids for file in preview_cache[uid]["existing_files"]})
        st.subheader("Deletion Summary")
        cols = st.columns(4)
        cols[0].metric("Selected strips", len(selected_uids))
        cols[1].metric("Affected samples", len(selected_samples))
        cols[2].metric("Files to delete", len(selected_files))
        cols[3].metric("DB/CSV scope", "strip_uid")
        st.dataframe(
            strip_options[strip_options["strip_uid"].astype(str).isin(set(selected_uids))][["label", "strip_uid"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Choose one or more strips above to enable deletion.")

    confirm_text = st.text_input("Type DELETE to enable deletion", key="delete_strip_confirm_text")
    confirm_ack = st.checkbox(
        "I understand selected strip images, crops, ROI metadata, features, scores, and predictions will be removed.",
        key="delete_strip_confirm_ack",
    )
    delete_enabled = bool(selected_uids) and confirm_text.strip() == "DELETE" and confirm_ack
    if st.button("Delete selected strip data", type="primary", disabled=not delete_enabled):
        summary = delete_selected_strip_data(selected_uids)
        for key in list(st.session_state.keys()):
            if key.startswith("delete_strip_") or key.startswith("edit_roi_") or key == "current_strip":
                st.session_state.pop(key, None)
        st.success(
            f"Deleted {summary['strip_count']} strip(s), {summary['sample_count']} sample(s), "
            f"and {summary['deleted_files']} referenced file(s)."
        )
        st.json(summary["removed_rows"])
        st.rerun()


def unique_strip_select_labels(strip_options: pd.DataFrame) -> dict[str, str]:
    labels: dict[str, str] = {}
    counts = strip_options["label"].astype(str).value_counts().to_dict() if "label" in strip_options.columns else {}
    for _, row in strip_options.iterrows():
        uid = str(row.get("strip_uid", ""))
        label = str(row.get("label", uid))
        labels[uid] = f"{label} | uid:{uid[:8]}" if counts.get(label, 0) > 1 else label
    return labels


def date_input_value(value) -> date:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return date.today()
    return parsed.date()


def float_input_value(value, fallback: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return fallback
        return float(value)
    except (TypeError, ValueError):
        return fallback


def strip_notes_from_database(strip_uid: str) -> str:
    if not DB_PATH.exists():
        return ""
    try:
        with get_connection(DB_PATH) as conn:
            row = conn.execute("SELECT notes FROM strips WHERE strip_uid = ?", (strip_uid,)).fetchone()
            return "" if row is None else str(row["notes"] or "")
    except Exception:
        return ""


def page_edit_strip_metadata() -> None:
    st.subheader("Edit Strip Metadata")
    st.caption(
        "Update image-level metadata such as group_id, set_id, strip_id, date, and reaction time. "
        "The internal strip_uid, sample IDs, image files, masks, and model files are preserved."
    )
    context = load_strip_delete_context()
    strip_options = all_strip_options_for_delete(context)
    if strip_options.empty:
        st.info("No registered strip metadata are available.")
        return

    labels_by_uid = unique_strip_select_labels(strip_options)
    uid_by_label = {label: uid for uid, label in labels_by_uid.items()}
    selected_label = st.selectbox("Choose strip to edit", list(uid_by_label.keys()), key="edit_metadata_strip")
    selected_uid = uid_by_label[selected_label]
    edit_key = clean_token(selected_uid, "strip")
    selected_row = strip_options.loc[strip_options["strip_uid"].astype(str) == selected_uid].iloc[0]
    delete_data = collect_strip_delete_data(selected_uid, context)

    metric_cols = st.columns(4)
    metric_cols[0].metric("Tubes", len(delete_data["manifest_rows"]) if not delete_data["manifest_rows"].empty else len(delete_data["crop_rows"]))
    metric_cols[1].metric("Samples", len(delete_data["sample_ids"]))
    metric_cols[2].metric("Feature rows", len(delete_data["feature_rows"]) + len(delete_data["mask_feature_rows"]))
    metric_cols[3].metric("Score rows", len(delete_data["score_rows"]) + len(delete_data["mask_score_rows"]))
    st.caption(f"strip_uid: `{selected_uid}`")

    preview_paths = []
    if not delete_data["crop_rows"].empty:
        first = delete_data["crop_rows"].iloc[0]
        for column in ["corrected_image_path", "raw_image_path"]:
            path = str(first.get(column, ""))
            if is_existing_path(path) and path not in preview_paths:
                preview_paths.append(path)
    if preview_paths:
        cols = st.columns(min(2, len(preview_paths)))
        for idx, path in enumerate(preview_paths[:2]):
            cols[idx].image(path, caption=Path(path).name, use_container_width=True)

    with st.form(f"edit_strip_metadata_form_{edit_key}"):
        col_a, col_group, col_b, col_c, col_d = st.columns([1.1, 1.4, 1, 1, 1])
        with col_a:
            new_date = st.date_input("Date", value=date_input_value(selected_row.get("date", "")), key=f"edit_metadata_date_{edit_key}")
        with col_group:
            new_group_id = group_id_selector(
                f"edit_metadata_{edit_key}",
                default_group=str(selected_row.get("group_id", "group01")),
                layout="compact",
            )
        with col_b:
            new_set_id = clean_token(
                st.text_input("set_id", value=str(selected_row.get("set_id", "set01")), key=f"edit_metadata_set_id_{edit_key}"),
                "set01",
            )
        with col_c:
            new_strip_id = clean_token(
                st.text_input("strip_id", value=str(selected_row.get("strip_id", "strip01")), key=f"edit_metadata_strip_id_{edit_key}"),
                "strip01",
            )
        reaction_default = ""
        for frame_name in ["crop_rows", "manifest_rows"]:
            frame = delete_data.get(frame_name, pd.DataFrame())
            if not frame.empty and "reaction_time_min" in frame.columns:
                reaction_default = frame.iloc[0].get("reaction_time_min", "")
                break
        with col_d:
            new_reaction_time = st.number_input(
                "Reaction time (min)",
                min_value=0.0,
                value=float_input_value(reaction_default, 30.0),
                step=1.0,
                key=f"edit_metadata_reaction_time_{edit_key}",
            )
        new_notes = st.text_area("Strip notes", value=strip_notes_from_database(selected_uid), key=f"edit_metadata_notes_{edit_key}")
        preserve_ack = st.checkbox(
            "Preserve existing strip_uid, sample IDs, file names, crops, masks, and model records.",
            value=True,
            key=f"edit_metadata_preserve_ack_{edit_key}",
        )
        submitted = st.form_submit_button("Save metadata changes", type="primary")

    proposed_label = strip_display_label(
        {"date": str(new_date), "group_id": new_group_id, "set_id": new_set_id, "strip_id": new_strip_id}
    )
    duplicate_labels = strip_options[
        (strip_options["strip_uid"].astype(str) != selected_uid)
        & (strip_options["date"].astype(str) == str(new_date))
        & (strip_options["group_id"].astype(str) == new_group_id)
        & (strip_options["set_id"].astype(str) == new_set_id)
        & (strip_options["strip_id"].astype(str) == new_strip_id)
    ]
    if not duplicate_labels.empty:
        st.warning(
            "Another strip already has the same visible metadata label. This is allowed because strip_uid stays unique, "
            "but the selector will show a uid suffix to distinguish them."
        )
    st.caption(f"New visible label: `{proposed_label}`")

    if submitted:
        if not preserve_ack:
            st.error("Keep the preserve checkbox enabled to prevent accidental identity/file relinking.")
            return
        summary = update_strip_metadata_records(
            selected_uid,
            {
                "date": str(new_date),
                "group_id": new_group_id,
                "set_id": new_set_id,
                "strip_id": new_strip_id,
                "reaction_time_min": new_reaction_time,
            },
            strip_notes=new_notes,
        )
        current = st.session_state.get("current_strip")
        if current and str(current.get("strip_uid", "")) == selected_uid:
            st.session_state.current_strip = {
                "strip_uid": selected_uid,
                "date": str(new_date),
                "group_id": new_group_id,
                "set_id": new_set_id,
                "strip_id": new_strip_id,
            }
        st.success("Updated strip metadata without changing strip_uid or file paths.")
        st.json(summary)
        st.rerun()


def page_settings_server() -> None:
    page_header("Settings")
    config = load_app_config()
    project_tab, database_tab, model_tab, export_tab, metadata_tab, delete_tab, legacy_tab, server_tab, reset_tab = st.tabs(
        ["Project", "Database", "Models", "Export", "Edit Metadata", "Delete", "Legacy", "Server", "Reset"]
    )

    with project_tab:
        st.subheader("Project")
        st.write(f"Current project path: `{PROJECT_DATA}`")
        st.write(f"Current database path: `{DB_PATH}`")
        st.write(f"Output directory: `{OUTPUTS}`")

        new_project_path = st.text_input(
            "Create new project directory",
            value=str(ROOT / "project_data_new"),
            key="new_project_path",
        )
        if st.button("Create New Project"):
            target = Path(new_project_path).expanduser()
            target.mkdir(parents=True, exist_ok=True)
            for folder in [
                "assets/raw_images",
                "assets/corrected_images",
                "assets/cropped_tubes",
                "assets/roi_qc",
                "assets/analysis_crops",
                "assets/mask_overlays",
                "assets/masks/tube_body",
                "assets/masks/hydrogel",
                "assets/masks/hydrogel_exclusion",
                "assets/masks/valid_liquid",
                "assets/masks/central_scoring",
                "assets/masks/upper_candidate",
                "assets/masks/lower_candidate",
                "assets/masks/upper_scoring",
                "assets/masks/lower_scoring",
                "assets/masks/balanced_upper_scoring",
                "assets/masks/balanced_lower_scoring",
                "assets/mask_archive",
                "assets/dpv_raw",
                "models",
                "models/cropping",
                "models/segmentation",
                "outputs/metadata",
                "outputs/crop_overlays",
                "outputs/image_features",
                "outputs/image_scores",
                "outputs/plots",
                "outputs/reports",
                "config",
            ]:
                (target / folder).mkdir(parents=True, exist_ok=True)
            init_db(target / "app.db")
            config["PROJECT_DATA_PATH"] = str(target)
            save_app_config(config)
            st.success("New project created. Reloading into the new project.")
            st.rerun()

        existing_db_path = st.text_input(
            "Open existing project database",
            value=str(DB_PATH),
            key="existing_project_db_path",
        )
        if st.button("Open Existing Project Database"):
            candidate = Path(existing_db_path).expanduser()
            if candidate.exists() and candidate.name == "app.db":
                init_db(candidate)
                config["PROJECT_DATA_PATH"] = str(candidate.parent)
                save_app_config(config)
                st.success("Project database opened. Reloading project paths.")
                st.rerun()
            else:
                st.error("Select an existing app.db file.")

        uploaded_bundle = st.file_uploader("Import Project Bundle (.zip)", type=["zip"], key="import_bundle")
        import_destination = st.text_input(
            "Import destination directory",
            value=str(ROOT / "imported_project_data"),
            key="import_destination",
        )
        if st.button("Import Project Bundle", disabled=uploaded_bundle is None):
            destination = Path(import_destination).expanduser()
            with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tmp:
                tmp.write(uploaded_bundle.getbuffer())
                tmp_path = Path(tmp.name)
            try:
                summary = import_project_bundle(tmp_path, destination)
                config["PROJECT_DATA_PATH"] = str(destination)
                save_app_config(config)
                st.success(f"Imported project with {summary['strips']} strip(s) and {summary['tubes']} tube(s). Reloading.")
                st.rerun()
            finally:
                tmp_path.unlink(missing_ok=True)

    with database_tab:
        st.subheader("Database")
        summary = load_project_summary(DB_PATH, PROJECT_DATA)
        cols = st.columns(6)
        cols[0].metric("Strips", summary["strips"])
        cols[1].metric("Tubes", summary["tubes"])
        cols[2].metric("Feature rows", summary["feature_rows"])
        cols[3].metric("Score rows", summary["score_rows"])
        cols[4].metric("Training runs", summary["training_runs"])
        cols[5].metric("Predictions", summary["prediction_rows"])
        db_mask_records = load_mask_records(DB_PATH)
        db_mask_tubes = (
            db_mask_records["sample_id"].astype(str).nunique()
            if not db_mask_records.empty and "sample_id" in db_mask_records.columns
            else 0
        )
        mask_cols = st.columns(4)
        mask_cols[0].metric("Tubes with masks", db_mask_tubes)
        mask_cols[1].metric("Mask rows", summary.get("mask_records", 0))
        mask_cols[2].metric("Mask feature rows", summary.get("mask_feature_rows", 0))
        mask_cols[3].metric("Mask score rows", summary.get("mask_score_rows", 0))
        st.caption("Mask rows are per sample and mask type, not per tube only.")
        st.write(f"Database integrity check: `{summary['integrity_check']}`")
        active = summary.get("active_model")
        st.write(f"Active model: `{active.get('model_id') if active else 'none'}`")
        if summary["features_without_tubes"]:
            st.warning(f"{summary['features_without_tubes']} feature row(s) do not match a tube row.")
        if summary["tubes_without_features"]:
            st.info(f"{summary['tubes_without_features']} tube row(s) do not have extracted features yet.")
        if summary["missing_files"]:
            st.warning("Some database file references are missing.")
            st.dataframe(pd.DataFrame({"missing_file_reference": summary["missing_files"]}), use_container_width=True)
        else:
            st.success("Referenced raw/corrected/crop/model files found.")

    with model_tab:
        st.subheader("Model Registry")
        with get_connection(DB_PATH) as conn:
            models = pd.read_sql_query("SELECT * FROM model_registry ORDER BY created_at DESC", conn)
        if models.empty:
            st.info("No model records saved yet.")
        else:
            st.dataframe(models, use_container_width=True)
            labels = models["model_id"].tolist()
            active_label = models.loc[models["is_active"].astype(int) == 1, "model_id"].tolist()
            default_index = labels.index(active_label[0]) if active_label and active_label[0] in labels else 0
            selected_model_id = st.selectbox("Set active model", labels, index=default_index)
            if st.button("Set Selected Model Active"):
                with get_connection(DB_PATH) as conn:
                    conn.execute("UPDATE model_registry SET is_active = 0")
                    conn.execute("UPDATE model_registry SET is_active = 1 WHERE model_id = ?", (selected_model_id,))
                st.success(f"Set {selected_model_id} as the active model record.")

            delete_confirm = st.text_input("Type the model_id to delete its database record only", key="delete_model_record_text")
            if st.button("Delete Model Record", disabled=delete_confirm not in labels):
                with get_connection(DB_PATH) as conn:
                    conn.execute("DELETE FROM model_registry WHERE model_id = ?", (delete_confirm,))
                st.success(f"Deleted model registry record {delete_confirm}. Model files were not deleted.")

    with export_tab:
        st.subheader("Export")
        st.caption(
            "SQLite is the main project storage. Project bundles include app.db plus the full assets, models, "
            "outputs, and config folders. Old project_bundle_*.zip files are skipped to avoid recursive exports."
        )
        if st.button("Export CSV Tables"):
            paths = export_csv_tables(DB_PATH, REPORT_DIR)
            if paths:
                st.success("Exported CSV tables.")
                st.json(paths)
            else:
                st.info("No database rows were available for CSV export.")

        if st.button("Export Project Bundle"):
            sync_existing_csvs_to_db()
            bundle_path = export_project_bundle(PROJECT_DATA, db_path=DB_PATH)
            st.session_state["last_project_bundle_path"] = str(bundle_path)
            st.success(f"Created project bundle: {bundle_path}")

        bundle_path = st.session_state.get("last_project_bundle_path", "")
        if bundle_path and Path(bundle_path).exists():
            st.download_button(
                "Download Last Project Bundle",
                data=Path(bundle_path).read_bytes(),
                file_name=Path(bundle_path).name,
                mime="application/zip",
            )

    with metadata_tab:
        page_edit_strip_metadata()

    with delete_tab:
        page_delete_strip_data()

    with legacy_tab:
        legacy_manual_roi_section()

    with server_tab:
        st.warning("This is intended only for local use.")
        st.write("Local app status: running")
        st.write(f"Current working directory: `{ROOT}`")
        st.write(f"Streamlit URL: {streamlit_url()}")
        st.write(f"Configuration file: `{CONFIG_PATH}`")

        if not CONFIG_PATH.exists():
            st.info("No config file existed yet, so default local server control is disabled.")
        st.json(config)

        control_enabled = bool(config.get("LOCAL_SERVER_CONTROL", False))
        if not control_enabled:
            st.caption("Set `LOCAL_SERVER_CONTROL` to `true` in config.json to enable local stop control.")
        if st.button("Stop local server", disabled=not control_enabled):
            st.warning("Stopping this local Streamlit process now.")
            os._exit(0)

    with reset_tab:
        st.subheader("Reset Saved Data")
        st.warning(
            "This clears uploaded images, crops, metadata, ROI templates/overrides, extracted features, "
            "scores, plots, reports, trained models, and the current app.db rows. App source files and config.json are kept."
        )
        with st.expander("Folders that will be cleared"):
            st.write([str(path) for path in RESET_DATA_DIRS])

        reset_text = st.text_input("Type RESET to enable the reset button", key="reset_confirm_text")
        reset_ack = st.checkbox(
            "I understand this will remove the saved local assay data for this project.",
            key="reset_confirm_checkbox",
        )
        reset_enabled = reset_text.strip() == "RESET" and reset_ack

        if st.button("Reset all saved data", type="primary", disabled=not reset_enabled):
            summary = reset_saved_data()
            for key in list(st.session_state.keys()):
                if key.startswith("edit_roi_") or key == "current_strip":
                    st.session_state.pop(key, None)
            st.success(
                f"Reset complete. Deleted {summary['deleted_files']} file(s) and "
                f"{summary['deleted_dirs']} folder(s); folder structure was recreated."
            )


def legacy_manual_roi_section() -> None:
    st.subheader("Legacy ROI")
    st.caption("Older rectangular Liquid/Pellet ROI tools retained for comparison and backward compatibility.")
    legacy_step = st.radio(
        "Legacy workflow step",
        ["Crop", "ROI Editor", "Annotate", "Features", "Scoring", "Models"],
        horizontal=True,
        key="legacy_roi_step",
    )
    if legacy_step == "Crop":
        page_crop_review()
    elif legacy_step == "ROI Editor":
        page_roi_editor()
    elif legacy_step == "Annotate":
        page_tube_annotation()
    elif legacy_step == "Features":
        page_feature_extraction()
    elif legacy_step == "Scoring":
        page_scoring(
            title="Legacy Scoring",
            caption="Plots and scores from the old rectangular Liquid/Pellet ROI feature table.",
        )
    else:
        page_training(workflow_type="legacy_manual_roi")


def page_mask_feature_extraction() -> None:
    page_advanced_mask_scoring(
        title="Score",
        caption=(
            "Default feature extraction uses saved tube-body, hydrogel, and valid-liquid masks. "
            "Generate/review masks first, then compute mask-based features and scores for selected tubes."
        ),
        show_training=False,
        show_generation=False,
        show_review=False,
        show_feature_scoring=True,
    )


def main() -> None:
    ensure_project_dirs()
    st.set_page_config(page_title="ML-Assisted Cas12a Colorimetric Strip Analysis", layout="wide")
    st.title("ML-Assisted Cas12a Colorimetric Strip Analysis")
    st.caption("Feature-based image processing and Positive/Negative classification for hydrogel dye-release tube strips.")

    pending_page = st.session_state.pop("_pending_workflow_page", None)
    if pending_page in PAGE_NAMES:
        st.session_state["workflow_page"] = pending_page
        st.query_params["page"] = pending_page
    if "workflow_page" not in st.session_state or st.session_state["workflow_page"] not in PAGE_NAMES:
        st.session_state["workflow_page"] = page_from_query_param()
    initial_page = st.session_state["workflow_page"]
    page = st.sidebar.radio(
        "Workflow",
        PAGE_NAMES,
        index=PAGE_NAMES.index(initial_page),
        key="workflow_page",
        on_change=sync_page_query_param,
    )
    sync_page_query_param()

    if page == "Home":
        page_home()
    elif page == "Upload":
        page_upload_register()
    elif page == "Crop":
        page_color_correction()
    elif page == "Masking":
        page_advanced_mask_scoring(
            title="Masking",
            caption=(
                "Train or apply the segmentation model to each fixed-size tube crop. "
                "This step creates tube-body, hydrogel, and valid-liquid masks only."
            ),
            show_training=True,
            show_generation=True,
            show_review=False,
            show_feature_scoring=False,
        )
    elif page == "Review":
        page_advanced_mask_scoring(
            title="Review",
            caption="Review, accept, exclude, or manually correct predicted tube-body and hydrogel masks.",
            show_training=False,
            show_generation=False,
            show_review=True,
            show_feature_scoring=False,
        )
    elif page == "Annotate":
        page_tube_annotation()
    elif page == "Score":
        page_mask_feature_extraction()
    elif page == "Models":
        page_training(workflow_type="mask_based")
    elif page == "Predict":
        page_predict_clinical_strip()
    elif page == "Settings":
        page_settings_server()


if __name__ == "__main__":
    main()
