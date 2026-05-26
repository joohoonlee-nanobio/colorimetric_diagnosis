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
    load_project_summary,
    prune_legacy_duplicate_records,
    save_color_correction as db_save_color_correction,
    save_image_features as db_save_image_features,
    save_image_scores as db_save_image_scores,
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
    load_crop_metadata,
    load_manifest,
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
    labeled_training_rows,
    merge_feature_score_tables,
    train_feature_models,
    training_readiness,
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
REPORT_DIR = OUTPUTS / "reports"

MANIFEST_PATH = METADATA_DIR / "manifest.csv"
CROP_METADATA_PATH = METADATA_DIR / "crop_metadata.csv"
ROI_TEMPLATE_PATH = METADATA_DIR / "roi_templates.csv"
TUBE_ROI_OVERRIDE_PATH = METADATA_DIR / "tube_roi_overrides.csv"
COLOR_CORRECTION_PATH = METADATA_DIR / "color_corrections.csv"
FEATURE_CSV = FEATURE_DIR / "image_features.csv"
SCORE_CSV = SCORE_DIR / "image_scores.csv"
MODEL_PATH = MODEL_DIR / "model.joblib"

RESET_DATA_DIRS = [
    RAW_DIR,
    CORRECTED_DIR,
    CROPS_DIR,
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
    "Upload / Register Strip",
    "Crop Review",
    "ROI Editor",
    "Tube Annotation",
    "Feature Extraction",
    "Scoring",
    "Training / Model Builder",
    "Clinical Prediction",
    "Delete Strip Data",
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
        DPV_RAW_DIR,
        CONFIG_DATA_DIR,
        METADATA_DIR,
        OVERLAY_DIR,
        ROI_QC_DIR,
        FEATURE_DIR,
        SCORE_DIR,
        PLOT_DIR,
        MODEL_DIR,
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
        "feature extraction scoring": "Feature Extraction",
        "training": "Training / Model Builder",
        "predict clinical strip": "Clinical Prediction",
        "settings server": "Settings",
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
    st.session_state.workflow_page = page_name
    st.query_params["page"] = page_name


def back_to_home() -> None:
    if st.session_state.get("workflow_page") != "Home":
        st.button("Back to Home", on_click=go_to_page, args=("Home",))


def page_header(title: str, caption: str | None = None) -> None:
    back_to_home()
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
        "model_exists": active_model_path().exists(),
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


def strip_checkbox_selector(title: str, strip_options: pd.DataFrame, key_prefix: str) -> list[str]:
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
                st.session_state[key] = True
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
        st.info("No registered strips yet. Start on Upload / Register Strip.")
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


def load_strip_delete_context() -> dict:
    return {
        "crop_meta": load_crop_metadata(CROP_METADATA_PATH),
        "manifest": load_manifest(MANIFEST_PATH),
        "features": read_optional_csv(FEATURE_CSV),
        "scores": read_optional_csv(SCORE_CSV),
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
    tube_overrides = rows_for_strip_or_samples(context["tube_overrides"], strip_uid, sample_ids)
    for frame in [feature_rows, score_rows, tube_overrides]:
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
        metric_cols[4].metric("ROI rows", len(delete_data["strip_templates"]) + len(delete_data["tube_overrides"]))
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


def drop_csv_rows_by_strip_uid(path: Path, selected_strip_uids: list[str], loader=None, saver=None) -> int:
    if loader is not None:
        frame = loader(path)
    else:
        frame = read_optional_csv(path)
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
    if loader is not None:
        frame = loader(path)
    else:
        frame = read_optional_csv(path)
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
        if sample_ids:
            for start in range(0, len(sample_ids), 500):
                chunk = sample_ids[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                conn.execute(f"DELETE FROM predictions WHERE sample_id IN ({placeholders})", chunk)
                conn.execute(f"DELETE FROM image_scores WHERE sample_id IN ({placeholders})", chunk)
                conn.execute(f"DELETE FROM image_features WHERE sample_id IN ({placeholders})", chunk)
                conn.execute(f"DELETE FROM tube_roi_overrides WHERE sample_id IN ({placeholders})", chunk)
        if selected_strip_uids:
            for start in range(0, len(selected_strip_uids), 500):
                chunk = selected_strip_uids[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                for table in ["predictions", "color_corrections", "roi_templates", "tubes", "strips"]:
                    conn.execute(f"DELETE FROM {table} WHERE strip_uid IN ({placeholders})", chunk)
                for table in ["predictions", "color_corrections", "roi_templates", "tubes", "strips"]:
                    conn.execute(f"DELETE FROM {table} WHERE strip_id IN ({placeholders})", chunk)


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
    }
    delete_strips_from_database(selected_strip_uids, sample_ids)
    return {
        "strip_count": len(selected_strip_uids),
        "sample_count": len(sample_ids),
        "deleted_files": removed_files,
        "removed_rows": removed_rows,
    }


def save_initial_manifest_from_crops(crop_rows: pd.DataFrame) -> None:
    if crop_rows.empty:
        return
    manifest = load_manifest(MANIFEST_PATH)
    existing = manifest.set_index("sample_id").to_dict("index") if not manifest.empty else {}
    rows = []
    for _, row in crop_rows.iterrows():
        position = int(row["tube_position"])
        group_id = normalize_group_id(row.get("group_id", ""))
        strip_uid = str(row.get("strip_uid", "") or "").strip() or strip_uid_for(row["date"], group_id, row["set_id"], row["strip_id"])
        sample_id = sample_id_for(row["date"], row["set_id"], row["strip_id"], position, group_id=group_id, strip_uid=strip_uid)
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
    col_a, col_group, col_b, col_c, col_d = st.columns([1.1, 1, 1, 1, 1])
    with col_a:
        date_value = st.date_input("Date", value=date.today(), key=f"{prefix}_date")
    with col_group:
        group_id = clean_token(st.text_input("group_id", value="group01", key=f"{prefix}_group"), "group01")
    with col_b:
        set_id = clean_token(st.text_input("set_id", value="set01", key=f"{prefix}_set"), "set01")
    with col_c:
        strip_id = clean_token(st.text_input("strip_id", value="strip01", key=f"{prefix}_strip"), "strip01")
    with col_d:
        reaction_time = st.number_input("Reaction time (min)", min_value=0.0, value=30.0, step=1.0, key=f"{prefix}_time")

    uploaded = st.file_uploader("Upload strip image", type=["jpg", "jpeg", "png", "tif", "tiff"], key=f"{prefix}_upload")
    col_ref, col_r, col_g, col_b = st.columns([1.4, 1, 1, 1])
    with col_ref:
        reference_expected = st.checkbox(
            "Gray reference square exists",
            value=True,
            key=f"{prefix}_reference_expected",
        )
    with col_r:
        target_r = st.number_input("Target R", 0, 255, 128, key=f"{prefix}_target_r")
    with col_g:
        target_g = st.number_input("Target G", 0, 255, 128, key=f"{prefix}_target_g")
    with col_b:
        target_b = st.number_input("Target B", 0, 255, 128, key=f"{prefix}_target_b")

    if not uploaded:
        return None

    if st.button("Run reference correction and tube detection", type="primary", key=f"{prefix}_run"):
        strip_uid = strip_uid_for(date_value, group_id, set_id, strip_id)
        raw_path = save_uploaded_image(uploaded, date_value, group_id, set_id, strip_id, strip_uid)
        correction = correct_image_with_reference(
            raw_path,
            corrected_image_path(date_value, group_id, set_id, strip_id, strip_uid),
            reference_expected=reference_expected,
            target_gray=(target_r, target_g, target_b),
        )
        boxes, warnings = detect_tube_boxes(correction.image_path, expected_count=8)
        overlay_path = draw_tube_overlay(correction.image_path, boxes, overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid))

        boxes_df = boxes_to_dataframe(boxes)
        boxes_df.insert(0, "reference_roi", reference_roi_to_text(correction.reference_roi))
        boxes_df.insert(0, "reference_used", correction.reference_used)
        boxes_df.insert(0, "reaction_time_min", reaction_time)
        boxes_df.insert(0, "corrected_image_path", correction.image_path)
        boxes_df.insert(0, "raw_image_path", str(raw_path))
        boxes_df.insert(0, "strip_id", strip_id)
        boxes_df.insert(0, "set_id", set_id)
        boxes_df.insert(0, "group_id", group_id)
        boxes_df.insert(0, "date", str(date_value))
        boxes_df.insert(0, "strip_uid", strip_uid)
        boxes_df["crop_image_path"] = ""
        upsert_crop_metadata(boxes_df)

        st.session_state.current_strip = {"strip_uid": strip_uid, "date": str(date_value), "group_id": group_id, "set_id": set_id, "strip_id": strip_id}
        st.success(correction.message)
        for warning in warnings:
            st.warning(warning)
        st.image(str(overlay_path), caption="Detected tube boxes", use_container_width=True)
        return {"strip_uid": strip_uid, "date": str(date_value), "group_id": group_id, "set_id": set_id, "strip_id": strip_id}
    return None


def page_home() -> None:
    st.header("Home")
    st.write("A reproducible workflow for ML-assisted colorimetric Cas12a tube-strip analysis.")

    status = project_status()
    cols = st.columns(6)
    cols[0].metric("Registered strips", status["registered_strips"])
    cols[1].metric("Cropped tubes", status["cropped_tubes"])
    cols[2].metric("Annotated tubes", status["annotated_tubes"])
    cols[3].metric("Tubes with ROI", status["tubes_with_roi_template"])
    cols[4].metric("Feature rows", status["feature_rows"])
    cols[5].metric("Trained model", "Yes" if status["model_exists"] else "No")
    st.caption(f"Current project directory: {status['project_directory']}")
    st.caption(f"Current output directory: {status['output_directory']}")

    st.subheader("Workflow")
    page_labels = [
        "Upload / Register Strip",
        "Crop Review",
        "ROI Editor",
        "Tube Annotation",
        "Feature Extraction",
        "Scoring",
        "Training / Model Builder",
        "Clinical Prediction",
        "Delete Strip Data",
        "Settings",
    ]
    for row_start in range(0, len(page_labels), 3):
        row_pages = page_labels[row_start : row_start + 3]
        cols = st.columns(len(row_pages))
        for col, page_name in zip(cols, row_pages):
            col.button(page_name, use_container_width=True, on_click=go_to_page, args=(page_name,))


def page_upload_register() -> None:
    page_header("Upload / Register Strip", "Register one 8-tube colorimetric strip, apply optional gray reference correction, and seed editable tube boxes.")
    register_strip_ui("register")


def color_brightness_correction_section(
    date_value: str,
    set_id: str,
    strip_id: str,
    crop_rows: pd.DataFrame,
    group_id: str = "",
    strip_uid: str = "",
) -> None:
    st.subheader("Color / Brightness Correction")
    st.caption(
        "Optional manual per-channel correction from a selected reference ROI. "
        "Raw images are preserved; corrected images are saved separately and tube crops are regenerated."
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
        st.success("Manual color correction saved and tube crops regenerated from the corrected image.")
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
        st.success("Raw image selected for downstream crop review and tube crops regenerated.")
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
        st.markdown("**Batch apply same reference ROI and target RGB**")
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
    page_header("Tube Annotation")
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
    rows_to_save = []

    for _, row in strip_rows.iterrows():
        position = int(row["tube_position"])
        sample_id = str(row["sample_id"])
        template, roi_source = roi_template_source_for_row(row)
        crop_path = str(row.get("crop_image_path", ""))
        overlay_path = roi_overlay_path_for_sample(sample_id)
        overlay_available = False
        if is_existing_path(crop_path) and has_required_rois(template):
            try:
                save_roi_overlay_for_template(crop_path, template, overlay_path)
                overlay_available = True
            except Exception as exc:
                st.warning(f"Could not render ROI overlay for {sample_id}: {exc}")

        with st.expander(f"Tube position: pos{position:02d} | {sample_id}", expanded=position == 1):
            col_img, col_meta = st.columns([1.15, 1.85])
            with col_img:
                st.caption(f"ROI source = {roi_source}")
                st.caption(
                    "Tube body mask = defined"
                    if template_to_tube_body_mask_spec(template) is not None
                    else "Tube body mask = missing; rectangular ROI fallback"
                )
                if is_existing_path(crop_path):
                    crop_tab, overlay_tab = st.tabs(["Cropped tube", "ROI overlay"])
                    with crop_tab:
                        st.image(crop_path, caption=f"pos{position:02d} crop", use_container_width=True)
                    with overlay_tab:
                        if overlay_available:
                            st.image(str(overlay_path), caption="Liquid, upper/lower liquid, pellet, and optional background ROIs", use_container_width=True)
                        else:
                            st.warning("ROI is not defined for this strip/tube. Feature extraction may be invalid.")
                else:
                    st.warning("Cropped tube image is missing.")

                if not has_required_rois(template):
                    st.warning("ROI is not defined for this strip/tube. Feature extraction may be invalid.")
                st.caption("If Liquid ROI includes empty air, or Pellet ROI misses the gel/pellet region, edit the ROI for this tube.")
                edit_key = f"edit_roi_{sample_id}"
                if st.button("Edit ROI for this tube", key=f"{edit_key}_button"):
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
    page_header("Feature Extraction")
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


def page_scoring() -> None:
    page_header("Scoring", "Review target on/off scoring and concentration response plots.")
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


def page_training() -> None:
    page_header("Training / Model Builder")
    st.write(
        "Train only after enough independent calibration strips exist. This page uses grouped validation and feature-based ML; CNN models are intentionally disabled."
    )
    st.info(
        "Training task: Target On/Off classification. This run compares blue-release threshold, "
        "composite-score threshold, logistic regression, random forest, and SVM using target_label. "
        "Concentration regression is not part of this workflow."
    )
    if not FEATURE_CSV.exists() or not SCORE_CSV.exists():
        st.info("Run Feature Extraction first.")
        return

    features = pd.read_csv(FEATURE_CSV)
    scores = pd.read_csv(SCORE_CSV)
    table = merge_feature_score_tables(features, scores)
    labeled = labeled_training_rows(table)
    if labeled.empty:
        st.info("No labeled training rows are available.")
        return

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

    lower = 0.4
    upper = 0.6
    st.caption(
        "Clinical Positive / Negative / Borderline probability cutoffs are adjusted on the Clinical Prediction page. "
        "The saved model bundle keeps defaults of Negative <= 0.4, Borderline 0.4-0.6, Positive >= 0.6."
    )

    train_disabled = not ready or len(selected_sample_ids) == 0 or selected_rows["target_label"].nunique() < 2
    if st.button("Train feature-based ML models", type="primary", disabled=train_disabled):
        report = train_feature_models(
            labeled,
            selected_sample_ids,
            group_col=group_col,
            output_dir=MODEL_DIR,
            lower_probability_threshold=lower,
            upper_probability_threshold=upper,
        )
        training_id = db_save_training_run(
            DB_PATH,
            model_type="Target On/Off feature-based ML",
            feature_set_name="image_features_and_normalized_scores",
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
                        if model_name in {"blue_release_threshold", "composite_score_threshold"}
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
    page_header("Clinical Prediction")
    st.write("Process a clinical strip with same-strip NTC and optional Strong Positive Control normalization.")
    current_model_path = active_model_path()
    if not current_model_path.exists():
        st.warning("No saved model found yet. You can still crop and score this strip, but final calls require a trained model.")

    existing_strips = strip_options_from_crop_metadata()
    source_options = ["Upload/register new clinical strip"]
    if not existing_strips.empty:
        source_options.append("Use existing registered strip")
    source_mode = st.radio(
        "Clinical strip source",
        source_options,
        index=1 if len(source_options) > 1 else 0,
        horizontal=True,
    )

    current = None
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

    color_brightness_correction_section(date_value, set_id, strip_id, crop_rows, group_id=group_id, strip_uid=strip_uid)
    crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
    image_path = image_path_from_crop_rows(crop_rows)
    if crop_rows.empty or image_path is None:
        return

    st.subheader("Review Boxes and Assign Roles")
    editable = crop_rows[["tube_position", "x", "y", "w", "h", "exclude", "bottom_trim_fraction", "source"]].copy()
    edited = st.data_editor(
        editable,
        hide_index=True,
        num_rows="fixed",
        key=f"predict_crop_editor_{strip_uid}",
    )
    st.image(draw_tube_overlay(image_path, edited.to_dict("records"), overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid)), use_container_width=True)

    if st.button("Save clinical crop boxes for ROI review"):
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
        save_initial_manifest_from_crops(cropped[CROP_METADATA_COLUMNS])
        st.success("Saved clinical crop boxes. Draw/check the ROI template below before prediction.")

    refreshed_prediction_crops = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)
    if refreshed_prediction_crops.get("crop_image_path", pd.Series(dtype=str)).map(is_existing_path).any():
        roi_template_editor(date_value, set_id, strip_id, refreshed_prediction_crops, group_id=group_id, strip_uid=strip_uid)

    role_rows = []
    columns = st.columns(4)
    for _, row in edited.sort_values("tube_position").iterrows():
        position = int(row["tube_position"])
        default_role = "NTC" if position == 1 else ("Strong Positive Control" if position == 2 else "Clinical Sample")
        with columns[(position - 1) % 4]:
            role = st.selectbox("Role", ROLES, index=ROLES.index(default_role), key=f"predict_role_{position}")
            sample_name = st.text_input("Sample", value=f"tube_{position:02d}", key=f"predict_sample_{position}")
            notes = st.text_input("Notes", value="", key=f"predict_notes_{position}")
        role_rows.append({"tube_position": position, "role": role, "sample_name": sample_name, "notes": notes})

    prediction_model_choice = "threshold_model"
    current_model_path = active_model_path()
    if current_model_path.exists():
        model_preview = load_model_bundle(current_model_path)
        available_modes = available_prediction_modes(model_preview)
        mode_labels = {
            "blue_release_threshold": "Blue-release threshold",
            "composite_score_threshold": "Composite score threshold",
            "threshold_model": "Threshold model",
            "logistic_regression": "Logistic regression",
            "random_forest": "Random forest",
            "svm": "SVM",
        }
        default_mode = (
            "blue_release_threshold"
            if "blue_release_threshold" in available_modes
            else ("threshold_model" if "threshold_model" in available_modes else model_preview.get("best_model_name", available_modes[0]))
        )
        default_index = available_modes.index(default_mode) if default_mode in available_modes else 0
        prediction_model_choice = st.selectbox(
            "Prediction model",
            available_modes,
            index=default_index,
            format_func=lambda value: mode_labels.get(value, value),
            help="Threshold model is available as the primary Target On/Off mode. Logistic regression, random forest, and SVM use the saved feature-based ML bundle.",
        )
        if prediction_model_choice in {"blue_release_threshold", "composite_score_threshold", "threshold_model"}:
            threshold_info = model_preview.get(prediction_model_choice, model_preview.get("threshold_model", {}))
            st.caption(
                f"Threshold mode uses `{threshold_info.get('score_column', 'normalized_score')}` "
                f"with cutoff {float(threshold_info.get('threshold', 0.5)):.4g}."
            )

    lower = st.slider("Negative / Borderline probability threshold", 0.0, 1.0, 0.4, 0.01, key="predict_lower")
    upper = st.slider("Borderline / Positive probability threshold", 0.0, 1.0, 0.6, 0.01, key="predict_upper")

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
                    qc_status="ok",
                    notes=role_row["notes"],
                    roi_template_id=roi_template_id,
                )
            )

        manifest = load_manifest(MANIFEST_PATH)
        manifest = upsert_rows(manifest, rows)
        save_manifest(manifest, MANIFEST_PATH)

        prediction_manifest = pd.DataFrame(rows)
        missing_prediction_rois = missing_roi_template_rows(prediction_manifest)
        if not missing_prediction_rois.empty:
            st.error("Prediction stopped because required Liquid/Pellet ROIs are missing for this strip.")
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
        table = table.merge(prediction_manifest[["sample_id", "sample_name", "notes"]], on="sample_id", how="left")

        st.subheader("Clinical Strip Scores")
        st.dataframe(scores, use_container_width=True)

        current_model_path = active_model_path()
        if current_model_path.exists():
            model_bundle = load_model_bundle(current_model_path)
            if prediction_model_choice == "composite_score_threshold":
                table, _ = apply_composite_score(table, model_bundle.get("composite_score"), prefer_table_anchors=True)
            clinical = table[table["role"] == "Clinical Sample"].copy()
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


def page_settings_server() -> None:
    page_header("Settings / Project")
    config = load_app_config()
    project_tab, database_tab, model_tab, export_tab, server_tab, reset_tab = st.tabs(
        ["Project", "Database", "Model", "Export", "Server", "Reset"]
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
                "assets/dpv_raw",
                "models",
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
        st.caption("SQLite is the main project storage. CSV files are optional exports for review/reporting.")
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


def main() -> None:
    ensure_project_dirs()
    st.set_page_config(page_title="ML-Assisted Cas12a Colorimetric Strip Analysis", layout="wide")
    st.title("ML-Assisted Cas12a Colorimetric Strip Analysis")
    st.caption("Feature-based image processing and Positive/Negative classification for hydrogel dye-release tube strips.")

    initial_page = page_from_query_param()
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
    elif page == "Upload / Register Strip":
        page_upload_register()
    elif page == "Crop Review":
        page_crop_review()
    elif page == "ROI Editor":
        page_roi_editor()
    elif page == "Tube Annotation":
        page_tube_annotation()
    elif page == "Feature Extraction":
        page_feature_extraction()
    elif page == "Scoring":
        page_scoring()
    elif page == "Training / Model Builder":
        page_training()
    elif page == "Clinical Prediction":
        page_predict_clinical_strip()
    elif page == "Delete Strip Data":
        page_delete_strip_data()
    elif page == "Settings":
        page_settings_server()


if __name__ == "__main__":
    main()
