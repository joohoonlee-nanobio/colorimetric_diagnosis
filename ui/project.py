"""Initialize and migrate the currently configured project.

Startup creates local folders and synchronizes older CSV/SQLite records.
The startup marker avoids repeating full migration on every Streamlit rerun."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from src.database import (
    get_connection,
    init_db,
    prune_legacy_duplicate_records,
)
from src.roi_manager import (
    load_roi_templates,
    save_roi_templates,
    upsert_template,
)
from ui.config import ANALYSIS_CROPS_DIR, ASSETS, CONFIG_DATA_DIR, CORRECTED_DIR, CROPS_DIR, CROP_METADATA_PATH, CROP_MODEL_DIR, DB_PATH, DPV_RAW_DIR, FEATURE_CSV, FEATURE_DIR, LEGACY_DATA, LEGACY_METADATA_DIR, LEGACY_OUTPUTS, MANIFEST_PATH, MASK_ARCHIVE_DIR, MASK_DIR, MASK_OVERLAY_DIR, METADATA_DIR, MODEL_DIR, MODEL_PATH, OVERLAY_DIR, PLOT_DIR, PROJECT_DATA, RAW_DIR, REPORT_DIR, ROI_QC_DIR, ROI_TEMPLATE_PATH, ROOT, SCORE_CSV, SCORE_DIR, STARTUP_SYNC_MARKER, TUBE_ROI_OVERRIDE_PATH
import json
import pandas as pd
import shutil


def ensure_project_dirs() -> None:
    """Create local project folders, initialize SQLite, and run required compatibility synchronization."""
    from ui.persistence import (
        hydrate_csv_exports_from_db,
        migrate_feature_score_identity_files,
        sync_existing_csvs_to_db,
        sync_features_to_db,
        sync_scores_to_db,
    )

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
    # A public model release initializes only model files/registry, never assay rows.
    from src.pretrained import install_pretrained_models
    install_pretrained_models(PROJECT_DATA, ROOT / 'pretrained_models')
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
    """Copy missing legacy files into the new layout without replacing existing destination entries."""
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
    """Check whether an empty database has existing CSV/model files requiring initial import."""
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
    """Copy legacy project artifacts into the current directory layout and normalize ROI exports."""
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
    """Move tube-scoped ROI rows from the strip template table into the override table."""
    from ui.persistence import load_tube_roi_overrides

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


