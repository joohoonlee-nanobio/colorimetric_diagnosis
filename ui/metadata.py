"""Resolve sample identities, manage strip tables, and update project files.

This service layer connects reviewed crop metadata to annotations and saved
records. Deletion helpers check project paths before removing referenced files."""

from __future__ import annotations

from PIL import Image
from pathlib import Path
from src.database import (
    get_connection,
    init_db,
    save_color_correction as db_save_color_correction,
    save_strip as db_save_strip,
)
from src.metadata_manager import (
    CROP_METADATA_COLUMNS,
    MANIFEST_COLUMNS,
    build_manifest_row,
    clean_optional_text,
    normalize_group_id,
    roi_template_id_for_strip,
    sample_id_for,
    save_crop_metadata,
    strip_uid_for,
    upsert_rows,
)
from ui.cache import load_crop_metadata, load_manifest
from ui.config import COLOR_CORRECTION_COLUMNS, COLOR_CORRECTION_PATH, CORRECTED_DIR, CROP_METADATA_PATH, DB_PATH, MANIFEST_PATH, MODEL_PATH, OVERLAY_DIR, PROJECT_DATA, QC_OPTIONS, RAW_DIR
from ui.navigation import clean_token
import json
import pandas as pd
import streamlit as st


def is_existing_path(value) -> bool:
    """Reject empty/missing path values and check whether the referenced file exists."""
    if value is None or pd.isna(value):
        return False
    text = str(value).strip()
    return bool(text) and text.lower() != "nan" and Path(text).exists()


def json_text(value: dict | list | tuple) -> str:
    """Serialize a value as JSON text for metadata fields."""
    return json.dumps(value, sort_keys=True)


def row_is_excluded(row: pd.Series | dict) -> bool:
    """Interpret role and QC fields to determine whether a tube should be excluded."""
    data = row.to_dict() if isinstance(row, pd.Series) else row
    role = str(data.get("role", "")).strip()
    qc_status = str(data.get("qc_status", "")).strip().lower()
    return role == "Exclude" or qc_status == "exclude"


def db_strip_id(date_value, set_id: str, strip_id: str, group_id: str = "", strip_uid: str = "") -> str:
    """Resolve the canonical strip identity used for database synchronization."""
    return clean_optional_text(strip_uid) or strip_uid_for(date_value, group_id, set_id, strip_id)


def strip_id_from_db(value: str) -> str:
    """Extract the display strip identifier from stored identity metadata."""
    parts = str(value).split("__", 2)
    return parts[2] if len(parts) == 3 else str(value)


def strip_display_label(row: pd.Series | dict) -> str:
    """Format experiment identifiers into a readable strip-selection label."""
    data = row.to_dict() if isinstance(row, pd.Series) else row
    return f"{data.get('date', '')} | {data.get('group_id', 'default_group')} | {data.get('set_id', '')} | {data.get('strip_id', '')}"


def abs_project_path(value) -> str:
    """Resolve stored relative paths against the active project while handling missing values."""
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
    """Resolve stored file references using project-relative compatibility rules."""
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
    """Find the registered active model artifact, falling back to the default model path."""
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


def strip_prefix(date_value, group_id: str, set_id: str, strip_id: str, strip_uid: str = "") -> str:
    """Build the shared filename prefix from a strip's stable identity."""
    return str(strip_uid or "").strip() or strip_uid_for(date_value, group_id, set_id, strip_id)


def raw_image_path(date_value, group_id: str, set_id: str, strip_id: str, strip_uid: str = "") -> Path:
    """Build the preserved raw-image filename for a strip."""
    return RAW_DIR / f"{strip_prefix(date_value, group_id, set_id, strip_id, strip_uid)}_raw.jpg"


def corrected_image_path(date_value, group_id: str, set_id: str, strip_id: str, strip_uid: str = "") -> Path:
    """Build the separately saved corrected-image filename for a strip."""
    return CORRECTED_DIR / f"{strip_prefix(date_value, group_id, set_id, strip_id, strip_uid)}_corrected.jpg"


def overlay_image_path(date_value, group_id: str, set_id: str, strip_id: str, strip_uid: str = "") -> Path:
    """Build the tube-crop overlay filename for a strip."""
    return OVERLAY_DIR / f"{strip_prefix(date_value, group_id, set_id, strip_id, strip_uid)}_overlay.jpg"


def save_uploaded_image(uploaded_file, date_value, group_id: str, set_id: str, strip_id: str, strip_uid: str = "") -> Path:
    """Decode uploaded image bytes and save them in the project's image format."""
    path = raw_image_path(date_value, group_id, set_id, strip_id, strip_uid)
    image = Image.open(uploaded_file).convert("RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="JPEG", quality=95)
    return path


def upsert_crop_metadata(rows_df: pd.DataFrame) -> pd.DataFrame:
    """Merge reviewed crop rows into the saved crop table and synchronize their database records."""
    from ui.persistence import sync_crop_metadata_to_db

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
    """Build unique strip-selector labels from registered crop rows."""
    crop_meta = load_crop_metadata(CROP_METADATA_PATH)
    if crop_meta.empty:
        return pd.DataFrame(columns=["strip_uid", "date", "group_id", "set_id", "strip_id", "label"])
    return strip_options_from_frame(crop_meta)


def strip_options_from_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build unique labeled strip choices from any table carrying strip identity fields."""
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


def group_id_selector(prefix: str, default_group: str = "group01") -> str:
    """Collect an experiment-group identifier without a separate project-management workflow."""
    value = st.text_input("Experiment group", value=default_group, key=f"{prefix}_group")
    return normalize_group_id(clean_token(value, "group01"))


def select_registered_strip(label: str = "Registered strip") -> dict | None:
    """Render a registered-strip selector and return its associated crop rows."""
    strips = strip_options_from_crop_metadata()
    if strips.empty:
        st.info("Register a strip image in Image Preparation.")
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
    st.session_state["current_strip"] = row.to_dict()
    return {
        "strip_uid": str(row["strip_uid"]),
        "date": str(row["date"]),
        "group_id": str(row["group_id"]),
        "set_id": str(row["set_id"]),
        "strip_id": str(row["strip_id"]),
    }


def crop_rows_for_strip(date_value: str = "", set_id: str = "", strip_id: str = "", strip_uid: str = "") -> pd.DataFrame:
    """Select crop records matching a stable strip identity or its legacy fields."""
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
    """Select tube annotations matching a stable strip identity or its legacy fields."""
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
    """Choose an available corrected or raw strip image from crop metadata."""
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
    """Check that all required rectangle fields contain usable crop geometry."""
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
    """Infer the registered number of tube positions from crop metadata."""
    if crop_rows.empty or "tube_position" not in crop_rows.columns:
        return int(default)
    positions = pd.to_numeric(crop_rows["tube_position"], errors="coerce").dropna()
    if positions.empty:
        return max(1, int(len(crop_rows) or default))
    return max(1, int(max(len(positions), positions.max())))


def save_initial_manifest_from_crops(crop_rows: pd.DataFrame) -> None:
    """Create initial tube-annotation rows from the reviewed strip crop records."""
    from ui.persistence import save_manifest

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


def save_color_correction_record(record: dict) -> None:
    """Save correction mode, reference ROI, channel statistics, and image provenance."""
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
