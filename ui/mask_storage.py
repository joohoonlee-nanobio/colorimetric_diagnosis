"""Manage mask records and derived feature exports.

Previous mask files are archived automatically before manual correction. Feature recomputation reads saved
mask images, writes per-sample measurements, and refreshes same-strip scores."""

from __future__ import annotations

from PIL import Image
from datetime import datetime
from pathlib import Path
from src.database import (
    get_connection,
    save_mask_features as db_save_mask_features,
    save_mask_record as db_save_mask_record,
    save_mask_scores as db_save_mask_scores,
)
from ui.controls import normalize_with_assigned_controls
from src.roi_manager import (
    mask_points_from_canvas_json,
    sort_polygon_points_clockwise,
)
from ui.cache import (
    load_manifest,
    load_mask_features,
    load_mask_records,
    load_mask_scores,
)
from ui.canvas import st_canvas
from ui.config import ADVANCED_MASK_TYPES, ANALYSIS_CROPS_DIR, DB_PATH, MANIFEST_PATH, MASK_ARCHIVE_DIR, MASK_DIR, MASK_FEATURE_CSV, MASK_OVERLAY_DIR, MASK_SCORE_CSV, PROJECT_DATA
from ui.metadata import row_is_excluded
import json
import pandas as pd
import shutil
import streamlit as st


def mask_overlay_path_for_sample(sample_id: str) -> Path:
    """Return the mask-review overlay path for a sample."""
    return MASK_OVERLAY_DIR / f"{sample_id}_mask_overlay.png"


def analysis_crop_path_for_sample(sample_id: str) -> Path:
    """Return the fixed-resolution analysis image path for a sample."""
    return ANALYSIS_CROPS_DIR / f"{sample_id}_analysis.png"


def mask_records_for_sample(mask_records: pd.DataFrame, sample_id: str) -> pd.DataFrame:
    """Select all saved mask-type records belonging to one sample."""
    if mask_records.empty or "sample_id" not in mask_records.columns:
        return pd.DataFrame()
    return mask_records[mask_records["sample_id"].astype(str) == str(sample_id)].copy()


def _mask_record_path(mask_row: pd.Series | dict) -> Path | None:
    """Resolve a mask-record path against the active project, handling empty values."""
    data = mask_row.to_dict() if isinstance(mask_row, pd.Series) else mask_row
    value = str(data.get("mask_path", "") or "").strip()
    if not value or value.lower() == "nan":
        return None
    path = Path(value)
    return path if path.is_absolute() else PROJECT_DATA / path


def archive_mask_files_for_sample(sample_id: str, reason: str = "before_overwrite") -> int:
    """Copy existing mask artifacts into an archive before replacing a sample's masks."""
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


def _save_mask_output_records(sample_row: pd.Series | dict, outputs: dict, status: str = "auto") -> None:
    """Persist generated mask paths and statuses for all output mask types."""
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
    """Update review/annotation status on existing mask records without regenerating images."""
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
    """Render a point-based mask editor over the sample image."""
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
    """Rasterize reviewed polygon vertices and save the manually corrected mask."""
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
    """Refresh CSV copies of the current mask-feature and mask-score tables."""
    features = load_mask_features(DB_PATH)
    scores = load_mask_scores(DB_PATH)
    if not features.empty:
        MASK_FEATURE_CSV.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(MASK_FEATURE_CSV, index=False)
    if not scores.empty:
        MASK_SCORE_CSV.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(MASK_SCORE_CSV, index=False)


def _save_mask_scores_from_features(sample_id: str, features: dict) -> None:
    """Compute same-strip scores from feature rows and persist selected sample results."""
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
    """Recalculate composite values using current features and same-strip control context."""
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
    rows = normalize_with_assigned_controls(rows)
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
    """Read saved sample masks, extract features, store results, and refresh their scores."""
    from src.mask_analysis import compute_features_for_saved_masks

    computed = 0
    computed_ids = []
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
        computed_ids.append(sample_id)
    if computed:
        _refresh_mask_composites_for_samples(computed_ids, write_scores=write_scores)
    _write_mask_feature_score_exports()
    return {"computed": computed, "scored": scored, "skipped": skipped}


