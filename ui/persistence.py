"""Synchronize CSV exports, ROI templates, and SQLite records.

These adapters retain the original portable identifiers and serialization.
Function-local UI imports defer mutually dependent services until invocation."""

from __future__ import annotations

from src.database import (
    get_connection,
    save_image_features as db_save_image_features,
    save_image_scores as db_save_image_scores,
    save_model_record as db_save_model_record,
    save_roi_override as db_save_roi_override,
    save_roi_template as db_save_roi_template,
    save_strip as db_save_strip,
    save_training_run as db_save_training_run,
    save_tube as db_save_tube,
)
from src.feature_extraction import FEATURE_COLUMNS
from src.metadata_manager import clean_optional_text, normalize_group_id, roi_template_id_for_strip, sample_id_for, save_crop_metadata, save_manifest as save_manifest_csv, strip_uid_for
from src.roi_manager import blank_template, load_roi_templates, save_roi_templates
from ui.cache import (
    load_crop_metadata,
    load_manifest,
)
from ui.config import (
    CORRECTED_DIR,
    CROPS_DIR,
    CROP_METADATA_PATH,
    DB_PATH,
    FEATURE_CSV,
    MANIFEST_PATH,
    MODEL_DIR,
    MODEL_PATH,
    PROJECT_DATA,
    RAW_DIR,
    ROI_QC_DIR,
    ROI_TEMPLATE_PATH,
    SCORE_CSV,
    TUBE_ROI_OVERRIDE_PATH,
)
import json
import pandas as pd


def sync_crop_metadata_to_db(crop_meta: pd.DataFrame) -> None:
    """Upsert strip and crop records from the reviewed crop table into SQLite."""
    from ui.metadata import db_strip_id, portable_project_file_path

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
    """Persist tube annotations and linked strip records from manifest rows."""
    from ui.metadata import db_strip_id, portable_project_file_path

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
    """Persist tube annotations through the module's CSV/database adapter."""
    save_manifest_csv(df, path)
    sync_manifest_to_db(load_manifest(path))


def sync_roi_templates_to_db(templates: pd.DataFrame, *, overrides: bool = False) -> None:
    """Serialize strip templates and tube overrides into their database tables."""
    from ui.metadata import db_strip_id
    from ui.widgets import roi_rect_dict, tube_body_mask_dict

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
    """Persist each selected image-feature row using its stable sample identity."""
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
    """Persist each selected legacy score row and its control normalization metadata."""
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
    """Build a current sample-identity lookup from crop and manifest records."""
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
    """Rewrite legacy feature/score identifiers using the canonical tube lookup."""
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
    """Apply identity migration to each existing feature and score export."""
    return {
        "features": migrate_feature_score_identity_file(FEATURE_CSV),
        "scores": migrate_feature_score_identity_file(SCORE_CSV),
    }


def sync_existing_csvs_to_db() -> None:
    """Import existing metadata, ROI, feature, score, and model exports into SQLite."""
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
    """Recreate compatible CSV exports from saved SQLite records when needed."""
    from ui.metadata import abs_project_path, strip_id_from_db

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
    """Read the separate table of tube-specific ROI overrides."""
    return load_roi_templates(TUBE_ROI_OVERRIDE_PATH)


