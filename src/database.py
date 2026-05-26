from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _clean_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.generic):
        return value.item()
    return value


def _json(value: Any) -> str:
    value = _clean_value(value)
    if value is None or value == "":
        return ""
    return json.dumps(value, sort_keys=True)


def _float_or_none(value: Any) -> float | None:
    value = _clean_value(value)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> int | None:
    value = _clean_value(value)
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _rel_path(value: Any, project_root: str | Path | None) -> str:
    value = _clean_value(value)
    if value in (None, ""):
        return ""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    path = Path(text)
    if not path.is_absolute():
        return path.as_posix()
    if project_root is None:
        return path.as_posix()
    try:
        return path.resolve().relative_to(Path(project_root).resolve()).as_posix()
    except (OSError, ValueError):
        return path.as_posix()


def _abs_path(value: str, project_root: str | Path) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    return Path(project_root) / path


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str | Path) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS strips (
                strip_uid TEXT PRIMARY KEY,
                strip_id TEXT,
                date TEXT,
                group_id TEXT,
                set_id TEXT,
                reaction_time_min REAL,
                raw_image_path TEXT,
                corrected_image_path TEXT,
                correction_mode TEXT,
                created_at TEXT,
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS tubes (
                sample_id TEXT PRIMARY KEY,
                strip_uid TEXT,
                strip_id TEXT,
                date TEXT,
                group_id TEXT,
                set_id TEXT,
                tube_position INTEGER,
                crop_image_path TEXT,
                roi_overlay_path TEXT,
                role TEXT,
                sample_name TEXT,
                concentration_M REAL,
                concentration_label TEXT,
                target_label INTEGER,
                qc_status TEXT,
                notes TEXT,
                created_at TEXT,
                crop_box_json TEXT,
                FOREIGN KEY(strip_uid) REFERENCES strips(strip_uid)
            );

            CREATE TABLE IF NOT EXISTS color_corrections (
                correction_id TEXT PRIMARY KEY,
                strip_uid TEXT,
                strip_id TEXT,
                mode TEXT,
                reference_roi_json TEXT,
                measured_rgb_before_json TEXT,
                measured_rgb_after_json TEXT,
                target_rgb_json TEXT,
                channel_gains_json TEXT,
                created_at TEXT,
                FOREIGN KEY(strip_uid) REFERENCES strips(strip_uid)
            );

            CREATE TABLE IF NOT EXISTS roi_templates (
                roi_template_id TEXT PRIMARY KEY,
                strip_uid TEXT,
                strip_id TEXT,
                liquid_roi_json TEXT,
                pellet_roi_json TEXT,
                background_roi_json TEXT,
                tube_body_mask_json TEXT,
                mask_type TEXT,
                coordinate_type TEXT,
                created_at TEXT,
                FOREIGN KEY(strip_uid) REFERENCES strips(strip_uid)
            );

            CREATE TABLE IF NOT EXISTS tube_roi_overrides (
                override_id TEXT PRIMARY KEY,
                sample_id TEXT,
                liquid_roi_json TEXT,
                pellet_roi_json TEXT,
                background_roi_json TEXT,
                tube_body_mask_json TEXT,
                mask_type TEXT,
                created_at TEXT,
                FOREIGN KEY(sample_id) REFERENCES tubes(sample_id)
            );

            CREATE TABLE IF NOT EXISTS image_features (
                sample_id TEXT PRIMARY KEY,
                feature_json TEXT,
                created_at TEXT,
                FOREIGN KEY(sample_id) REFERENCES tubes(sample_id)
            );

            CREATE TABLE IF NOT EXISTS image_scores (
                sample_id TEXT PRIMARY KEY,
                raw_score REAL,
                secondary_raw_score REAL,
                ntc_normalized_score REAL,
                normalized_score REAL,
                normalized_score_clipped REAL,
                score_metric_used TEXT,
                created_at TEXT,
                FOREIGN KEY(sample_id) REFERENCES tubes(sample_id)
            );

            CREATE TABLE IF NOT EXISTS training_runs (
                training_id TEXT PRIMARY KEY,
                model_type TEXT,
                feature_set_name TEXT,
                feature_columns_json TEXT,
                target_column TEXT,
                validation_method TEXT,
                group_column TEXT,
                selected_strip_uids_json TEXT,
                metrics_json TEXT,
                created_at TEXT,
                notes TEXT
            );

            CREATE TABLE IF NOT EXISTS model_registry (
                model_id TEXT PRIMARY KEY,
                training_id TEXT,
                model_type TEXT,
                model_path TEXT,
                selected_features_path TEXT,
                training_report_path TEXT,
                is_active INTEGER,
                created_at TEXT,
                FOREIGN KEY(training_id) REFERENCES training_runs(training_id)
            );

            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY,
                model_id TEXT,
                sample_id TEXT,
                strip_uid TEXT,
                strip_id TEXT,
                normalized_score REAL,
                positive_probability REAL,
                final_call TEXT,
                qc_status TEXT,
                created_at TEXT,
                FOREIGN KEY(model_id) REFERENCES model_registry(model_id),
                FOREIGN KEY(sample_id) REFERENCES tubes(sample_id)
            );
            """
        )
        _ensure_column(conn, "roi_templates", "tube_body_mask_json", "TEXT")
        _ensure_column(conn, "roi_templates", "mask_type", "TEXT")
        _ensure_column(conn, "tube_roi_overrides", "tube_body_mask_json", "TEXT")
        _ensure_column(conn, "tube_roi_overrides", "mask_type", "TEXT")
        _ensure_column(conn, "strips", "strip_uid", "TEXT")
        _ensure_column(conn, "strips", "group_id", "TEXT")
        _ensure_column(conn, "strips", "display_strip_id", "TEXT")
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_strips_strip_uid ON strips(strip_uid)")
        _ensure_column(conn, "tubes", "strip_uid", "TEXT")
        _ensure_column(conn, "tubes", "date", "TEXT")
        _ensure_column(conn, "tubes", "group_id", "TEXT")
        _ensure_column(conn, "tubes", "set_id", "TEXT")
        _ensure_column(conn, "color_corrections", "strip_uid", "TEXT")
        _ensure_column(conn, "roi_templates", "strip_uid", "TEXT")
        _ensure_column(conn, "training_runs", "selected_strip_uids_json", "TEXT")
        _ensure_column(conn, "predictions", "strip_uid", "TEXT")
        conn.execute("UPDATE strips SET strip_uid = strip_id WHERE (strip_uid IS NULL OR strip_uid = '')")
        conn.execute("UPDATE strips SET display_strip_id = strip_id WHERE (display_strip_id IS NULL OR display_strip_id = '')")
        conn.execute("UPDATE tubes SET strip_uid = strip_id WHERE (strip_uid IS NULL OR strip_uid = '')")
        conn.execute("UPDATE roi_templates SET strip_uid = strip_id WHERE (strip_uid IS NULL OR strip_uid = '')")
        conn.execute("UPDATE color_corrections SET strip_uid = strip_id WHERE (strip_uid IS NULL OR strip_uid = '')")
        conn.execute("UPDATE predictions SET strip_uid = strip_id WHERE (strip_uid IS NULL OR strip_uid = '')")


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, column_type: str) -> None:
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")


def _primary_key_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})") if int(row["pk"] or 0) > 0}


def prune_legacy_duplicate_records(db_path: str | Path) -> dict[str, int]:
    """Remove pre-strip_uid duplicate DB rows after migrating dependent records."""
    counts = {
        "legacy_strips": 0,
        "legacy_tubes": 0,
        "remapped_samples": 0,
        "deleted_dependent_rows": 0,
    }
    with get_connection(db_path) as conn:
        pairs = conn.execute(
            """
            SELECT
                old.strip_uid AS old_uid,
                old.strip_id AS old_strip_id,
                canonical.strip_uid AS canonical_uid,
                canonical.strip_id AS canonical_strip_id
            FROM strips old
            JOIN strips canonical
                ON COALESCE(old.raw_image_path, '') <> ''
               AND old.raw_image_path = canonical.raw_image_path
               AND old.rowid <> canonical.rowid
            WHERE
                (
                    instr(COALESCE(old.strip_uid, ''), '__') > 0
                    OR instr(COALESCE(old.strip_id, ''), '__') > 0
                    OR COALESCE(old.group_id, '') = ''
                )
                AND instr(COALESCE(canonical.strip_uid, ''), '__') = 0
                AND COALESCE(canonical.group_id, '') <> ''
            """
        ).fetchall()
        by_old_uid: dict[str, sqlite3.Row] = {}
        for row in pairs:
            old_uid = _stripped(row["old_uid"], _stripped(row["old_strip_id"]))
            if old_uid:
                by_old_uid[old_uid] = row
        if not by_old_uid:
            return counts

        sample_map: dict[str, tuple[str, str, str]] = {}
        for old_uid, row in by_old_uid.items():
            old_keys = [old_uid, _stripped(row["old_strip_id"], old_uid)]
            canonical_uid = _stripped(row["canonical_uid"])
            canonical_strip_id = _stripped(row["canonical_strip_id"], canonical_uid)
            placeholders = ",".join("?" for _ in old_keys)
            rows = conn.execute(
                f"""
                SELECT old.sample_id AS old_sample_id, canonical.sample_id AS canonical_sample_id
                FROM tubes old
                JOIN tubes canonical
                    ON COALESCE(old.crop_image_path, '') <> ''
                   AND old.crop_image_path = canonical.crop_image_path
                   AND old.sample_id <> canonical.sample_id
                WHERE (old.strip_uid IN ({placeholders}) OR old.strip_id IN ({placeholders}))
                  AND canonical.strip_uid = ?
                """,
                [*old_keys, *old_keys, canonical_uid],
            ).fetchall()
            for sample_row in rows:
                sample_map[str(sample_row["old_sample_id"])] = (
                    str(sample_row["canonical_sample_id"]),
                    canonical_uid,
                    canonical_strip_id,
                )

        for old_sample_id, (canonical_sample_id, canonical_uid, canonical_strip_id) in sample_map.items():
            for table in ["image_features", "image_scores", "tube_roi_overrides"]:
                existing = conn.execute(
                    f"SELECT 1 FROM {table} WHERE sample_id = ? LIMIT 1",
                    (canonical_sample_id,),
                ).fetchone()
                if existing:
                    cursor = conn.execute(f"DELETE FROM {table} WHERE sample_id = ?", (old_sample_id,))
                    counts["deleted_dependent_rows"] += cursor.rowcount if cursor.rowcount > 0 else 0
                else:
                    cursor = conn.execute(
                        f"UPDATE {table} SET sample_id = ? WHERE sample_id = ?",
                        (canonical_sample_id, old_sample_id),
                    )
                    if cursor.rowcount > 0:
                        counts["remapped_samples"] += cursor.rowcount
            conn.execute(
                """
                UPDATE predictions
                SET sample_id = ?, strip_uid = ?, strip_id = ?
                WHERE sample_id = ?
                """,
                (canonical_sample_id, canonical_uid, canonical_strip_id, old_sample_id),
            )

        for old_uid, row in by_old_uid.items():
            old_keys = [old_uid, _stripped(row["old_strip_id"], old_uid)]
            canonical_uid = _stripped(row["canonical_uid"])
            canonical_strip_id = _stripped(row["canonical_strip_id"], canonical_uid)
            placeholders = ",".join("?" for _ in old_keys)
            conn.execute(
                f"""
                UPDATE color_corrections
                SET strip_uid = ?, strip_id = ?
                WHERE strip_uid IN ({placeholders}) OR strip_id IN ({placeholders})
                """,
                [canonical_uid, canonical_strip_id, *old_keys, *old_keys],
            )
            cursor = conn.execute(
                f"DELETE FROM tubes WHERE strip_uid IN ({placeholders}) OR strip_id IN ({placeholders})",
                [*old_keys, *old_keys],
            )
            counts["legacy_tubes"] += cursor.rowcount if cursor.rowcount > 0 else 0
            cursor = conn.execute(
                f"DELETE FROM strips WHERE strip_uid IN ({placeholders}) OR strip_id IN ({placeholders})",
                [*old_keys, *old_keys],
            )
            counts["legacy_strips"] += cursor.rowcount if cursor.rowcount > 0 else 0
    return counts


def _stripped(value: Any, fallback: str = "") -> str:
    value = _clean_value(value)
    if value in (None, ""):
        return fallback
    text = str(value).strip()
    return text if text and text.lower() != "nan" else fallback


def save_strip(
    db_path: str | Path,
    *,
    strip_id: str,
    strip_uid: str | None = None,
    date: str = "",
    group_id: str = "",
    set_id: str = "",
    reaction_time_min: Any = None,
    raw_image_path: Any = "",
    corrected_image_path: Any = "",
    correction_mode: str = "",
    notes: str = "",
    project_root: str | Path | None = None,
) -> None:
    init_db(db_path)
    uid = _stripped(strip_uid, _stripped(strip_id, "strip"))
    visible_strip_id = _stripped(strip_id, uid)
    with get_connection(db_path) as conn:
        pk_cols = _primary_key_columns(conn, "strips")
        if "strip_uid" in pk_cols:
            insert_strip_uid = uid
            insert_strip_id = visible_strip_id
            conflict_column = "strip_uid"
        else:
            # Backward-compatible database: the historical strip_id primary key stores the internal uid.
            insert_strip_uid = uid
            insert_strip_id = uid
            conflict_column = "strip_id"
        conn.execute(
            f"""
            INSERT INTO strips (
                strip_uid, strip_id, display_strip_id, date, group_id, set_id,
                reaction_time_min, raw_image_path, corrected_image_path,
                correction_mode, created_at, notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT({conflict_column}) DO UPDATE SET
                strip_uid=excluded.strip_uid,
                date=excluded.date,
                group_id=excluded.group_id,
                set_id=excluded.set_id,
                display_strip_id=excluded.display_strip_id,
                reaction_time_min=excluded.reaction_time_min,
                raw_image_path=excluded.raw_image_path,
                corrected_image_path=excluded.corrected_image_path,
                correction_mode=excluded.correction_mode,
                notes=excluded.notes
            """,
            (
                insert_strip_uid,
                insert_strip_id,
                visible_strip_id,
                str(date),
                str(group_id),
                str(set_id),
                _float_or_none(reaction_time_min),
                _rel_path(raw_image_path, project_root),
                _rel_path(corrected_image_path, project_root),
                correction_mode,
                _now(),
                notes,
            ),
        )


def save_tube(
    db_path: str | Path,
    *,
    sample_id: str,
    strip_id: str,
    strip_uid: str | None = None,
    date: str = "",
    group_id: str = "",
    set_id: str = "",
    tube_position: int,
    crop_image_path: Any = "",
    roi_overlay_path: Any = "",
    role: str = "",
    sample_name: str = "",
    concentration_M: Any = None,
    concentration_label: str = "",
    target_label: Any = None,
    qc_status: str = "",
    notes: str = "",
    crop_box: dict | None = None,
    project_root: str | Path | None = None,
) -> None:
    init_db(db_path)
    uid = _stripped(strip_uid, _stripped(strip_id, "strip"))
    visible_strip_id = _stripped(strip_id, uid)
    with get_connection(db_path) as conn:
        strips_legacy_pk = "strip_id" in _primary_key_columns(conn, "strips")
        insert_strip_id = uid if strips_legacy_pk else visible_strip_id
        conn.execute(
            """
            INSERT INTO tubes (
                sample_id, strip_uid, strip_id, date, group_id, set_id,
                tube_position, crop_image_path, roi_overlay_path, role, sample_name,
                concentration_M, concentration_label, target_label, qc_status,
                notes, created_at, crop_box_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(sample_id) DO UPDATE SET
                strip_uid=excluded.strip_uid,
                strip_id=excluded.strip_id,
                date=excluded.date,
                group_id=excluded.group_id,
                set_id=excluded.set_id,
                tube_position=excluded.tube_position,
                crop_image_path=excluded.crop_image_path,
                roi_overlay_path=excluded.roi_overlay_path,
                role=excluded.role,
                sample_name=excluded.sample_name,
                concentration_M=excluded.concentration_M,
                concentration_label=excluded.concentration_label,
                target_label=excluded.target_label,
                qc_status=excluded.qc_status,
                notes=excluded.notes,
                crop_box_json=excluded.crop_box_json
            """,
            (
                sample_id,
                uid,
                insert_strip_id,
                str(date),
                str(group_id),
                str(set_id),
                int(tube_position),
                _rel_path(crop_image_path, project_root),
                _rel_path(roi_overlay_path, project_root),
                role,
                sample_name,
                _float_or_none(concentration_M),
                concentration_label,
                _int_or_none(target_label),
                qc_status,
                notes,
                _now(),
                _json(crop_box),
            ),
        )


def save_roi_template(
    db_path: str | Path,
    *,
    roi_template_id: str,
    strip_id: str,
    strip_uid: str | None = None,
    liquid_roi: Any = None,
    pellet_roi: Any = None,
    background_roi: Any = None,
    tube_body_mask: Any = None,
    mask_type: str = "",
    coordinate_type: str = "fractional_relative_to_resized_crop",
) -> None:
    init_db(db_path)
    uid = _stripped(strip_uid, _stripped(strip_id, "strip"))
    visible_strip_id = _stripped(strip_id, uid)
    with get_connection(db_path) as conn:
        strips_legacy_pk = "strip_id" in _primary_key_columns(conn, "strips")
        insert_strip_id = uid if strips_legacy_pk else visible_strip_id
        conn.execute(
            """
            INSERT INTO roi_templates (
                roi_template_id, strip_uid, strip_id, liquid_roi_json, pellet_roi_json,
                background_roi_json, tube_body_mask_json, mask_type, coordinate_type, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(roi_template_id) DO UPDATE SET
                strip_uid=excluded.strip_uid,
                strip_id=excluded.strip_id,
                liquid_roi_json=excluded.liquid_roi_json,
                pellet_roi_json=excluded.pellet_roi_json,
                background_roi_json=excluded.background_roi_json,
                tube_body_mask_json=excluded.tube_body_mask_json,
                mask_type=excluded.mask_type,
                coordinate_type=excluded.coordinate_type
            """,
            (
                roi_template_id,
                uid,
                insert_strip_id,
                _json(liquid_roi),
                _json(pellet_roi),
                _json(background_roi),
                _json(tube_body_mask),
                mask_type,
                coordinate_type,
                _now(),
            ),
        )


def save_roi_override(
    db_path: str | Path,
    *,
    override_id: str,
    sample_id: str,
    liquid_roi: Any = None,
    pellet_roi: Any = None,
    background_roi: Any = None,
    tube_body_mask: Any = None,
    mask_type: str = "",
) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO tube_roi_overrides (
                override_id, sample_id, liquid_roi_json, pellet_roi_json,
                background_roi_json, tube_body_mask_json, mask_type, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(override_id) DO UPDATE SET
                sample_id=excluded.sample_id,
                liquid_roi_json=excluded.liquid_roi_json,
                pellet_roi_json=excluded.pellet_roi_json,
                background_roi_json=excluded.background_roi_json,
                tube_body_mask_json=excluded.tube_body_mask_json,
                mask_type=excluded.mask_type
            """,
            (
                override_id,
                sample_id,
                _json(liquid_roi),
                _json(pellet_roi),
                _json(background_roi),
                _json(tube_body_mask),
                mask_type,
                _now(),
            ),
        )


def save_color_correction(
    db_path: str | Path,
    *,
    correction_id: str | None = None,
    strip_id: str,
    strip_uid: str | None = None,
    mode: str,
    reference_roi: Any = None,
    measured_rgb_before: Any = None,
    measured_rgb_after: Any = None,
    target_rgb: Any = None,
    channel_gains: Any = None,
) -> str:
    init_db(db_path)
    uid = _stripped(strip_uid, _stripped(strip_id, "strip"))
    visible_strip_id = _stripped(strip_id, uid)
    correction_id = correction_id or f"{uid}_correction_{uuid.uuid4().hex[:8]}"
    with get_connection(db_path) as conn:
        strips_legacy_pk = "strip_id" in _primary_key_columns(conn, "strips")
        insert_strip_id = uid if strips_legacy_pk else visible_strip_id
        conn.execute(
            """
            INSERT INTO color_corrections (
                correction_id, strip_uid, strip_id, mode, reference_roi_json,
                measured_rgb_before_json, measured_rgb_after_json, target_rgb_json,
                channel_gains_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(correction_id) DO UPDATE SET
                strip_uid=excluded.strip_uid,
                strip_id=excluded.strip_id,
                mode=excluded.mode,
                reference_roi_json=excluded.reference_roi_json,
                measured_rgb_before_json=excluded.measured_rgb_before_json,
                measured_rgb_after_json=excluded.measured_rgb_after_json,
                target_rgb_json=excluded.target_rgb_json,
                channel_gains_json=excluded.channel_gains_json
            """,
            (
                correction_id,
                uid,
                insert_strip_id,
                mode,
                _json(reference_roi),
                _json(measured_rgb_before),
                _json(measured_rgb_after),
                _json(target_rgb),
                _json(channel_gains),
                _now(),
            ),
        )
    return correction_id


def save_image_features(db_path: str | Path, *, sample_id: str, feature_values: dict) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO image_features (sample_id, feature_json, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(sample_id) DO UPDATE SET
                feature_json=excluded.feature_json,
                created_at=excluded.created_at
            """,
            (sample_id, _json(feature_values), _now()),
        )


def save_image_scores(
    db_path: str | Path,
    *,
    sample_id: str,
    raw_score: Any = None,
    secondary_raw_score: Any = None,
    ntc_normalized_score: Any = None,
    normalized_score: Any = None,
    normalized_score_clipped: Any = None,
    score_metric_used: str = "blue_release_score",
) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO image_scores (
                sample_id, raw_score, secondary_raw_score, ntc_normalized_score,
                normalized_score, normalized_score_clipped, score_metric_used, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(sample_id) DO UPDATE SET
                raw_score=excluded.raw_score,
                secondary_raw_score=excluded.secondary_raw_score,
                ntc_normalized_score=excluded.ntc_normalized_score,
                normalized_score=excluded.normalized_score,
                normalized_score_clipped=excluded.normalized_score_clipped,
                score_metric_used=excluded.score_metric_used,
                created_at=excluded.created_at
            """,
            (
                sample_id,
                _float_or_none(raw_score),
                _float_or_none(secondary_raw_score),
                _float_or_none(ntc_normalized_score),
                _float_or_none(normalized_score),
                _float_or_none(normalized_score_clipped),
                score_metric_used,
                _now(),
            ),
        )


def save_training_run(
    db_path: str | Path,
    *,
    training_id: str | None = None,
    model_type: str,
    feature_set_name: str,
    feature_columns: list[str],
    target_column: str,
    validation_method: str,
    group_column: str,
    metrics: dict,
    selected_strip_uids: list[str] | None = None,
    notes: str = "",
) -> str:
    init_db(db_path)
    training_id = training_id or f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO training_runs (
                training_id, model_type, feature_set_name, feature_columns_json,
                target_column, validation_method, group_column, selected_strip_uids_json,
                metrics_json, created_at, notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(training_id) DO UPDATE SET
                model_type=excluded.model_type,
                feature_set_name=excluded.feature_set_name,
                feature_columns_json=excluded.feature_columns_json,
                target_column=excluded.target_column,
                validation_method=excluded.validation_method,
                group_column=excluded.group_column,
                selected_strip_uids_json=excluded.selected_strip_uids_json,
                metrics_json=excluded.metrics_json,
                notes=excluded.notes
            """,
            (
                training_id,
                model_type,
                feature_set_name,
                _json(feature_columns),
                target_column,
                validation_method,
                group_column,
                _json(selected_strip_uids or []),
                _json(metrics),
                _now(),
                notes,
            ),
        )
    return training_id


def save_model_record(
    db_path: str | Path,
    *,
    model_id: str | None = None,
    training_id: str,
    model_type: str,
    model_path: Any,
    selected_features_path: Any = "",
    training_report_path: Any = "",
    is_active: bool = True,
    project_root: str | Path | None = None,
) -> str:
    init_db(db_path)
    model_id = model_id or f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    with get_connection(db_path) as conn:
        if is_active:
            conn.execute("UPDATE model_registry SET is_active = 0")
        conn.execute(
            """
            INSERT INTO model_registry (
                model_id, training_id, model_type, model_path, selected_features_path,
                training_report_path, is_active, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_id) DO UPDATE SET
                training_id=excluded.training_id,
                model_type=excluded.model_type,
                model_path=excluded.model_path,
                selected_features_path=excluded.selected_features_path,
                training_report_path=excluded.training_report_path,
                is_active=excluded.is_active
            """,
            (
                model_id,
                training_id,
                model_type,
                _rel_path(model_path, project_root),
                _rel_path(selected_features_path, project_root),
                _rel_path(training_report_path, project_root),
                int(bool(is_active)),
                _now(),
            ),
        )
    return model_id


def save_prediction_result(
    db_path: str | Path,
    *,
    prediction_id: str | None = None,
    model_id: str | None = None,
    sample_id: str,
    strip_id: str,
    strip_uid: str | None = None,
    normalized_score: Any = None,
    positive_probability: Any = None,
    final_call: str = "",
    qc_status: str = "",
) -> str:
    init_db(db_path)
    uid = _stripped(strip_uid, _stripped(strip_id, "strip"))
    visible_strip_id = _stripped(strip_id, uid)
    prediction_id = prediction_id or f"prediction_{sample_id}_{uuid.uuid4().hex[:8]}"
    with get_connection(db_path) as conn:
        strips_legacy_pk = "strip_id" in _primary_key_columns(conn, "strips")
        insert_strip_id = uid if strips_legacy_pk else visible_strip_id
        conn.execute(
            """
            INSERT INTO predictions (
                prediction_id, model_id, sample_id, strip_uid, strip_id, normalized_score,
                positive_probability, final_call, qc_status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(prediction_id) DO UPDATE SET
                model_id=excluded.model_id,
                sample_id=excluded.sample_id,
                strip_uid=excluded.strip_uid,
                strip_id=excluded.strip_id,
                normalized_score=excluded.normalized_score,
                positive_probability=excluded.positive_probability,
                final_call=excluded.final_call,
                qc_status=excluded.qc_status
            """,
            (
                prediction_id,
                model_id,
                sample_id,
                uid,
                insert_strip_id,
                _float_or_none(normalized_score),
                _float_or_none(positive_probability),
                final_call,
                qc_status,
                _now(),
            ),
        )
    return prediction_id


def _table_count(conn: sqlite3.Connection, table: str) -> int:
    return int(conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"])


def _missing_referenced_files(conn: sqlite3.Connection, project_root: str | Path) -> list[str]:
    checks: list[tuple[str, str]] = []
    for row in conn.execute("SELECT raw_image_path, corrected_image_path FROM strips"):
        checks.extend([("raw_image_path", row["raw_image_path"]), ("corrected_image_path", row["corrected_image_path"])])
    for row in conn.execute("SELECT crop_image_path, roi_overlay_path FROM tubes"):
        checks.extend([("crop_image_path", row["crop_image_path"]), ("roi_overlay_path", row["roi_overlay_path"])])
    for row in conn.execute("SELECT model_path, selected_features_path, training_report_path FROM model_registry"):
        checks.extend(
            [
                ("model_path", row["model_path"]),
                ("selected_features_path", row["selected_features_path"]),
                ("training_report_path", row["training_report_path"]),
            ]
        )
    missing = []
    for label, value in checks:
        if value and not _abs_path(value, project_root).exists():
            missing.append(f"{label}: {value}")
    return missing


def load_project_summary(db_path: str | Path, project_root: str | Path | None = None) -> dict:
    init_db(db_path)
    project_root = Path(project_root or Path(db_path).parent)
    with get_connection(db_path) as conn:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        active = conn.execute("SELECT * FROM model_registry WHERE is_active = 1 ORDER BY created_at DESC LIMIT 1").fetchone()
        tube_count = _table_count(conn, "tubes")
        feature_count = _table_count(conn, "image_features")
        score_count = _table_count(conn, "image_scores")
        return {
            "db_path": str(Path(db_path)),
            "project_root": str(project_root),
            "strips": _table_count(conn, "strips"),
            "tubes": tube_count,
            "feature_rows": feature_count,
            "score_rows": score_count,
            "training_runs": _table_count(conn, "training_runs"),
            "prediction_rows": _table_count(conn, "predictions"),
            "active_model": dict(active) if active else None,
            "integrity_check": integrity,
            "features_without_tubes": int(
                conn.execute(
                    "SELECT COUNT(*) FROM image_features f LEFT JOIN tubes t ON f.sample_id = t.sample_id WHERE t.sample_id IS NULL"
                ).fetchone()[0]
            ),
            "tubes_without_features": max(tube_count - feature_count, 0),
            "missing_files": _missing_referenced_files(conn, project_root),
        }


def _write_zip_tree(
    zf: zipfile.ZipFile,
    source: Path,
    arcname: str,
    skip_path: Path | None = None,
    skip_project_bundles: bool = False,
) -> None:
    if not source.exists():
        return
    if source.is_file():
        if skip_path and source.resolve() == skip_path.resolve():
            return
        if skip_project_bundles and source.suffix.lower() == ".zip":
            return
        zf.write(source, arcname)
        return
    for path in source.rglob("*"):
        if path.is_dir():
            continue
        if skip_path and path.resolve() == skip_path.resolve():
            continue
        if skip_project_bundles and path.suffix.lower() == ".zip":
            continue
        if path.name == ".startup_sync_complete.json":
            continue
        zf.write(path, str(Path(arcname) / path.relative_to(source)).replace("\\", "/"))


def export_project_bundle(
    project_root: str | Path,
    zip_path: str | Path | None = None,
    db_path: str | Path | None = None,
) -> Path:
    project_root = Path(project_root)
    db_path = Path(db_path or project_root / "app.db")
    init_db(db_path)
    prune_legacy_duplicate_records(db_path)
    if zip_path is None:
        zip_path = project_root / "outputs" / "reports" / f"project_bundle_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    app_root = project_root.parent
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _write_zip_tree(zf, db_path, "app.db", skip_path=zip_path)
        for folder in [
            "assets/raw_images",
            "assets/corrected_images",
            "assets/cropped_tubes",
            "assets/roi_qc",
            "models",
            "outputs/plots",
            "config",
        ]:
            _write_zip_tree(zf, project_root / folder, folder, skip_path=zip_path)
        _write_zip_tree(
            zf,
            project_root / "outputs/reports",
            "outputs/reports",
            skip_path=zip_path,
            skip_project_bundles=True,
        )
        for name in ["README.md", "requirements.txt"]:
            candidate = app_root / name
            if candidate.exists():
                zf.write(candidate, name)
        app_config = app_root / "config.json"
        if app_config.exists():
            zf.write(app_config, "config/config.json")
    return zip_path


def import_project_bundle(zip_file: str | Path, destination_dir: str | Path) -> dict:
    destination_dir = Path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    zip_path = Path(zip_file)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (destination_dir / member.filename).resolve()
            if destination_dir.resolve() not in target.parents and target != destination_dir.resolve():
                raise ValueError(f"Refusing to extract unsafe path: {member.filename}")
        zf.extractall(destination_dir)
    db_path = destination_dir / "app.db"
    if not db_path.exists():
        raise FileNotFoundError("Imported bundle does not contain app.db.")
    init_db(db_path)
    prune_legacy_duplicate_records(db_path)
    return load_project_summary(db_path, destination_dir)


def export_csv_tables(db_path: str | Path, output_dir: str | Path) -> dict[str, str]:
    init_db(db_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    with get_connection(db_path) as conn:
        strips = pd.read_sql_query("SELECT * FROM strips", conn)
        tubes = pd.read_sql_query("SELECT * FROM tubes", conn)
        if not tubes.empty:
            if "strip_uid" in strips.columns and "strip_uid" in tubes.columns:
                strip_columns = [
                    column
                    for column in [
                        "strip_uid",
                        "display_strip_id",
                        "strip_id",
                        "date",
                        "group_id",
                        "set_id",
                        "reaction_time_min",
                        "raw_image_path",
                        "corrected_image_path",
                    ]
                    if column in strips.columns
                ]
                manifest = tubes.merge(strips[strip_columns], on="strip_uid", how="left", suffixes=("", "_strip"))
                if "display_strip_id" in manifest.columns:
                    manifest["strip_id"] = manifest["display_strip_id"].fillna("").mask(
                        manifest["display_strip_id"].fillna("").astype(str).str.strip().eq(""),
                        manifest.get("strip_id", ""),
                    )
                for column in ["date", "group_id", "set_id"]:
                    strip_column = f"{column}_strip"
                    if strip_column in manifest.columns:
                        manifest[column] = manifest.get(column, "").fillna("").mask(
                            manifest.get(column, "").fillna("").astype(str).str.strip().eq(""),
                            manifest[strip_column],
                        )
            else:
                manifest = tubes.merge(
                    strips[["strip_id", "date", "set_id", "reaction_time_min", "raw_image_path", "corrected_image_path"]],
                    on="strip_id",
                    how="left",
                )
            columns = [
                "sample_id",
                "strip_uid",
                "date",
                "group_id",
                "set_id",
                "strip_id",
                "tube_position",
                "role",
                "sample_name",
                "concentration_M",
                "concentration_label",
                "target_label",
                "reaction_time_min",
                "qc_status",
                "notes",
                "raw_image_path",
                "corrected_image_path",
                "crop_image_path",
            ]
            path = output_dir / "manifest.csv"
            manifest[[column for column in columns if column in manifest.columns]].to_csv(path, index=False)
            outputs["manifest"] = str(path)

        features = pd.read_sql_query("SELECT sample_id, feature_json FROM image_features", conn)
        if not features.empty:
            records = []
            for _, row in features.iterrows():
                values = json.loads(row["feature_json"] or "{}")
                values["sample_id"] = row["sample_id"]
                records.append(values)
            path = output_dir / "image_features.csv"
            pd.DataFrame(records).to_csv(path, index=False)
            outputs["image_features"] = str(path)

        scores = pd.read_sql_query("SELECT * FROM image_scores", conn)
        if not scores.empty:
            path = output_dir / "image_scores.csv"
            scores.to_csv(path, index=False)
            outputs["image_scores"] = str(path)

        predictions = pd.read_sql_query("SELECT * FROM predictions", conn)
        if not predictions.empty:
            path = output_dir / "prediction_results.csv"
            predictions.to_csv(path, index=False)
            outputs["prediction_results"] = str(path)
    return outputs


def copy_project_file(src: str | Path, dst: str | Path) -> None:
    src = Path(src)
    dst = Path(dst)
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return
    shutil.copy2(src, dst)
