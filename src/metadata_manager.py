"""Maintain portable CSV tables and stable strip/tube identifiers.

Schema migration fills older tables with current columns. Identity combines
experiment date, group, set, strip, and tube position to avoid ambiguous joins."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd


ROLES = [
    "NTC",
    "Strong Positive Control",
    "Standard / Calibration",
    "Clinical Sample",
    "Exclude",
]

QC_STATUS_OPTIONS = [
    "ok",
    "crop_fail",
    "roi_fail",
    "bubble",
    "tilted",
    "washing_background_high",
    "exclude",
]

MANIFEST_COLUMNS = [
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
    "roi_template_id",
]

CROP_METADATA_COLUMNS = [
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
    "tube_position",
    "x",
    "y",
    "w",
    "h",
    "exclude",
    "bottom_trim_fraction",
    "source",
    "crop_image_path",
]


def ensure_parent(path: str | Path) -> None:
    """Create the containing directory before a table is written."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def load_table(path: str | Path, columns: list[str]) -> pd.DataFrame:
    """Read a CSV or create an empty table with the expected columns."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=columns)
    df = pd.read_csv(path, dtype={"target_label": "object", "concentration_M": "object"})
    for column in columns:
        if column not in df.columns:
            df[column] = ""
    return df[columns]


def save_table(df: pd.DataFrame, path: str | Path, columns: list[str]) -> None:
    """Write a table using the expected column order after ensuring its directory exists."""
    ensure_parent(path)
    output = df.copy()
    for column in columns:
        if column not in output.columns:
            output[column] = ""
    output = output[columns]
    output.to_csv(path, index=False)


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Read the tube manifest through the module's schema-aware or cached loader."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    df = pd.read_csv(path, dtype={"target_label": "object", "concentration_M": "object"})
    df = migrate_manifest(df)
    return df[MANIFEST_COLUMNS]


def save_manifest(df: pd.DataFrame, path: str | Path) -> None:
    """Persist tube annotations through the module's CSV/database adapter."""
    save_table(migrate_manifest(df), path, MANIFEST_COLUMNS)


def load_crop_metadata(path: str | Path) -> pd.DataFrame:
    """Read crop records through the module's schema-aware or cached loader."""
    return migrate_crop_metadata(load_table(path, CROP_METADATA_COLUMNS))


def save_crop_metadata(df: pd.DataFrame, path: str | Path) -> None:
    """Write crop metadata with the current schema columns."""
    save_table(migrate_crop_metadata(df), path, CROP_METADATA_COLUMNS)


def clean_optional_text(value) -> str:
    """Normalize missing and whitespace-only optional text to an empty string."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "<na>"} else text


def date_token(date_value) -> str:
    """Convert an experiment date to the canonical identifier date token."""
    text = clean_optional_text(date_value)
    return text.replace("-", "")


def clean_identity_token(value: str, fallback: str = "unknown") -> str:
    """Normalize an identity component so it can be used safely in filenames and keys."""
    text = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(value).strip())
    text = "_".join(part for part in text.split("_") if part)
    return text or fallback


def normalize_group_id(group_id: str | None = "") -> str:
    """Standardize an optional experiment-group identifier."""
    return clean_optional_text(group_id) or "default_group"


def strip_uid_for(date_value, group_id: str = "", set_id: str = "", strip_id: str = "") -> str:
    """Combine date, group, set, and strip identifiers into a stable strip key."""
    return "_".join(
        [
            clean_identity_token(date_token(date_value) or "unknown_date", "unknown_date"),
            clean_identity_token(normalize_group_id(group_id), "default_group"),
            clean_identity_token(clean_optional_text(set_id) or "default_set", "default_set"),
            clean_identity_token(clean_optional_text(strip_id) or "strip", "strip"),
        ]
    )


def sample_id_for(
    date_value,
    set_id: str,
    strip_id: str,
    tube_position: int,
    group_id: str = "",
    strip_uid: str = "",
) -> str:
    """Append tube position to a strip identity to obtain a unique sample key."""
    uid = clean_optional_text(strip_uid) or strip_uid_for(date_value, group_id, set_id, strip_id)
    return f"{uid}_pos{int(tube_position):02d}"


def roi_template_id_for_strip(date_value, set_id: str, strip_id: str, group_id: str = "", strip_uid: str = "") -> str:
    """Build the stable strip-level ROI-template key."""
    uid = clean_optional_text(strip_uid) or strip_uid_for(date_value, group_id, set_id, strip_id)
    return f"{uid}_roi_template"


def roi_template_id_for_tube(
    date_value,
    set_id: str,
    strip_id: str,
    tube_position: int,
    group_id: str = "",
    strip_uid: str = "",
) -> str:
    """Build the stable tube-level ROI override key."""
    uid = clean_optional_text(strip_uid) or strip_uid_for(date_value, group_id, set_id, strip_id)
    return f"{uid}_pos{int(tube_position):02d}_roi_template"


def target_label_for_role(role: str) -> str:
    """Map assay role and concentration to a binary training label where applicable."""
    if role == "NTC":
        return "0"
    if role in {"Strong Positive Control", "Standard / Calibration"}:
        return "1"
    return ""


def clean_concentration_m(role: str, concentration_M: str | float | int | None) -> str:
    """Coerce an optional concentration to a numeric molar value."""
    if role in {"NTC", "Clinical Sample", "Exclude"}:
        return ""
    if concentration_M is None:
        return ""
    text = str(concentration_M).strip()
    if text.lower() in {"", "nan", "none"}:
        return ""
    return text


def concentration_label_from_value(concentration_M: str | float | int | None) -> str:
    """Format a numeric molar concentration for tables and plot labels."""
    if concentration_M is None:
        return ""
    text = str(concentration_M).strip()
    if text.lower() in {"", "nan", "none"}:
        return ""
    try:
        normalized = text.replace("−", "-").replace("×", "x").replace("X", "x")
        value = float(normalized)
    except ValueError:
        sci_match = re.fullmatch(r"\s*([+-]?\d+(?:\.\d+)?)\s*[\*x]\s*10\^?([+-]?\d+)\s*", normalized)
        power_match = re.fullmatch(r"\s*10\^?([+-]?\d+)\s*", normalized)
        if sci_match:
            value = float(sci_match.group(1)) * (10 ** int(sci_match.group(2)))
        elif power_match:
            value = 10 ** int(power_match.group(1))
        else:
            return ""
    if value <= 0:
        return ""

    units = [
        ("M", 1.0),
        ("mM", 1e-3),
        ("uM", 1e-6),
        ("nM", 1e-9),
        ("pM", 1e-12),
        ("fM", 1e-15),
        ("aM", 1e-18),
        ("zM", 1e-21),
        ("yM", 1e-24),
    ]
    for unit, factor in units:
        scaled = value / factor
        if 1 <= scaled < 1000:
            if abs(scaled - round(scaled)) < 1e-6:
                scaled_text = str(int(round(scaled)))
            else:
                scaled_text = f"{scaled:.3g}"
            return f"{scaled_text} {unit}"
    return f"{value:.3g} M"


def concentration_label_for_role(role: str, concentration_M: str | float | int | None = "") -> str:
    """Choose a control/sample label or formatted calibration concentration for the assay role."""
    if role == "NTC":
        return "No target"
    if role == "Exclude":
        return "Excluded"
    if role == "Clinical Sample":
        return concentration_label_from_value(concentration_M) or "Clinical"
    return concentration_label_from_value(concentration_M)


def migrate_crop_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Add current identity and crop columns to records from older table layouts."""
    output = df.copy()
    for column in CROP_METADATA_COLUMNS:
        if column not in output.columns:
            output[column] = ""
        output[column] = output[column].astype("object")
    for idx, row in output.iterrows():
        group_id = normalize_group_id(row.get("group_id", ""))
        strip_uid = str(row.get("strip_uid", "") or "").strip()
        if not strip_uid or strip_uid.lower() in {"nan", "none"}:
            strip_uid = strip_uid_for(
                row.get("date", "unknown_date"),
                group_id,
                row.get("set_id", "default_set"),
                row.get("strip_id", "strip"),
            )
        output.at[idx, "group_id"] = group_id
        output.at[idx, "strip_uid"] = strip_uid
    return output[CROP_METADATA_COLUMNS]


def migrate_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize older tube annotations to the current manifest schema and identifiers."""
    output = df.copy()
    if "condition" in output.columns:
        condition = output["condition"].fillna("").astype(str)
        if "reaction_time_min" not in output.columns:
            output["reaction_time_min"] = ""
        reaction = output["reaction_time_min"].fillna("").astype(str)
        parsed_minutes = condition.str.extract(r"(?i)\b(\d+(?:\.\d+)?)\s*min(?:ute)?s?\b", expand=False)
        output["reaction_time_min"] = reaction.mask(reaction.str.strip().eq(""), parsed_minutes.fillna(""))
        output = output.drop(columns=["condition"])

    for column in MANIFEST_COLUMNS:
        if column not in output.columns:
            output[column] = ""
        output[column] = output[column].astype("object")

    for idx, row in output.iterrows():
        group_id = normalize_group_id(row.get("group_id", ""))
        strip_uid = str(row.get("strip_uid", "") or "").strip()
        if not strip_uid or strip_uid.lower() in {"nan", "none"}:
            strip_uid = strip_uid_for(
                row.get("date", "unknown_date"),
                group_id,
                row.get("set_id", "default_set"),
                row.get("strip_id", "strip"),
            )
        role = row.get("role", "Clinical Sample")
        role = role if role in ROLES else "Clinical Sample"
        concentration_m = clean_concentration_m(role, row.get("concentration_M", ""))
        output.at[idx, "group_id"] = group_id
        output.at[idx, "strip_uid"] = strip_uid
        try:
            tube_position = int(float(row.get("tube_position", 0) or 0))
        except (TypeError, ValueError):
            tube_position = 0
        output.at[idx, "sample_id"] = sample_id_for(
            row.get("date", "unknown_date"),
            row.get("set_id", "default_set"),
            row.get("strip_id", "strip"),
            tube_position,
            group_id=group_id,
            strip_uid=strip_uid,
        )
        output.at[idx, "role"] = role
        output.at[idx, "concentration_M"] = concentration_m
        output.at[idx, "concentration_label"] = concentration_label_for_role(role, concentration_m)
        if role == "Clinical Sample":
            existing_target = str(row.get("target_label", "")).strip()
            if existing_target in {"0", "0.0"}:
                output.at[idx, "target_label"] = "0"
            elif existing_target in {"1", "1.0"}:
                output.at[idx, "target_label"] = "1"
            else:
                output.at[idx, "target_label"] = ""
        else:
            output.at[idx, "target_label"] = target_label_for_role(role)
        if not str(row.get("roi_template_id", "")).strip():
            output.at[idx, "roi_template_id"] = roi_template_id_for_strip(
                row.get("date", ""),
                row.get("set_id", ""),
                row.get("strip_id", ""),
                group_id=group_id,
                strip_uid=strip_uid,
            )
        qc_status = str(row.get("qc_status", "")).strip()
        output.at[idx, "qc_status"] = qc_status if qc_status in QC_STATUS_OPTIONS else "ok"

    return output[MANIFEST_COLUMNS]


def reference_roi_to_text(reference_roi: dict | str | None) -> str:
    """Serialize reference-region coordinates for tabular metadata storage."""
    if reference_roi in (None, "", "nan"):
        return ""
    if isinstance(reference_roi, str):
        return reference_roi
    return json.dumps(reference_roi, sort_keys=True)


def build_manifest_row(
    *,
    strip_uid: str = "",
    date,
    group_id: str = "",
    set_id: str,
    strip_id: str,
    tube_position: int,
    raw_image_path: str,
    corrected_image_path: str,
    crop_image_path: str,
    role: str = "Clinical Sample",
    sample_name: str = "",
    concentration_M: str | float = "",
    reaction_time_min: str | float = "",
    reference_used: bool = False,
    reference_roi: dict | str | None = None,
    qc_status: str = "ok",
    notes: str = "",
    roi_template_id: str = "",
) -> dict:
    """Assemble tube identity, role, concentration, QC, and ROI metadata into one record."""
    role = role if role in ROLES else "Clinical Sample"
    concentration_M = clean_concentration_m(role, concentration_M)
    group_id = normalize_group_id(group_id)
    strip_uid = str(strip_uid or "").strip() or strip_uid_for(date, group_id, set_id, strip_id)
    if not roi_template_id:
        roi_template_id = roi_template_id_for_strip(date, set_id, strip_id, group_id=group_id, strip_uid=strip_uid)
    return {
        "sample_id": sample_id_for(date, set_id, strip_id, tube_position, group_id=group_id, strip_uid=strip_uid),
        "strip_uid": strip_uid,
        "date": str(date),
        "group_id": group_id,
        "set_id": set_id,
        "strip_id": strip_id,
        "tube_position": int(tube_position),
        "role": role,
        "sample_name": sample_name,
        "concentration_M": concentration_M,
        "concentration_label": concentration_label_for_role(role, concentration_M),
        "target_label": target_label_for_role(role),
        "reaction_time_min": reaction_time_min,
        "qc_status": qc_status,
        "notes": notes,
        "raw_image_path": raw_image_path,
        "corrected_image_path": corrected_image_path,
        "crop_image_path": crop_image_path,
        "roi_template_id": roi_template_id,
    }


def upsert_rows(existing: pd.DataFrame, rows: Iterable[dict], key: str = "sample_id") -> pd.DataFrame:
    """Replace rows sharing the chosen identity keys and retain unrelated existing rows."""
    existing = existing.copy()
    if existing.empty:
        existing = pd.DataFrame(columns=MANIFEST_COLUMNS)
    incoming = pd.DataFrame(list(rows))
    if incoming.empty:
        return existing
    for column in MANIFEST_COLUMNS:
        if column not in incoming.columns:
            incoming[column] = ""
        if column not in existing.columns:
            existing[column] = ""
    existing = existing[~existing[key].isin(incoming[key])]
    combined = pd.concat([existing, incoming[MANIFEST_COLUMNS]], ignore_index=True)
    return combined.sort_values(["date", "group_id", "set_id", "strip_id", "tube_position"]).reset_index(drop=True)
