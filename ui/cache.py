"""Cache project reads using file modification times and sizes.

Public loaders return copies so callers cannot mutate the cached DataFrame.
Write operations can explicitly clear caches when a rerun needs fresh rows."""

from __future__ import annotations

from pathlib import Path
from src.database import (
    load_mask_features as db_load_mask_features,
    load_mask_records as db_load_mask_records,
    load_mask_scores as db_load_mask_scores,
    load_project_summary as db_load_project_summary,
)
from src.metadata_manager import (
    load_crop_metadata as metadata_load_crop_metadata,
    load_manifest as metadata_load_manifest,
)
from ui.config import CROP_MODEL_DIR, PROJECT_DATA
import streamlit as st


def file_cache_stamp(path: str | Path) -> tuple[int, int]:
    """Use file modification time and size as a cache-invalidation token."""
    path = Path(path)
    if not path.exists():
        return (0, 0)
    stat = path.stat()
    return (int(stat.st_mtime_ns), int(stat.st_size))


def directory_cache_stamp(path: str | Path, pattern: str = "*.json") -> tuple[int, int, int]:
    """Summarize matching model metadata files to invalidate cached model listings after changes."""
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
    """Cache schema-aware manifest reads under the supplied path and file-change token."""
    return metadata_load_manifest(Path(path_value))


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Read the tube manifest through the module's schema-aware or cached loader."""
    return cached_load_manifest(str(Path(path)), file_cache_stamp(path)).copy()


@st.cache_data(show_spinner=False)
def cached_load_crop_metadata(path_value: str, cache_stamp: tuple[int, int]) -> pd.DataFrame:
    """Cache migrated crop-table reads under the supplied path and file-change token."""
    return metadata_load_crop_metadata(Path(path_value))


def load_crop_metadata(path: str | Path) -> pd.DataFrame:
    """Read crop records through the module's schema-aware or cached loader."""
    return cached_load_crop_metadata(str(Path(path)), file_cache_stamp(path)).copy()


@st.cache_data(show_spinner=False)
def cached_load_mask_records(db_path_value: str, cache_stamp: tuple[int, int]) -> pd.DataFrame:
    """Cache SQLite mask-record reads until the database file stamp changes."""
    return db_load_mask_records(Path(db_path_value))


def load_mask_records(db_path: str | Path) -> pd.DataFrame:
    """Read mask metadata and review states from SQLite through the module's loader."""
    return cached_load_mask_records(str(Path(db_path)), file_cache_stamp(db_path)).copy()


@st.cache_data(show_spinner=False)
def cached_load_mask_features(db_path_value: str, cache_stamp: tuple[int, int]) -> pd.DataFrame:
    """Cache expanded SQLite feature rows until the database file stamp changes."""
    return db_load_mask_features(Path(db_path_value))


def load_mask_features(db_path: str | Path) -> pd.DataFrame:
    """Read saved feature mappings and expand them into a tabular representation."""
    return cached_load_mask_features(str(Path(db_path)), file_cache_stamp(db_path)).copy()


@st.cache_data(show_spinner=False)
def cached_load_mask_scores(db_path_value: str, cache_stamp: tuple[int, int]) -> pd.DataFrame:
    """Cache SQLite score-table reads until the database file stamp changes."""
    return db_load_mask_scores(Path(db_path_value))


def load_mask_scores(db_path: str | Path) -> pd.DataFrame:
    """Read the persisted per-sample mask-score table."""
    return cached_load_mask_scores(str(Path(db_path)), file_cache_stamp(db_path)).copy()


@st.cache_data(show_spinner=False)
def cached_load_project_summary(
    db_path_value: str,
    project_root_value: str,
    cache_stamp: tuple[int, int],
) -> dict:
    """Cache database counts and path checks using the supplied database stamp and project root."""
    return db_load_project_summary(Path(db_path_value), Path(project_root_value))


def load_project_summary(db_path: str | Path, project_root: str | Path | None = None) -> dict:
    """Collect database row counts, active-model details, integrity status, and missing-file checks."""
    root = Path(project_root or Path(db_path).parent)
    return dict(cached_load_project_summary(str(Path(db_path)), str(root), file_cache_stamp(db_path)))


@st.cache_data(show_spinner=False)
def cached_list_crop_models(project_root_value: str, cache_stamp: tuple[int, int, int]) -> pd.DataFrame:
    """Cache crop-model metadata discovery using a directory-change token."""
    from src.crop_model import list_crop_models

    return list_crop_models(Path(project_root_value))


def load_crop_model_table() -> pd.DataFrame:
    """Return a copy of crop-model metadata using the current model-directory stamp."""
    return cached_list_crop_models(str(PROJECT_DATA), directory_cache_stamp(CROP_MODEL_DIR)).copy()


@st.cache_data(show_spinner=False)
def cached_list_segmentation_models(project_root_value: str, cache_stamp: tuple[int, int, int]) -> pd.DataFrame:
    """Cache segmentation-model metadata discovery using a directory-change token."""
    from src.mask_model import list_segmentation_models

    return list_segmentation_models(Path(project_root_value))


def clear_cached_project_tables() -> None:
    # call this after direct DB/CSV writes when the same rerun needs freshly written rows.
    """Invalidate all project-table caches after writes that must be visible immediately."""
    cached_load_manifest.clear()
    cached_load_crop_metadata.clear()
    cached_load_mask_records.clear()
    cached_load_mask_features.clear()
    cached_load_mask_scores.clear()
    cached_load_project_summary.clear()
    cached_list_crop_models.clear()
    cached_list_segmentation_models.clear()
