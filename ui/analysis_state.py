"""Share analysis parameters and invalidate results when their inputs change.

The released workflow uses the previous application's default mask geometry.
These parameters also generate secondary features required by the fitted model.
"""

from src.database import get_connection
import pandas as pd
from ui.cache import clear_cached_project_tables, load_mask_features, load_mask_scores
from ui.config import DB_PATH, REPORT_DIR, MASK_FEATURE_CSV, MASK_SCORE_CSV


MASK_SETTINGS = {
    "central_width_fraction": 0.50,
    "upper_y_range": (0.30, 0.50),
    "lower_y_range": (0.55, 0.75),
    "hydrogel_dilation_px": 8,
    "min_area_px": 200,
    "use_area_balancing": True,
}


def invalidate_strip_analysis(strip_uid: str, *, invalidate_masks: bool = False) -> None:
    """Mark a whole strip stale because its control-normalized scores are interdependent."""
    with get_connection(DB_PATH) as conn:
        conn.execute("DELETE FROM predictions WHERE strip_uid = ?", (strip_uid,))
        sample_query = "SELECT sample_id FROM tubes WHERE strip_uid = ?"
        for table, column in [("mask_features", "feature_status"), ("mask_scores", "score_status")]:
            conn.execute(
                f"UPDATE {table} SET {column} = 'outdated' WHERE sample_id IN ({sample_query})",
                (strip_uid,),
            )
        if invalidate_masks:
            conn.execute(
                "UPDATE mask_records SET mask_status = 'outdated', annotation_status = 'source_changed' WHERE strip_uid = ?",
                (strip_uid,),
            )
    # Only current application-managed results are removed; unrelated strips remain.
    report = (REPORT_DIR / f"{strip_uid}_results.csv").resolve()
    if report.parent != REPORT_DIR.resolve():
        raise ValueError("Invalid strip identifier for result export.")
    report.unlink(missing_ok=True)
    for batch in [REPORT_DIR / "batch_results.csv", REPORT_DIR / "prediction_results.csv"]:
        if batch.exists():
            try:
                saved = pd.read_csv(batch)
            except pd.errors.EmptyDataError:
                batch.unlink()
            else:
                if "strip_uid" not in saved:
                    batch.unlink()
                elif saved["strip_uid"].astype(str).eq(strip_uid).any():
                    saved = saved[~saved["strip_uid"].astype(str).eq(strip_uid)]
                    saved.to_csv(batch, index=False)
    clear_cached_project_tables()
    for path, loader in [(MASK_FEATURE_CSV, load_mask_features), (MASK_SCORE_CSV, load_mask_scores)]:
        if path.exists():
            loader(DB_PATH).to_csv(path, index=False)
