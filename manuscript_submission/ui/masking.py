"""Apply the pretrained segmentation forest and review its masks in one stage.

Only reviewed tube-body and hydrogel masks enter quantitative analysis. Derived
liquid regions retain the geometry used by the released feature pipeline.
"""

import pandas as pd
import streamlit as st

from src.mask_model import active_segmentation_model, load_segmentation_model, predict_masks_for_row
from ui.analysis_state import MASK_SETTINGS, invalidate_strip_analysis
from ui.batch import select_strip_batch
from ui.cache import load_mask_records
from ui.config import DB_PATH, PROJECT_DATA
from ui.metadata import crop_rows_for_strip, is_existing_path, manifest_rows_for_strip, row_is_excluded, select_registered_strip
from ui.mask_storage import _draw_point_mask_editor, _mask_record_path, _save_corrected_polygon_mask, _save_mask_output_records, _update_existing_mask_status, analysis_crop_path_for_sample, mask_overlay_path_for_sample


def strip_analysis_rows(selected: dict | None = None, *, allow_missing_optional_pc: bool = False) -> tuple[dict | None, pd.DataFrame]:
    """Select one complete strip, retaining its controls for within-strip normalization."""
    selected = selected or select_registered_strip()
    if not selected:
        return None, pd.DataFrame()
    crops = crop_rows_for_strip(strip_uid=selected["strip_uid"])
    rows = manifest_rows_for_strip(strip_uid=selected["strip_uid"])
    checked_crops = crops
    if allow_missing_optional_pc and not rows.empty and not crops.empty:
        required_positions = set(rows.loc[~rows["role"].eq("Strong Positive Control") & ~rows.apply(row_is_excluded, axis=1), "tube_position"])
        checked_crops = crops[crops["tube_position"].isin(required_positions)]
        if not required_positions <= set(checked_crops["tube_position"]):
            return selected, pd.DataFrame()
    if checked_crops.empty or not checked_crops["crop_image_path"].map(is_existing_path).all():
        st.info("Save all tube crops in Image Preparation before continuing.")
        return selected, pd.DataFrame()
    if rows.empty:
        st.info("Save tube crops and assign assay roles in Image Preparation.")
        return selected, rows
    rows = rows[~rows.apply(row_is_excluded, axis=1)].copy()
    return selected, rows.sort_values("tube_position")


def primary_mask_state(records: pd.DataFrame, sample_id: str) -> str:
    """Require both existing primary masks to be reviewed; derived masks cannot override this decision."""
    if records.empty:
        return "Missing"
    primary = records[
        records["sample_id"].astype(str).eq(sample_id)
        & records["mask_type"].isin(["tube_body", "hydrogel"])
    ]
    statuses = set(primary["mask_status"].fillna("")) | set(primary["annotation_status"].fillna(""))
    if "excluded" in statuses:
        return "Excluded"
    if "source_changed" in statuses:
        return "Source changed"
    if len(primary) != 2 or not analysis_crop_path_for_sample(sample_id).is_file():
        return "Missing"
    for _, row in primary.iterrows():
        path = _mask_record_path(row)
        if path is None or not path.is_file():
            return "Missing"
    if statuses & {"outdated", "needs_manual_correction", "difficult"}:
        return "Requires correction"
    approved = {"accepted", "manually_corrected"}
    if all(str(row["mask_status"]) in approved or str(row["annotation_status"]) in approved for _, row in primary.iterrows()):
        return "Reviewed"
    return "Pending review"


def segment_strip_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Load the forest once and process each strip independently, reporting partial failures."""
    records = load_mask_records(DB_PATH)
    states = rows["sample_id"].map(lambda sample_id: primary_mask_state(records, str(sample_id)))
    candidates = rows[~states.isin(["Reviewed", "Excluded"])]
    if candidates.empty:
        return pd.DataFrame([{"Status": "All selected masks are already reviewed or excluded"}])
    bundle = load_segmentation_model(PROJECT_DATA)
    results = []
    for uid, group in candidates.groupby("strip_uid", sort=False):
        completed = 0
        try:
            invalidate_strip_analysis(str(uid))
            for _, row in group.iterrows():
                outputs = predict_masks_for_row(row, PROJECT_DATA, model_bundle=bundle, **MASK_SETTINGS)
                _save_mask_output_records(row, outputs, status="model_predicted")
                completed += 1
            status = "Ready for mask verification"
        except Exception as exc:
            status = f"Failed: {exc}"
        results.append({"Strip": str(uid), "Segmented tubes": completed, "Status": status})
    return pd.DataFrame(results)


def page_segmentation() -> None:
    """Generate missing/unreviewed masks, inspect overlays, and save visual review decisions."""
    st.header("Segmentation")
    st.caption("Identify the tube body and hydrogel, then verify the regions used for signal measurement.")
    strips = select_strip_batch()
    if strips.empty:
        return
    batches = [strip_analysis_rows(strip.to_dict())[1] for _, strip in strips.iterrows()]
    batches = [batch for batch in batches if not batch.empty]
    if not batches:
        return
    rows = pd.concat(batches, ignore_index=True)
    strip_labels = dict(zip(strips["strip_uid"], strips["label"]))
    sample_strips = dict(zip(rows["sample_id"].astype(str), rows["strip_uid"].astype(str)))
    records = load_mask_records(DB_PATH)
    states = {str(row.sample_id): primary_mask_state(records, str(row.sample_id)) for row in rows.itertuples()}
    model = active_segmentation_model(PROJECT_DATA)
    if model:
        st.caption(f"Segmentation model: {model.get('model_id', '')}")
    else:
        st.warning("The pretrained segmentation model is unavailable. Restore the released model files.")
    candidates = rows[rows["sample_id"].map(states).isin(["Missing", "Pending review", "Requires correction", "Source changed"])]
    if st.button("Segment unreviewed tubes", type="primary", disabled=model is None or candidates.empty):
        # Reviewed/excluded masks are retained; manual corrections remain available below.
        with st.spinner("Applying the pretrained segmentation model..."):
            try:
                st.dataframe(segment_strip_rows(rows), hide_index=True, width="stretch")
            except Exception as exc:
                st.error(f"Segmentation could not complete: {exc}")
                return
        records = load_mask_records(DB_PATH)
        states = {str(row.sample_id): primary_mask_state(records, str(row.sample_id)) for row in rows.itertuples()}

    st.subheader("Mask verification")
    if st.session_state.pop("_reset_mask_decisions", False):
        for sample_id in states:
            st.session_state[f"mask_decision_{sample_id}"] = "No change"
    decisions = []
    columns = st.columns(4)
    for index, row in enumerate(rows.itertuples()):
        sample_id = str(row.sample_id)
        with columns[index % 4]:
            st.markdown(f"**Tube {int(row.tube_position)}**")
            st.caption(strip_labels[str(row.strip_uid)])
            st.caption(f"{row.role} · {states[sample_id]}")
            image = analysis_crop_path_for_sample(sample_id)
            overlay = mask_overlay_path_for_sample(sample_id)
            if image.exists():
                st.image(str(image), caption="Tube image", width="stretch")
            if overlay.exists():
                st.image(str(overlay), caption="Segmentation overlay", width="stretch")
            decision = st.selectbox(
                "Review decision", ["No change", "Accept", "Requires correction", "Exclude"],
                key=f"mask_decision_{sample_id}", disabled=states[sample_id] in {"Missing", "Source changed"},
            )
            decisions.append((sample_id, decision if states[sample_id] not in {"Missing", "Source changed"} else "No change"))
    if st.button("Save mask review", disabled=all(value == "No change" for _, value in decisions)):
        status_map = {"Accept": ("accepted", "accepted"), "Requires correction": ("outdated", "needs_manual_correction"), "Exclude": ("excluded", "excluded")}
        changed_strips = set()
        for sample_id, decision in decisions:
            if decision in status_map:
                _update_existing_mask_status(sample_id, sample_strips[sample_id], *status_map[decision])
                changed_strips.add(sample_strips[sample_id])
        for uid in changed_strips:
            invalidate_strip_analysis(uid)
        st.session_state["_reset_mask_decisions"] = True
        st.rerun()

    with st.expander("Manual boundary correction"):
        available = [str(row.sample_id) for row in rows.itertuples()
                     if states[str(row.sample_id)] != "Source changed"
                     and analysis_crop_path_for_sample(str(row.sample_id)).exists()]
        if not available:
            st.info("Generate segmentation masks before editing boundaries.")
            return
        labels = {str(row.sample_id): f"{strip_labels[str(row.strip_uid)]} · Tube {int(row.tube_position)}" for row in rows.itertuples()}
        sample_id = st.selectbox("Tube to correct", available, format_func=labels.get)
        kind = st.radio("Region", ["tube_body", "hydrogel"], format_func=lambda value: value.replace("_", " ").capitalize(), horizontal=True)
        points = _draw_point_mask_editor(
            "Mark at least three boundary points around the region, then save the polygon.",
            analysis_crop_path_for_sample(sample_id), key=f"boundary_{sample_id}_{kind}",
        )
        if st.button("Save corrected boundary", disabled=not points or len(points) < 3):
            _save_corrected_polygon_mask(sample_id, sample_strips[sample_id], kind, points)
            # Refresh the overlay immediately; feature/score records remain stale until analysis.
            from src.mask_analysis import compute_features_for_saved_masks
            compute_features_for_saved_masks(PROJECT_DATA, sample_id, **MASK_SETTINGS)
            invalidate_strip_analysis(sample_strips[sample_id])
            st.rerun()
