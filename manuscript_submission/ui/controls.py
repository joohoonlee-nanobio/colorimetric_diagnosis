"""Assign explicit same-strip controls without using test-sample ground truth.

NTCs are required for historical LR centering. Synthetic positive controls
are optional analytical references and never scale LR inputs.
"""

import numpy as np
import pandas as pd
import streamlit as st
from src.historical_inference import normalize_with_assigned_controls
from src.metadata_manager import concentration_label_for_role, target_label_for_role, upsert_rows
from ui.analysis_state import invalidate_strip_analysis
from ui.cache import load_manifest, load_mask_records
from ui.config import DB_PATH, MANIFEST_PATH
from ui.metadata import row_is_excluded
from ui.persistence import save_manifest


def control_issue(rows: pd.DataFrame) -> str:
    """Report missing eligible control roles before any feature calculation or prediction."""
    roles = set(rows["role"]) if not rows.empty else set()
    missing = [label for role, label in [("NTC", "NTC")] if role not in roles]
    return "Assign a reviewed, non-excluded " + " and ".join(missing) + "." if missing else ""


def save_control_assignments(assignments: dict[str, tuple[list[str], list[str]]]) -> None:
    """Validate the complete batch before saving roles and invalidating changed strips."""
    manifest = load_manifest(MANIFEST_PATH)
    updates = []
    changed = []
    masks = load_mask_records(DB_PATH)
    excluded_masks = set(masks.loc[masks["mask_status"].eq("excluded"), "sample_id"].astype(str)) if not masks.empty else set()
    for uid, (ntc_ids, positive_ids) in assignments.items():
        rows = manifest[manifest["strip_uid"].astype(str).eq(uid)]
        ntc, positive = set(ntc_ids), set(positive_ids)
        if not ntc:
            raise ValueError(f"{uid}: assign at least one NTC tube; positive controls are optional.")
        if ntc & positive:
            raise ValueError(f"{uid}: one tube cannot be both control types.")
        eligible = set(rows.loc[~rows.apply(row_is_excluded, axis=1), "sample_id"].astype(str)) - excluded_masks
        if not (ntc | positive) <= eligible:
            raise ValueError(f"{uid}: controls must belong to this strip and must not be excluded.")
        previous_ntc = set(rows.loc[rows["role"].eq("NTC"), "sample_id"].astype(str))
        previous_positive = set(rows.loc[rows["role"].eq("Strong Positive Control"), "sample_id"].astype(str))
        if ntc == previous_ntc and positive == previous_positive:
            continue
        changed.append(uid)
        for _, row in rows.iterrows():
            item = row.to_dict()
            sample_id = str(item["sample_id"])
            if sample_id in ntc:
                role = "NTC"
            elif sample_id in positive:
                role = "Strong Positive Control"
            elif item["role"] in {"NTC", "Strong Positive Control"}:
                role = "Clinical Sample"
            else:
                continue
            item["role"] = role
            item["target_label"] = target_label_for_role(role) if role != "Clinical Sample" else ""
            if role in {"NTC", "Clinical Sample"}:
                item["concentration_M"] = ""
            item["concentration_label"] = concentration_label_for_role(role, item["concentration_M"])
            updates.append(item)
    if updates:
        save_manifest(upsert_rows(manifest, updates), MANIFEST_PATH)
        for uid in changed:
            invalidate_strip_analysis(uid)


def control_assignment_section(strips: pd.DataFrame) -> None:
    """Expose saved NTC/positive assignments for every selected strip on the analysis page."""
    manifest = load_manifest(MANIFEST_PATH)
    if manifest.empty:
        return
    st.subheader("Assay controls")
    st.caption("Assign the actual control tubes for each strip and save before analysis. NTCs are required; synthetic positive controls are optional QC and do not scale LR inputs. Multiple NTC replicates are averaged.")
    with st.expander("Apply the same control positions to selected strips"):
        positions = sorted(pd.to_numeric(manifest["tube_position"], errors="coerce").dropna().astype(int).unique().tolist())
        left, right = st.columns(2)
        ntc_positions = left.multiselect("NTC positions", positions, key="batch_ntc_positions")
        positive_positions = right.multiselect("Optional positive-control positions", positions, key="batch_positive_positions")
        if st.button("Apply control positions to selected strips"):
            try:
                proposed = {}
                for uid in strips["strip_uid"].astype(str):
                    rows = manifest[manifest["strip_uid"].astype(str).eq(uid)]
                    available = set(pd.to_numeric(rows["tube_position"]).astype(int))
                    if not set(ntc_positions + positive_positions) <= available:
                        raise ValueError(f"{uid}: one or more selected tube positions are unavailable.")
                    proposed[uid] = (
                        rows.loc[pd.to_numeric(rows["tube_position"]).isin(ntc_positions), "sample_id"].astype(str).tolist(),
                        rows.loc[pd.to_numeric(rows["tube_position"]).isin(positive_positions), "sample_id"].astype(str).tolist(),
                    )
                save_control_assignments(proposed)
            except ValueError as exc:
                st.error(str(exc))
            else:
                manifest = load_manifest(MANIFEST_PATH)
                st.success("Control positions saved for the selected strips. Recalculate their results.")
    assignments = {}
    with st.form("analysis_controls"):
        for strip in strips.itertuples():
            rows = manifest[manifest["strip_uid"].astype(str).eq(str(strip.strip_uid))]
            if rows.empty:
                continue
            labels = {str(row.sample_id): f"Tube {int(row.tube_position)} · {row.sample_name or row.role}" for row in rows.itertuples()}
            current_ntc = rows.loc[rows["role"].eq("NTC"), "sample_id"].astype(str).tolist()
            current_positive = rows.loc[rows["role"].eq("Strong Positive Control"), "sample_id"].astype(str).tolist()
            st.markdown(f"**{strip.label}**")
            left, right = st.columns(2)
            # Include the saved role signature so edits in Image Preparation reset stale widgets.
            signature = "_".join(current_ntc + ["positive"] + current_positive)
            ntc = left.multiselect("NTC tubes", list(labels), default=current_ntc, format_func=labels.get, key=f"ntc_{strip.strip_uid}_{signature}")
            positive = right.multiselect("Optional positive-control tubes", list(labels), default=current_positive, format_func=labels.get, key=f"positive_{strip.strip_uid}_{signature}")
            assignments[str(strip.strip_uid)] = (ntc, positive)
        if st.form_submit_button("Save control assignments"):
            try:
                save_control_assignments(assignments)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.success("Control assignments saved. Recalculate the affected strips.")
