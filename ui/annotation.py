"""Assign tube identities, assay controls, concentrations, and quality-control flags."""

import pandas as pd
import streamlit as st

from src.metadata_manager import ROLES, concentration_label_for_role, target_label_for_role, upsert_rows
from ui.analysis_state import invalidate_strip_analysis
from ui.cache import load_manifest
from ui.config import MANIFEST_PATH, QC_OPTIONS
from ui.persistence import save_manifest


def tube_annotation_section(strip_uid: str) -> None:
    """Save annotations together; unchanged metadata never rewrites existing results."""
    manifest = load_manifest(MANIFEST_PATH)
    rows = manifest[manifest["strip_uid"].astype(str).eq(strip_uid)].copy()
    if rows.empty:
        return
    st.subheader("Sample and control assignment")
    st.caption(
        "Assign the no-target control (NTC), positive standard (Strong Positive Control), and clinical tubes before analysis. "
        "Concentrations are required for calibration standards; QC flags remain attached to exported results."
    )
    columns = ["tube_position", "sample_name", "role", "concentration_M", "qc_status", "notes"]
    editable = rows[columns].copy()
    editable["concentration_M"] = pd.to_numeric(editable["concentration_M"], errors="coerce")
    with st.form(f"tube_annotations_{strip_uid}"):
        edited = st.data_editor(
            editable, hide_index=True, width="stretch", disabled=["tube_position"],
            column_config={
                "tube_position": st.column_config.NumberColumn("Tube position"),
                "sample_name": st.column_config.TextColumn("Sample identifier"),
                "role": st.column_config.SelectboxColumn("Assay role", options=ROLES, required=True),
                "concentration_M": st.column_config.NumberColumn("Concentration (M)", min_value=0.0, format="%.3e"),
                "qc_status": st.column_config.SelectboxColumn("Quality control", options=QC_OPTIONS, required=True),
                "notes": st.column_config.TextColumn("Observations"),
            },
            key=f"tube_annotation_table_{strip_uid}",
        )
        submitted = st.form_submit_button("Save sample assignments")
    if submitted:
        invalid = edited[edited["role"].eq("Standard / Calibration") & edited["concentration_M"].isna()]
        if not invalid.empty:
            st.error("Enter a concentration for every calibration standard.")
            return
        if edited.equals(editable):
            st.info("Sample assignments are already up to date.")
            return
        updates = []
        for index, values in edited.iterrows():
            row = rows.loc[index].to_dict()
            row.update(values.to_dict())
            concentration = row["concentration_M"]
            row["concentration_M"] = "" if pd.isna(concentration) else concentration
            row["concentration_label"] = concentration_label_for_role(row["role"], row["concentration_M"])
            if row["role"] != "Clinical Sample":
                row["target_label"] = target_label_for_role(row["role"])
            elif rows.loc[index, "role"] != "Clinical Sample":
                row["target_label"] = ""
            updates.append(row)
        save_manifest(upsert_rows(manifest, updates), MANIFEST_PATH)
        invalidate_strip_analysis(strip_uid)
        st.success("Sample assignments saved. Recalculate results in Quantitative Analysis.")
