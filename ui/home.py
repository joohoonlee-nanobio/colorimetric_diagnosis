"""Register multiple strip images and prepare a selected batch for segmentation."""

from datetime import date
from pathlib import Path
import pandas as pd
import streamlit as st
from src.database import save_strip as db_save_strip
from src.metadata_manager import strip_uid_for
from ui.config import PROJECT_DATA, DB_PATH
from ui.metadata import group_id_selector, save_uploaded_image, upsert_crop_metadata, crop_rows_for_strip
from ui.navigation import clean_token
from ui.annotation import tube_annotation_section
from ui.cropping import prepare_registered_strip, batch_preparation_section
from ui.batch import select_strip_batch, batch_focus


def register_strip_image(uploaded, date_value, group_id: str, set_id: str, strip_id: str,
                         reaction_time: float, tube_count: int, strip_notes: str = "") -> str:
    """Save one uniquely identified image and its initial per-tube crop records."""
    strip_uid = strip_uid_for(date_value, group_id, set_id, strip_id)
    if not crop_rows_for_strip(strip_uid=strip_uid).empty:
        raise ValueError("This strip identifier already exists for this date, group, and experiment set.")
    raw_path = save_uploaded_image(uploaded, date_value, group_id, set_id, strip_id, strip_uid)

    rows = []
    for position in range(1, tube_count + 1):
        rows.append(
            {
                "tube_position": position,
                "x": "",
                "y": "",
                "w": "",
                "h": "",
                "exclude": False,
                "bottom_trim_fraction": 0.04,
                "source": "registered_pending_crop",
            }
        )
    boxes_df = pd.DataFrame(rows)
    boxes_df.insert(0, "reference_roi", "")
    boxes_df.insert(0, "reference_used", False)
    boxes_df.insert(0, "reaction_time_min", reaction_time)
    boxes_df.insert(0, "corrected_image_path", "")
    boxes_df.insert(0, "raw_image_path", str(raw_path))
    boxes_df.insert(0, "strip_id", strip_id)
    boxes_df.insert(0, "set_id", set_id)
    boxes_df.insert(0, "group_id", group_id)
    boxes_df.insert(0, "date", str(date_value))
    boxes_df.insert(0, "strip_uid", strip_uid)
    boxes_df["crop_image_path"] = ""
    upsert_crop_metadata(boxes_df)
    db_save_strip(
        DB_PATH,
        strip_uid=strip_uid,
        strip_id=strip_id,
        date=str(date_value),
        group_id=group_id,
        set_id=set_id,
        reaction_time_min=reaction_time,
        raw_image_path=raw_path,
        corrected_image_path="",
        correction_mode="registered_raw",
        notes=strip_notes,
        project_root=PROJECT_DATA,
    )

    return strip_uid


def register_strip_ui(prefix: str = "register") -> None:
    """Register multiple images with shared experiment metadata and editable per-image identifiers."""
    left, middle, right = st.columns(3)
    date_value = left.date_input("Experiment date", value=date.today(), key=f"{prefix}_date")
    set_id = clean_token(middle.text_input("Experiment set", value="set01", key=f"{prefix}_set"), "set01")
    reaction_time = right.number_input("Reaction time (min)", min_value=0.0, value=30.0, key=f"{prefix}_time")
    group_id = group_id_selector(prefix)
    uploads = st.file_uploader("Upload strip images", type=["jpg", "jpeg", "png", "tif", "tiff"],
                               accept_multiple_files=True, key=f"{prefix}_upload")
    if not uploads:
        return
    metadata = pd.DataFrame([
        {"File": image.name, "Strip identifier": clean_token(Path(image.name).stem, f"strip{index+1:02d}"), "Tube count": 8}
        for index, image in enumerate(uploads)
    ])
    edited = st.data_editor(metadata, hide_index=True, disabled=["File"], column_config={
        "Tube count": st.column_config.NumberColumn("Tube count", min_value=1, max_value=24, step=1, required=True),
        "Strip identifier": st.column_config.TextColumn("Strip identifier", required=True),
    }, key=f"{prefix}_image_metadata")
    if st.button("Register selected images", type="primary"):
        ids = [clean_token(value, "strip") for value in edited["Strip identifier"]]
        if len(set(ids)) != len(ids):
            st.error("Each image must have a unique strip identifier.")
            return
        results, created = [], []
        for image, (_, row), strip_id in zip(uploads, edited.iterrows(), ids):
            try:
                uid = register_strip_image(image, date_value, group_id, set_id, strip_id, reaction_time, int(row["Tube count"]))
                created.append(uid)
                results.append({"File": image.name, "Status": "Registered"})
            except Exception as exc:
                results.append({"File": image.name, "Status": f"Failed: {exc}"})
        if created:
            st.session_state["selected_strip_batch"] = created
        st.dataframe(pd.DataFrame(results), hide_index=True, width="stretch")


def page_image_preparation() -> None:
    """Register images, process a batch, and inspect/edit one batch member at a time."""
    st.header("Image Preparation")
    with st.expander("Register strip images", expanded=True):
        register_strip_ui()
    strips = select_strip_batch()
    if strips.empty:
        return
    batch_preparation_section(strips)
    selected = batch_focus(strips, "Strip to inspect", "preparation_focus")
    prepare_registered_strip(selected)
    tube_annotation_section(selected["strip_uid"])
