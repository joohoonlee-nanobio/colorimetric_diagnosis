"""Select a shared batch while keeping strip identity explicit at every stage."""

import pandas as pd
import streamlit as st
from ui.metadata import strip_options_from_crop_metadata


def select_strip_batch() -> pd.DataFrame:
    """Carry the selected strip IDs across preparation, segmentation, and analysis."""
    options = strip_options_from_crop_metadata()
    if options.empty:
        st.info("Register strip images in Image Preparation.")
        return options
    ids = options["strip_uid"].astype(str).tolist()
    labels = dict(zip(ids, options["label"]))
    key = "selected_strip_batch"
    if key not in st.session_state:
        st.session_state[key] = ids
    else:
        st.session_state[key] = [uid for uid in st.session_state[key] if uid in ids]
    selected = st.multiselect("Strips to process", ids, format_func=labels.get, key=key)
    if not selected:
        st.info("Select one or more strips to process.")
    return options[options["strip_uid"].isin(selected)].copy()


def batch_focus(strips: pd.DataFrame, label: str, key: str) -> dict | None:
    """Choose one batch member for detailed visual editing without changing the batch."""
    if strips.empty:
        return None
    labels = dict(zip(strips["strip_uid"], strips["label"]))
    uid = st.selectbox(label, list(labels), format_func=labels.get, key=key)
    return strips[strips["strip_uid"].eq(uid)].iloc[0].to_dict()
