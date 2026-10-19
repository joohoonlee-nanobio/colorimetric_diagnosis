"""Route the three stages of the manuscript's pretrained analysis workflow."""

import streamlit as st

from ui.config import PAGE_NAMES
from ui.home import page_image_preparation
from ui.masking import page_segmentation
from ui.navigation import page_from_query_param, sync_page_query_param
from ui.project import ensure_project_dirs
from ui.quantification import page_quantitative_analysis


def main() -> None:
    """Initialize local storage and render the selected analysis stage."""
    st.set_page_config(page_title="Cas12a Colorimetric Strip Analysis", layout="wide")
    st.set_option("client.toolbarMode", "minimal")
    ensure_project_dirs()
    st.title("Cas12a Colorimetric Strip Analysis")
    st.caption("Image-based quantification of hydrogel dye release and pretrained sample classification.")
    if st.session_state.get("workflow_page") not in PAGE_NAMES:
        st.session_state["workflow_page"] = page_from_query_param()
    page = st.sidebar.radio(
        "Analysis workflow", PAGE_NAMES, key="workflow_page",
        on_change=sync_page_query_param,
    )
    sync_page_query_param()
    routes = dict(zip(PAGE_NAMES, [
        page_image_preparation, page_segmentation, page_quantitative_analysis,
    ]))
    routes[page]()
