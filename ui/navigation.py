"""Keep the three analysis stages synchronized with saved browser URLs."""

import os
import streamlit as st
from ui.config import PAGE_NAMES


def clean_token(value: str, fallback: str) -> str:
    """Normalize identifiers before using them in filenames and session keys."""
    text = "".join(ch for ch in str(value).strip() if ch.isalnum() or ch in ("-", "_"))
    return text or fallback


def page_from_query_param() -> str:
    """Redirect old workflow links to the corresponding consolidated stage."""
    requested = st.query_params.get("page", "") or os.environ.get("MALARIA_APP_PAGE", "")
    aliases = {
        "home": PAGE_NAMES[0], "upload": PAGE_NAMES[0], "crop": PAGE_NAMES[0],
        "annotate": PAGE_NAMES[0], "color correction": PAGE_NAMES[0],
        "masking": PAGE_NAMES[1], "review": PAGE_NAMES[1],
        "score": PAGE_NAMES[2], "predict": PAGE_NAMES[2],
    }
    aliases.update({page.lower(): page for page in PAGE_NAMES})
    return aliases.get(requested.lower(), PAGE_NAMES[0])


def sync_page_query_param() -> None:
    """Write the selected analysis stage to the browser query parameter."""
    st.query_params["page"] = st.session_state.get("workflow_page", PAGE_NAMES[0])
