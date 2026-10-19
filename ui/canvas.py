"""Adapt drawable-canvas image serialization to the installed Streamlit API."""

import streamlit.elements.image as _streamlit_image_module
from streamlit.elements.lib.image_utils import image_to_url as _streamlit_image_to_url
from streamlit.elements.lib.layout_utils import LayoutConfig
from streamlit_drawable_canvas import st_canvas

__all__ = ["st_canvas"]

if not hasattr(_streamlit_image_module, "image_to_url"):
    def _drawable_canvas_image_to_url(image, width, clamp, channels, output_format, image_id):
        return _streamlit_image_to_url(
            image,
            layout_config=LayoutConfig(width=width),
            clamp=clamp,
            channels=channels,
            output_format=output_format,
            image_id=image_id,
        )

    _streamlit_image_module.image_to_url = _drawable_canvas_image_to_url

