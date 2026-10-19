"""Read and write image files with explicit RGB/BGR channel order.

OpenCV decodes BGR; the RGB wrappers convert channels for the analysis pipeline.
Byte-buffer I/O supports paths containing non-ASCII characters."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_bgr(path: str | Path) -> np.ndarray:
    """Decode file bytes with OpenCV, preserving BGR channel order."""
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def write_bgr(path: str | Path, image_bgr: np.ndarray) -> None:
    """Encode a BGR array and write bytes to a Unicode-capable file path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image_bgr)
    if not ok:
        raise ValueError(f"Could not encode image for path: {path}")
    encoded.tofile(str(path))


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image and convert OpenCV BGR channels to analysis RGB order."""
    return cv2.cvtColor(read_bgr(path), cv2.COLOR_BGR2RGB)


def write_rgb(path: str | Path, image_rgb: np.ndarray) -> None:
    """Convert an RGB array to BGR before encoding it to disk."""
    image_bgr = cv2.cvtColor(np.clip(image_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    write_bgr(path, image_bgr)

