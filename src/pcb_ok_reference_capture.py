"""Capture a new reference candidate using an already running MVS camera.

This module does not connect a camera, change acquisition, or run inspection.
The caller must keep acquisition active and prevent disconnect during saving,
as the existing capture worker does.
"""

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from mvs_capture import save_frame


REFERENCE_DIR = (
    Path(__file__).resolve().parents[1]
    / "datasets" / "pcb_pairs_v2" / "reference"
)


def capture_ok_reference(operation):
    """Return the path of a full-resolution BMP from the current live buffer.

    Each capture owns a new directory created exclusively, so the SDK cannot
    overwrite an earlier capture even if image timestamps repeat. Capturing
    produces a candidate only; it does not select an active OK reference.
    SDK errors propagate to the caller. An unsuccessful capture's directory
    is retained for diagnosis; no existing data is removed.
    """
    if operation is None:
        raise RuntimeError("Hay ket noi camera va bat dau xem truoc truoc khi chup.")

    capture_dir = REFERENCE_DIR / (
        f"capture_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex}"
    )
    capture_dir.mkdir(parents=True, exist_ok=False)
    return save_frame(operation, capture_dir)
