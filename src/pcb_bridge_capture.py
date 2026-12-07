"""Save raw bridge-board source photos using the existing MVS frame saver."""

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from mvs_capture import save_frame


BRIDGE_SOURCE_DIR = Path(__file__).resolve().parents[1] / 'datasets/pcb_pairs_v2/sources/BRIDGE'


def capture_bridge_source(operation):
    """Save one live frame; do not run inspection or assign labels to crops."""
    if operation is None:
        raise RuntimeError('Hay ket noi camera va bat dau xem truoc truoc khi chup.')
    destination = BRIDGE_SOURCE_DIR / f'capture_{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid4().hex}'
    destination.mkdir(parents=True, exist_ok=False)
    return save_frame(operation, destination)
