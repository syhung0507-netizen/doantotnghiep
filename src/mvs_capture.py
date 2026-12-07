"""Save the current MVS preview frame without stopping acquisition."""

import ctypes
import hashlib
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class FrameSnapshot:
    """An owned copy of the last complete frame, compatible with save_frame."""

    buf_save_image: object
    st_frame_info: object
    obj_cam: object
    metadata: dict
    buf_lock: object = field(default_factory=threading.Lock)


def snapshot_frame(operation):
    """Copy bytes + metadata under the acquisition lock in the click handler.

    This freezes the latest complete buffer; it does not trigger a new sensor
    exposure. Only the SDK image encoder handle is shared, not the live buffer.
    """
    if operation is None:
        raise RuntimeError('Camera chưa sẵn sàng.')
    with operation.buf_lock:
        info = operation.st_frame_info
        if (not operation.buf_save_image or info.nWidth <= 0 or
                info.nHeight <= 0 or info.nFrameLen <= 0):
            raise RuntimeError('Chưa nhận được frame. Hãy đợi camera lấy ảnh rồi chụp lại.')
        data = ctypes.string_at(operation.buf_save_image, info.nFrameLen)
        copied = ctypes.create_string_buffer(data, len(data))
        frame_info = SimpleNamespace(nWidth=int(info.nWidth), nHeight=int(info.nHeight),
            nFrameLen=int(info.nFrameLen), enPixelType=int(info.enPixelType))
        metadata = dict(snapshot_at=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
            frame_number=int(getattr(info, 'nFrameNum', 0)), width=frame_info.nWidth,
            height=frame_info.nHeight, frame_length=frame_info.nFrameLen,
            pixel_type=frame_info.enPixelType,
            pixel_bytes_sha256=hashlib.sha256(data).hexdigest(),
            policy='latest complete frame copied under buffer lock in the capture click handler')
        return FrameSnapshot(copied, frame_info, operation.obj_cam, metadata)


def save_frame(operation, output_dir):
    # Imported after the application's MVS path setup.
    from MvCameraControl_class import (
        MV_SAVE_IMAGE_TO_FILE_PARAM_EX,
        MV_Image_Bmp,
    )

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"PCB_{datetime.now():%Y%m%d_%H%M%S_%f}.bmp"
    with operation.buf_lock:
        info = operation.st_frame_info
        if (not operation.buf_save_image or info.nWidth <= 0
                or info.nHeight <= 0 or info.nFrameLen <= 0):
            raise RuntimeError("Chua nhan duoc frame. Hay doi camera lay anh roi chup lai.")
        params = MV_SAVE_IMAGE_TO_FILE_PARAM_EX()
        params.enPixelType = info.enPixelType
        params.nWidth = info.nWidth
        params.nHeight = info.nHeight
        params.nDataLen = info.nFrameLen
        params.pData = ctypes.cast(operation.buf_save_image, ctypes.POINTER(ctypes.c_ubyte))
        params.enImageType = MV_Image_Bmp
        params.iMethodValue = 1
        path_buffer = ctypes.create_string_buffer(str(destination).encode("utf-8"))
        params.pcImagePath = path_buffer
        result = operation.obj_cam.MV_CC_SaveImageToFileEx(params)
        if result != 0:
            raise RuntimeError(f"Khong luu duoc anh: 0x{result & 0xFFFFFFFF:08X}")
    if not destination.is_file():
        raise RuntimeError(f"SDK chua tao file anh: {destination}")
    return destination
