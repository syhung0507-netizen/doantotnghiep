"""Reusable round-3 predictor; no camera/Qt, training, or network downloads."""

import hashlib
import io
from pathlib import Path
import threading

import numpy as np
from PIL import Image

from pcb_mobilenet_data import letterbox, MEAN, STD

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT/'results/mobilenet_v3_small_20261103_221050_910681_881f43a8/best_model.pt'


class MobileNetBridgePredictor:
    def __init__(self, checkpoint=CHECKPOINT):
        # Heavy imports/model construction happen in the GUI initialization worker.
        import torch
        from torchvision.models import mobilenet_v3_small
        self.torch = torch
        torch.set_num_threads(4)
        self.checkpoint_path = Path(checkpoint).resolve(strict=True)
        data = self.checkpoint_path.read_bytes()
        saved = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        if saved['class_to_idx'] != {'OK': 0, 'BRIDGE': 1}:
            raise ValueError('Checkpoint không có ánh xạ OK=0, BRIDGE=1.')
        norm = saved['normalization']
        if (not np.allclose(norm['mean'], MEAN) or not np.allclose(norm['std'], STD)
                or not np.isclose(norm['scale'], 1/255)):
            raise ValueError('Chuẩn hóa checkpoint không khớp tiền xử lý đã huấn luyện.')
        self.model = mobilenet_v3_small(weights=None)
        self.model.classifier[-1] = torch.nn.Linear(self.model.classifier[-1].in_features, 2)
        self.model.load_state_dict(saved['model_state_dict'], strict=True)
        self.model.eval()
        self.metadata = dict(checkpoint=str(self.checkpoint_path),
            sha256=hashlib.sha256(data).hexdigest(), epoch=saved['epoch'],
            class_to_idx=saved['class_to_idx'], normalization=norm, device='cpu')
        self.lock = threading.Lock()

    @staticmethod
    def preprocess(crop):
        if crop.dtype != np.uint8 or crop.ndim != 2 or crop.size == 0:
            raise ValueError('ROI phải là ảnh grayscale uint8 hợp lệ.')
        prepared, _ = letterbox(Image.fromarray(crop))
        pixels = np.asarray(prepared, dtype=np.float32)/np.float32(255)
        pixels = (pixels-np.array(MEAN,np.float32))/np.array(STD,np.float32)
        return np.ascontiguousarray(pixels.transpose(2,0,1),dtype=np.float32), prepared

    def predict(self, crops):
        if not crops:
            raise ValueError('Không có ROI để kiểm tra.')
        tensors = [self.preprocess(crop)[0] for crop in crops]
        outputs = []
        with self.lock, self.torch.inference_mode():
            for start in range(0,len(tensors),16):
                batch = self.torch.from_numpy(np.stack(tensors[start:start+16]))
                probabilities = self.model(batch).softmax(1).cpu().numpy()
                if probabilities.shape != (len(batch),2) or not np.isfinite(probabilities).all():
                    raise ValueError('Đầu ra mô hình không hợp lệ.')
                for p in probabilities:
                    index = int(p.argmax())
                    outputs.append(dict(label=('OK','BRIDGE')[index],class_index=index,
                        probability_ok=float(p[0]),probability_bridge=float(p[1]),confidence=float(p[index])))
        return outputs
