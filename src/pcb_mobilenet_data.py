"""Preprocessing and optional PyTorch datasets; importing never trains a model."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

INPUT_SIZE=224
MEAN=(.485,.456,.406)
STD=(.229,.224,.225)
FILL=(124,116,104)


def letterbox(image,size=INPUT_SIZE):
    """Keep the whole pair: RGB, aspect-preserving bilinear resize and padding."""
    image=image.convert('RGB')
    width,height=image.size
    scale=min(size/width,size/height)
    resized=(max(1,round(width*scale)),max(1,round(height*scale)))
    scaled=image.resize(resized,Image.Resampling.BILINEAR)
    output=Image.new('RGB',(size,size),FILL)
    left,top=(size-resized[0])//2,(size-resized[1])//2
    output.paste(scaled,(left,top))
    return output,dict(original_size=[width,height],resized_size=list(resized),
        output_size=[size,size],padding=dict(left=left,top=top,
        right=size-resized[0]-left,bottom=size-resized[1]-top),scale=scale)


def normalized_array(path):
    """Load an already letterboxed PNG as normalized float32 C,H,W."""
    with Image.open(path) as image:
        if image.mode!='RGB' or image.size!=(INPUT_SIZE,INPUT_SIZE):
            raise ValueError('Expected a prepared 224x224 RGB image; do not resize or center-crop again.')
        pixels=np.asarray(image,dtype=np.float32)/np.float32(255)
    pixels=(pixels-np.array(MEAN,np.float32))/np.array(STD,np.float32)
    return np.ascontiguousarray(pixels.transpose(2,0,1),dtype=np.float32)


def create_torch_datasets(config_path):
    """Optional entry point for future training. Requires torch; no weights loaded."""
    import torch
    config_path=Path(config_path).resolve()
    config=json.loads(config_path.read_text(encoding='utf-8'))
    root=config_path.parent

    class PreparedDataset(torch.utils.data.Dataset):
        def __init__(self,manifest):
            with (root/manifest).open(encoding='utf-8-sig',newline='') as stream:
                self.samples=list(csv.DictReader(stream))

        def __len__(self):
            return len(self.samples)

        def __getitem__(self,index):
            row=self.samples[index]
            if config['class_to_idx'][row['label']]!=int(row['class_index']):
                raise ValueError('Class mapping differs from manifest')
            return torch.from_numpy(normalized_array(root/row['prepared_path'])),int(row['class_index'])

    return {split:PreparedDataset(manifest) for split,manifest in config['manifests'].items()}
