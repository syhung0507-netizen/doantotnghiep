"""Verify pair-preserving input geometry, ImageNet normalization and group splits."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pcb_mobilenet_data import letterbox,normalized_array,MEAN,STD
from prepare_mobilenet_v3_dataset import grouped_split


class PreparedDataChecks(unittest.TestCase):
    def test_letterbox_keeps_both_ends_of_wide_pair(self):
        image=Image.new('RGB',(400,100),(90,90,90))
        image.paste((255,0,0),(0,0,40,100))
        image.paste((0,0,255),(360,0,400,100))
        original=image.tobytes()
        prepared,geometry=letterbox(image)
        self.assertEqual(prepared.size,(224,224))
        self.assertEqual(geometry['resized_size'],[224,56])
        self.assertEqual(prepared.getpixel((5,112)),(255,0,0))
        self.assertEqual(prepared.getpixel((218,112)),(0,0,255))
        self.assertEqual(image.tobytes(),original)

    def test_channel_normalization_and_input_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'image.png'
            Image.new('RGB',(224,224),(128,128,128)).save(path)
            array=normalized_array(path)
            expected=(np.float32(128/255)-np.array(MEAN,np.float32))/np.array(STD,np.float32)
            self.assertEqual(array.shape,(3,224,224))
            self.assertEqual(array.dtype,np.float32)
            np.testing.assert_allclose(array[:,80,80],expected,atol=1e-6)
            Image.new('L',(100,100)).save(path)
            with self.assertRaises(ValueError):
                normalized_array(path)

    def test_group_splitting_is_deterministic_and_preserves_classes(self):
        rows=[]
        for group in range(7):
            bridge_count=[0,0,0,0,5,5,6][group]
            rows.extend(dict(source_group=f'PCB_{group}',label='BRIDGE' if i<bridge_count else 'OK') for i in range(43))
        split=grouped_split(rows)
        self.assertEqual(split,grouped_split(list(reversed(rows))))
        self.assertEqual(list(split.values()).count('train'),5)
        self.assertEqual(list(split.values()).count('validation'),1)
        self.assertEqual(list(split.values()).count('test'),1)
        for name in ('train','validation','test'):
            self.assertEqual({r['label'] for r in rows if split[r['source_group']]==name},{'OK','BRIDGE'})


if __name__=='__main__':
    unittest.main()
