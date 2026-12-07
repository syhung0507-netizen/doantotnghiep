import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from mobilenet_bridge_inference import MobileNetBridgePredictor,CHECKPOINT
from pcb_mobilenet_data import normalized_array
from train_mobilenet_v3_experiment import make_transform


class PredictorChecks(unittest.TestCase):
    def test_preprocessing_matches_training_exactly(self):
        crop=np.arange(121*266,dtype=np.uint8).reshape(121,266)
        array,prepared=MobileNetBridgePredictor.preprocess(crop)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'prepared.png';prepared.save(path)
            np.testing.assert_array_equal(array,normalized_array(path))
        self.assertEqual(array.shape,(3,224,224))
        config={'input':{'normalization':{'mean':[.485,.456,.406],'std':[.229,.224,.225]}}}
        trained=make_transform(config,False)(prepared)
        torch.testing.assert_close(torch.from_numpy(array),trained,rtol=0,atol=0)

    def test_model_is_loaded_once_for_multiple_predictions(self):
        with patch.object(torch,'load',wraps=torch.load) as load:
            predictor=MobileNetBridgePredictor()
            crops=[np.full((121,266),80,np.uint8),np.full((150,400),120,np.uint8)]
            first=predictor.predict(crops)
            second=predictor.predict(crops)
            self.assertEqual(load.call_count,1)
        self.assertEqual(first,second)
        self.assertFalse(predictor.model.training)
        expected_epoch=json.loads((CHECKPOINT.parent/'metrics.json').read_text(encoding='utf-8'))['best_epoch']
        self.assertEqual(predictor.metadata['epoch'],expected_epoch)
        self.assertEqual(len(first),2)
        self.assertTrue(all(p['label'] in ('OK','BRIDGE') for p in first))

    def test_invalid_checkpoint_mapping_or_crop_is_rejected(self):
        with patch.object(torch,'load',return_value={'class_to_idx':{'BRIDGE':0,'OK':1}}):
            with self.assertRaisesRegex(ValueError,'ánh xạ'):
                MobileNetBridgePredictor(CHECKPOINT)
        with self.assertRaises(ValueError):
            MobileNetBridgePredictor.preprocess(np.zeros((10,10,3),np.uint8))


if __name__=='__main__':
    unittest.main()
