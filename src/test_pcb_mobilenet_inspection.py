import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import pcb_mobilenet_inspection as service


class FakePredictor:
    metadata={'test_only':True}
    calls=0

    def predict(self,crops):
        self.calls+=1
        return [dict(label='OK',class_index=0,probability_ok=.9,
                     probability_bridge=.1,confidence=.9) for crop in crops]


class InspectionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor=FakePredictor()
        cls.inspector=service.PcbMobileNetInspector(predictor=cls.predictor)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        self.predictor.calls=0

    def test_reference_produces_exact_43_records_and_original_roi_crops(self):
        result=self.inspector.inspect(self.inspector.reference_path,self.folder)
        self.assertEqual(result['report']['counts'],{'OK':43,'BRIDGE':0})
        self.assertEqual(result['report']['executed_roi_count'],43)
        self.assertEqual(len(list((self.folder/'crops').glob('*.png'))),43)
        aligned=cv2.imread(str(self.folder/'pcb_aligned.png'),0)
        for roi in self.inspector.rois:
            np.testing.assert_array_equal(cv2.imread(str(self.folder/'crops'/f'{roi["id"]}.png'),0),
                                          service.crop_with_roi(aligned,roi))

    def test_blank_image_fails_without_model_or_ok_verdict(self):
        path=self.folder/'blank.png';cv2.imwrite(str(path),np.zeros((800,800),np.uint8))
        with self.assertRaises(service.InspectionError):
            self.inspector.inspect(path,self.folder)
        report=json.loads((self.folder/'report.json').read_text(encoding='utf-8'))
        self.assertFalse(report['success'])
        self.assertIsNone(report['counts'])
        self.assertEqual(self.predictor.calls,0)

    def test_wrong_orientation_is_rejected_by_independent_content_check(self):
        with self.assertRaises(ValueError):
            self.inspector.verify_alignment(cv2.rotate(self.inspector.reference,cv2.ROTATE_180))

    def test_missing_json_roi_rejected_at_initialization(self):
        document=json.loads(self.inspector.roi_file.read_text(encoding='utf-8'))
        document['rois'].pop()
        path=self.folder/'missing_roi.json';path.write_text(json.dumps(document),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'43 ROI'):
            service.PcbMobileNetInspector(predictor=self.predictor,roi_file=path)

    def test_incomplete_source_coverage_never_calls_model(self):
        reference=self.inspector.reference
        with patch.object(service,'align_by_mounting_holes',return_value=(reference,np.zeros_like(reference),{})):
            with self.assertRaises(service.InspectionError) as error:
                self.inspector.inspect(self.inspector.reference_path,self.folder)
        self.assertEqual(error.exception.stage,'roi')
        self.assertEqual(self.predictor.calls,0)

    def test_incomplete_model_outputs_fail_without_partial_success(self):
        with patch.object(self.predictor,'predict',return_value=[]):
            with self.assertRaises(service.InspectionError) as error:
                self.inspector.inspect(self.inspector.reference_path,self.folder)
        self.assertEqual(error.exception.stage,'inference')
        report=json.loads((self.folder/'report.json').read_text(encoding='utf-8'))
        self.assertFalse(report['success'])
        self.assertEqual(report['predictions'],[])
        self.assertFalse((self.folder/'predictions.csv').exists())


if __name__=='__main__':
    unittest.main()
