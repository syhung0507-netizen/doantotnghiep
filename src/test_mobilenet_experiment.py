"""Check metric math, train-only transforms, and weighted epoch loss."""

import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

from train_mobilenet_v3_experiment import classification_metrics,make_transform,run_epoch


class ExperimentChecks(unittest.TestCase):
    def test_metrics_and_matrix_orientation(self):
        result=classification_metrics([0,0,0,1,1],[0,0,1,0,1])
        self.assertEqual(result['confusion_matrix'],[[2,1],[1,1]])
        self.assertAlmostEqual(result['accuracy'],.6)
        self.assertAlmostEqual(result['per_class']['OK']['precision'],2/3)
        self.assertAlmostEqual(result['per_class']['BRIDGE']['recall'],.5)
        self.assertAlmostEqual(result['per_class']['BRIDGE']['f1'],.5)
        missing=classification_metrics([0,1],[0,0])
        self.assertEqual(missing['per_class']['BRIDGE']['precision'],0)

    def test_validation_transform_has_no_random_augmentation(self):
        config=dict(input=dict(normalization=dict(mean=[.485,.456,.406],std=[.229,.224,.225])))
        evaluation=make_transform(config,False)
        training=make_transform(config,True)
        self.assertEqual([type(t).__name__ for t in evaluation.transforms],['ToTensor','Normalize'])
        self.assertEqual([type(t).__name__ for t in training.transforms][:2],['RandomHorizontalFlip','ColorJitter'])
        image=Image.new('RGB',(224,224),(120,120,120))
        torch.testing.assert_close(evaluation(image),evaluation(image))
        torch.manual_seed(42);a=training(image)
        torch.manual_seed(42);b=training(image)
        torch.testing.assert_close(a,b)

    def test_epoch_weighted_loss_matches_whole_dataset(self):
        model=nn.Linear(1,2)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[.4],[-.3]]))
            model.bias.copy_(torch.tensor([.1,.2]))
        inputs=torch.tensor([[0.],[1.],[2.],[3.],[4.]])
        labels=torch.tensor([0,0,0,1,1])
        weights=torch.tensor([.5,2.])
        loader=DataLoader(TensorDataset(inputs,labels),batch_size=2,shuffle=False)
        result,_=run_epoch(model,loader,torch.device('cpu'),weights)
        with torch.no_grad():
            expected=nn.functional.cross_entropy(model(inputs),labels,weight=weights)
        self.assertAlmostEqual(result['loss'],expected.item(),places=6)
        self.assertFalse(model.training)


if __name__=='__main__':
    unittest.main()
