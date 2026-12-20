import unittest
import torch

from core.metrics import (
    box_iou,
    box_l1,
    box_size_error,
    center_error,
    mean_center_error,
    normalized_center_error,
    success_rate,
)


class MetricTests(unittest.TestCase):
    def test_center_error(self):
        pred = torch.tensor([[0.0, 0.0], [3.0, 4.0]])
        target = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
        err = center_error(pred, target)
        self.assertTrue(torch.allclose(err, torch.tensor([0.0, 5.0])))
        self.assertAlmostEqual(mean_center_error(pred, target).item(), 2.5)

    def test_normalized_and_success(self):
        pred = torch.tensor([[0.0, 0.0]])
        target = torch.tensor([[0.0, 0.0]])
        boxes = torch.tensor([[0.0, 0.0, 30.0, 40.0]])  # diagonal 50
        self.assertAlmostEqual(normalized_center_error(pred, target, boxes).item(), 0.0)
        self.assertAlmostEqual(success_rate(pred, target, boxes).item(), 1.0)
        pred2 = torch.tensor([[30.0, 0.0]])
        self.assertAlmostEqual(success_rate(pred2, target, boxes).item(), 0.0)

    def test_box_iou_and_size_error(self):
        target = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        same = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        shifted = torch.tensor([[5.0, 0.0, 10.0, 10.0]])
        resized = torch.tensor([[0.0, 0.0, 8.0, 12.0]])

        self.assertAlmostEqual(box_iou(same, target).item(), 1.0)
        self.assertAlmostEqual(box_iou(shifted, target).item(), 50.0 / 150.0)
        self.assertAlmostEqual(box_iou(resized, target).item(), 80.0 / 116.0)
        self.assertTrue(torch.allclose(box_size_error(resized, target), torch.tensor([[2.0, 2.0]])))
        self.assertAlmostEqual(box_l1(resized, target).item(), 1.0)


if __name__ == "__main__":
    unittest.main()
