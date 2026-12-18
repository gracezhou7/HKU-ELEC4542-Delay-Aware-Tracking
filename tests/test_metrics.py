import unittest
import torch

from core.metrics import center_error, mean_center_error, normalized_center_error, success_rate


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


if __name__ == "__main__":
    unittest.main()
