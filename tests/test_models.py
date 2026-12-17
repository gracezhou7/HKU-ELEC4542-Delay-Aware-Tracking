import unittest
import torch

from models import MotionConvPredictor, TransformerPredictor, LSTMPredictor, target_centers_from_motion


class ModelTests(unittest.TestCase):
    def _inputs(self, b=2, t=7):
        return (
            torch.randn(b, t, 2),
            torch.randn(b, t),
            torch.randn(b, 16),
        )

    def test_lstm_shape(self):
        model = LSTMPredictor(hidden_size=32, num_layers=2, dropout=0.0)
        out = model(*self._inputs())
        self.assertEqual(tuple(out.shape), (2, 4))
        self.assertTrue(torch.isfinite(out).all())

    def test_transformer_shape(self):
        model = TransformerPredictor(d_model=32, nhead=4, num_layers=2, dim_feedforward=64)
        out = model(*self._inputs())
        self.assertEqual(tuple(out.shape), (2, 4))
        self.assertTrue(torch.isfinite(out).all())

    def test_conv_shape(self):
        model = MotionConvPredictor(channels=16)
        out = model(*self._inputs())
        self.assertEqual(tuple(out.shape), (2, 4))

    def test_reconstruct_centers(self):
        last = torch.tensor([[0.0, 0.0, 20.0, 40.0]])
        motion = torch.tensor([[1.0, 2.0, 0.0, 0.0]])
        centers = target_centers_from_motion(last, motion)
        self.assertTrue(torch.allclose(centers, torch.tensor([[30.0, 100.0]])))


if __name__ == "__main__":
    unittest.main()
