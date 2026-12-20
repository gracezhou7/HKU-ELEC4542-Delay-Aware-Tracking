import unittest
import torch

from models import (
    LSTMPredictor,
    MotionConvPredictor,
    PVTPPPredictor,
    TransformerPredictor,
    target_boxes_from_motion,
    target_centers_from_motion,
    trajectory_from_motion,
)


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

    def test_pvt_shape_and_visual_branch(self):
        model = PVTPPPredictor(motion_channels=16, visual_channels=8, dropout=0.0)
        motion, intervals, delay = self._inputs()
        plain = model(motion, intervals, delay)
        frames = torch.rand(2, 7, 3, 32, 32)
        with_frames = model(motion, intervals, delay, frames)
        self.assertEqual(tuple(plain.shape), (2, 4))
        self.assertEqual(tuple(with_frames.shape), (2, 4))
        self.assertTrue(torch.isfinite(with_frames).all())
        self.assertFalse(torch.allclose(plain, with_frames))

    def test_endpoint_trajectory_matches_reconstructed_center(self):
        last = torch.tensor([[0.0, 0.0, 20.0, 40.0]])
        motion = torch.tensor([[1.0, 2.0, 0.0, 0.0]])
        traj = trajectory_from_motion(last, motion, steps=4)
        self.assertEqual(tuple(traj.shape), (1, 4, 2))
        self.assertTrue(torch.allclose(traj[:, -1], target_centers_from_motion(last, motion)))

    def test_reconstruct_centers(self):
        last = torch.tensor([[0.0, 0.0, 20.0, 40.0]])
        motion = torch.tensor([[1.0, 2.0, 0.0, 0.0]])
        centers = target_centers_from_motion(last, motion)
        self.assertTrue(torch.allclose(centers, torch.tensor([[30.0, 100.0]])))

    def test_reconstruct_boxes_with_size_change(self):
        last = torch.tensor([[0.0, 0.0, 20.0, 40.0]])
        motion = torch.tensor([[1.0, 2.0, 0.6931472, -0.6931472]])
        boxes = target_boxes_from_motion(last, motion)
        self.assertTrue(
            torch.allclose(boxes, torch.tensor([[10.0, 90.0, 40.0, 20.0]]), atol=1e-4)
        )


if __name__ == "__main__":
    unittest.main()
