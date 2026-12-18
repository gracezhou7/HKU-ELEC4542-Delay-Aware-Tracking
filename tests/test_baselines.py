import unittest
import torch

from core.baselines import (
    ca_kalman,
    ca_process_noise,
    cv_kalman,
    cv_kalman_trajectory,
    cv_process_noise,
    imm_kalman,
    linear_extrapolation,
    no_compensation,
    polynomial_extrapolation,
    target_center,
)
from core.metrics import box_center


def make_constant_velocity_batch():
    # Two samples.  Each history is 8 frames of constant-velocity boxes.
    b, h = 2, 8
    boxes = torch.zeros(b, h, 4)
    for i in range(b):
        for t in range(h):
            boxes[i, t, 0] = 10.0 + 3.0 * t + 100.0 * i
            boxes[i, t, 1] = 20.0 + 1.0 * t + 50.0 * i
            boxes[i, t, 2] = 20.0
            boxes[i, t, 3] = 40.0
    # 100 ms at 30 FPS = 3 frames; 200 ms = 6 frames.
    delays = torch.tensor([100.0, 200.0])
    target_boxes = torch.zeros(b, 4)
    for i, d in enumerate([3, 6]):
        target_boxes[i, 0] = boxes[i, -1, 0] + 3.0 * d
        target_boxes[i, 1] = boxes[i, -1, 1] + 1.0 * d
        target_boxes[i, 2] = 20.0
        target_boxes[i, 3] = 40.0
    return {
        "history_boxes": boxes,
        "target_box": target_boxes,
        "delay_ms": delays,
        "fps": torch.tensor([30.0, 30.0]),
    }


class BaselineTests(unittest.TestCase):
    def test_no_compensation_is_last_box_center(self):
        batch = make_constant_velocity_batch()
        pred = no_compensation(batch)
        self.assertTrue(torch.allclose(pred, box_center(batch["history_boxes"])[:, -1]))

    def test_linear_is_exact_on_constant_velocity(self):
        batch = make_constant_velocity_batch()
        pred = linear_extrapolation(batch)
        self.assertTrue(torch.allclose(pred, target_center(batch), atol=1e-4))

    def test_kalman_is_finite_and_correct_shape(self):
        batch = make_constant_velocity_batch()
        pred = cv_kalman(batch)
        self.assertEqual(tuple(pred.shape), (2, 2))
        self.assertTrue(torch.isfinite(pred).all())

    def test_ca_kalman_is_finite_and_correct_shape(self):
        batch = make_constant_velocity_batch()
        pred = ca_kalman(batch)
        self.assertEqual(tuple(pred.shape), (2, 2))
        self.assertTrue(torch.isfinite(pred).all())

    def test_polynomial_is_finite_and_correct_shape(self):
        batch = make_constant_velocity_batch()
        pred = polynomial_extrapolation(batch, degree=2)
        self.assertEqual(tuple(pred.shape), (2, 2))
        self.assertTrue(torch.isfinite(pred).all())

    def test_process_noise_is_symmetric_and_finite(self):
        dt = torch.tensor([1.0 / 30.0, 1.0 / 25.0])
        for noise in (cv_process_noise(dt, 10.0), ca_process_noise(dt, 10.0)):
            self.assertTrue(torch.isfinite(noise).all())
            self.assertTrue(torch.allclose(noise, noise.transpose(-1, -2)))

    def test_cv_kalman_tracks_constant_velocity(self):
        batch = make_constant_velocity_batch()
        pred = cv_kalman(batch, q=100.0, r=1e-3)
        self.assertTrue(torch.allclose(pred, target_center(batch), atol=0.5))

    def test_trajectory_ends_at_the_endpoint(self):
        batch = make_constant_velocity_batch()
        traj = cv_kalman_trajectory(batch, steps=8, q=100.0, r=1e-3)
        endpoint = cv_kalman(batch, q=100.0, r=1e-3)
        self.assertEqual(tuple(traj.shape), (2, 8, 2))
        self.assertTrue(torch.allclose(traj[:, -1], endpoint, atol=1e-4))

    def test_imm_is_finite_and_close_on_constant_velocity(self):
        batch = make_constant_velocity_batch()
        pred = imm_kalman(batch, q_cv=100.0, q_ca=100.0, r=1e-3)
        self.assertEqual(tuple(pred.shape), (2, 2))
        self.assertTrue(torch.isfinite(pred).all())
        self.assertTrue(torch.allclose(pred, target_center(batch), atol=1.0))


if __name__ == "__main__":
    unittest.main()
