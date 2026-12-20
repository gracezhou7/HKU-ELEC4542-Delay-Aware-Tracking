import unittest
import torch

from core.baselines import (
    BASELINE_NAMES,
    baseline_endpoint_boxes,
    baseline_forecasts,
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
from core.metrics import box_center, box_iou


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

    def test_baseline_forecasts_return_boxes_for_every_method(self):
        batch = make_constant_velocity_batch()
        trajectories, boxes = baseline_forecasts(
            batch, steps=8, q_cv=100.0, q_ca=100.0, q_imm_cv=100.0,
            q_imm_ca=100.0, r=1e-3,
        )
        self.assertEqual(set(trajectories), set(BASELINE_NAMES))
        self.assertEqual(set(boxes), set(BASELINE_NAMES))
        for name in BASELINE_NAMES:
            self.assertEqual(tuple(trajectories[name].shape), (2, 8, 2))
            self.assertEqual(tuple(boxes[name].shape), (2, 4))
            self.assertTrue(torch.isfinite(boxes[name]).all())
            self.assertTrue((boxes[name][:, 2:] > 0).all())
        self.assertTrue(
            torch.allclose(
                boxes["linear"], batch["target_box"], atol=1e-4
            )
        )

    def test_baseline_boxes_extrapolate_log_size_change(self):
        batch = make_constant_velocity_batch()
        # Centers move at constant velocity and log size changes linearly per frame.
        boxes = batch["history_boxes"].clone()
        for t in range(boxes.shape[1]):
            width = 20.0 * (1.1 ** t)
            height = 40.0 * (0.95 ** t)
            cx = 10.0 + 3.0 * t
            cy = 20.0 + 1.0 * t
            boxes[:, t, 0] = cx - width / 2.0
            boxes[:, t, 1] = cy - height / 2.0
            boxes[:, t, 2] = width
            boxes[:, t, 3] = height
        batch["history_boxes"] = boxes
        target = batch["target_box"].clone()
        for i, d in enumerate([3, 6]):
            width = boxes[i, -1, 2] * 1.1 ** d
            height = boxes[i, -1, 3] * 0.95 ** d
            cx = boxes[i, -1, 0] + boxes[i, -1, 2] / 2.0 + 3.0 * d
            cy = boxes[i, -1, 1] + boxes[i, -1, 3] / 2.0 + 1.0 * d
            target[i, 0] = cx - width / 2.0
            target[i, 1] = cy - height / 2.0
            target[i, 2] = width
            target[i, 3] = height
        batch["target_box"] = target

        pred = baseline_endpoint_boxes(
            batch, steps=8, q_cv=100.0, q_ca=100.0, q_imm_cv=100.0,
            q_imm_ca=100.0, r=1e-3,
        )["linear"]
        self.assertTrue(torch.allclose(pred, target, atol=1e-2))
        self.assertTrue(torch.allclose(box_iou(pred, target), torch.ones(2), atol=1e-5))

    def test_no_compensation_box_keeps_last_size(self):
        batch = make_constant_velocity_batch()
        boxes = batch["history_boxes"].clone()
        boxes[:, :, 2] = torch.arange(1, 9, dtype=torch.float32) * 5.0
        batch["history_boxes"] = boxes
        pred = baseline_endpoint_boxes(
            batch, steps=8, q_cv=1.0, q_ca=1.0, q_imm_cv=1.0,
            q_imm_ca=1.0, r=1.0,
        )["no_comp"]
        self.assertTrue(torch.allclose(pred[:, 2:], boxes[:, -1, 2:]))
        self.assertTrue(torch.allclose(pred[:, :2] + pred[:, 2:] / 2.0,
                                       box_center(boxes)[:, -1]))


if __name__ == "__main__":
    unittest.main()
