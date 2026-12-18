import unittest

import numpy as np

from tools.analysis import (
    interpolate_crossing,
    loglog_fit,
    normal_acceleration,
    paired_block_bootstrap,
)


class AnalysisTests(unittest.TestCase):
    def test_circle_has_expected_normal_acceleration(self):
        fps = 50.0
        radius = 30.0
        omega = 2.0
        times = np.arange(0, 200) / fps
        centers = np.stack(
            [radius * np.cos(omega * times), radius * np.sin(omega * times)],
            axis=1,
        )
        estimated = normal_acceleration(centers, fps, smooth=1)
        self.assertAlmostEqual(estimated, radius * omega ** 2, delta=1.0)

    def test_bootstrap_detects_a_paired_gap(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=200)
        blocks = np.repeat(np.arange(20), 10)
        same = paired_block_bootstrap(base, base.copy(), blocks, n_boot=200, seed=1)
        self.assertLessEqual(same["ci_low"], 0.0)
        self.assertGreaterEqual(same["ci_high"], 0.0)
        shifted = paired_block_bootstrap(base, base + 5.0, blocks, n_boot=200, seed=1)
        self.assertLess(shifted["ci_high"], 0.0)

    def test_loglog_slope_of_inverse(self):
        acceleration = np.array([1.0, 2.0, 4.0, 8.0])
        tau = 2.0 / acceleration
        fit = loglog_fit(acceleration, tau)
        self.assertAlmostEqual(fit["slope"], -1.0, places=6)

    def test_crossing_interpolates_between_delays(self):
        crossing = interpolate_crossing(
            np.array([33.0, 66.0, 100.0]),
            np.array([2.0, -2.0, -4.0]),
        )
        self.assertEqual(crossing["status"], "crossed")
        self.assertAlmostEqual(crossing["tau_ms"], 49.5)


if __name__ == "__main__":
    unittest.main()
