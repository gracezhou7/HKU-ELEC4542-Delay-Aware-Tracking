import tempfile
import unittest
from pathlib import Path

from PIL import Image

from data.annotations import SequenceAnnotations
from tools.visualize_tracking import (
    build_window_inputs,
    render_frame,
    render_side_by_side_frame,
    select_track,
)


def make_sequence():
    frames = {
        frame_id: {1: (10.0 + 2.0 * frame_id, 20.0 + frame_id, 20.0, 40.0)}
        for frame_id in range(1, 15)
    }
    return SequenceAnnotations(name="seq", fps=30.0, frames=frames, dataset="DTB70")


class VisualizeTrackingTests(unittest.TestCase):
    def test_build_window_inputs_shapes_and_features(self):
        sequence = make_sequence()
        track_id, track = select_track(sequence, 1)
        self.assertEqual(track_id, 1)
        window = build_window_inputs(
            track, anchor_frame=10, history=4, fps=30.0, delay_ms=100.0
        )
        self.assertEqual(window["history_frames"], [7, 8, 9, 10])
        self.assertEqual(tuple(window["normalized_motion"].shape), (3, 2))
        self.assertEqual(tuple(window["time_intervals"].shape), (3,))
        self.assertEqual(tuple(window["delay_encoding"].shape), (16,))
        self.assertEqual(tuple(window["last_box"].shape), (4,))
        self.assertAlmostEqual(window["normalized_motion"][0, 0].item(), 0.1, places=5)
        self.assertAlmostEqual(window["normalized_motion"][0, 1].item(), 0.025, places=5)
        self.assertAlmostEqual(window["time_intervals"][0].item(), 1.0 / 30.0, places=5)

    def test_select_track_rejects_unknown_id(self):
        sequence = make_sequence()
        with self.assertRaises(SystemExit):
            select_track(sequence, 99)

    def test_render_frame_resizes_and_draws(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "00001.jpg"
            Image.new("RGB", (200, 120), (0, 0, 0)).save(image_path)
            frame = render_frame(
                image_path=image_path,
                dataset="DTB70",
                sequence_name="seq",
                track_id=1,
                delay_ms=100.0,
                anchor_frame=10,
                display_frame=13,
                history_centers=[(20.0, 30.0), (22.0, 31.0)],
                last_box=(30.0, 30.0, 20.0, 40.0),
                target_box=(34.0, 32.0, 20.0, 40.0),
                predictions={"transformer": ((34.0, 32.0, 20.0, 40.0), 0.0)},
                method_colors={"transformer": (255, 60, 60)},
                resize_width=100,
            )
            self.assertEqual(frame.size, (100, 60))

    def test_side_by_side_layout_has_two_panels_and_error_chart(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "00001.jpg"
            Image.new("RGB", (200, 120), (0, 0, 0)).save(image_path)
            frame = render_side_by_side_frame(
                image_path=image_path,
                dataset="DTB70",
                sequence_name="seq",
                track_id=1,
                delay_ms=100.0,
                anchor_frame=10,
                display_frame=13,
                history_centers=[(20.0, 30.0), (22.0, 31.0)],
                last_box=(30.0, 30.0, 20.0, 40.0),
                target_box=(34.0, 32.0, 20.0, 40.0),
                predictions={"transformer": ((34.0, 32.0, 20.0, 40.0), 1.5)},
                method_colors={"transformer": (255, 60, 60)},
                error_history={"transformer": [2.0, 1.5]},
                resize_width=100,
            )
            self.assertEqual(frame.width, 200)
            self.assertEqual(frame.height, 60 + 110)


if __name__ == "__main__":
    unittest.main()
