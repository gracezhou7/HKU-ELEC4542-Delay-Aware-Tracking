import csv
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from data.annotations import SequenceAnnotations
from data.datasets import SequenceWindowDataset
from models import build_model
from tools.visualize_predictions import (
    _render_comparison_frame,
    _render_individual_frame,
    _sequence_with_track,
    verify_predictions,
    window_from_sample,
    write_prediction_csv,
)
from tools.visualize_tracking import build_window_inputs


def make_sequence(length=40, future_shift=0.0, future_after=20):
    frames = {}
    for frame_id in range(1, length + 1):
        x = 10.0 + 3.0 * frame_id
        if frame_id > future_after:
            x += future_shift
        frames[frame_id] = {1: (x, 20.0 + 2.0 * frame_id, 20.0, 40.0)}
    return SequenceAnnotations(
        name="synthetic",
        fps=30.0,
        frames=frames,
        image_width=800,
        image_height=600,
        dataset="DTB70",
    )


def make_kalman():
    return {
        "r": 1.0,
        "q_cv": 1.0,
        "q_ca": 1.0,
        "q_imm_cv": 1.0,
        "q_imm_ca": 1.0,
    }


class VisualizePredictionsTests(unittest.TestCase):
    def test_window_from_sample_matches_dataset_and_input_builder(self):
        sequence = make_sequence()
        track = sequence.frames
        target_sequence = _sequence_with_track(sequence, 1)
        dataset = SequenceWindowDataset(
            target_sequence,
            history=4,
            stride=1,
            delay_ms=100.0,
            max_delay_ms=200.0,
            load_images=False,
        )
        sample = dataset[0]
        window = window_from_sample(sample)
        track_map = {frame_id: boxes[1] for frame_id, boxes in track.items()}
        built = build_window_inputs(
            track_map, int(sample["anchor_frame"]), 4, sequence.fps, 100.0
        )
        self.assertEqual(window["history_frames"], built["history_frames"])
        self.assertEqual(window["history_boxes"], built["history_boxes"])
        self.assertTrue(
            torch.allclose(window["normalized_motion"], built["normalized_motion"])
        )
        self.assertTrue(
            torch.allclose(window["time_intervals"], built["time_intervals"])
        )
        self.assertTrue(
            torch.allclose(window["delay_encoding"], built["delay_encoding"])
        )
        self.assertTrue(torch.allclose(window["last_box"], built["last_box"]))
        self.assertTrue(
            torch.allclose(window["normalized_motion"], sample["normalized_motion"])
        )

    def test_no_future_ground_truth_leaks_into_model_inputs(self):
        first = make_sequence(future_shift=0.0, future_after=20)
        second = make_sequence(future_shift=1000.0, future_after=20)
        first_track = {f: boxes[1] for f, boxes in first.frames.items()}
        second_track = {f: boxes[1] for f, boxes in second.frames.items()}
        first_inputs = build_window_inputs(first_track, 20, 4, 30.0, 100.0)
        second_inputs = build_window_inputs(second_track, 20, 4, 30.0, 100.0)
        for key in ("history_boxes", "normalized_motion", "time_intervals", "delay_encoding"):
            self.assertTrue(
                torch.equal(first_inputs[key], second_inputs[key]) if torch.is_tensor(first_inputs[key])
                else first_inputs[key] == second_inputs[key]
            )

    def test_visualizer_predictions_match_evaluation_path(self):
        sequence = make_sequence()
        track = {f: boxes[1] for f, boxes in sequence.frames.items()}
        model = build_model(
            "lstm", hidden_size=16, num_layers=1, dropout=0.0, delay_dim=16
        )
        model.eval()
        methods = [
            {"name": "no_comp", "kind": "baseline"},
            {"name": "linear", "kind": "baseline"},
            {"name": "cv_kalman", "kind": "baseline"},
            {
                "name": "lstm",
                "kind": "model",
                "model": model,
                "no_delay": False,
                "load_images": False,
            },
        ]
        result = verify_predictions(
            sequence,
            track,
            1,
            100.0,
            4,
            methods,
            make_kalman(),
            torch.device("cpu"),
            2,
        )
        self.assertGreater(result["samples"], 0)
        self.assertLessEqual(result["max_feature_diff"], 1e-5)
        self.assertLessEqual(result["max_prediction_diff"], 1e-4)
        self.assertLessEqual(result["max_future_leak_diff"], 1e-6)

    def test_render_individual_frame_preserves_size_and_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "00001.jpg"
            Image.new("RGB", (800, 600), (0, 0, 0)).save(image_path)
            record = {
                "image_path": image_path,
                "anchor_frame": 10,
                "display_frame": 13,
                "history_centers": [(100.0, 100.0), (120.0, 110.0)],
                "delayed_box": (50.0, 300.0, 60.0, 50.0),
                "target_box": (400.0, 400.0, 100.0, 100.0),
                "predictions": {
                    "lstm": ((460.0, 420.0, 80.0, 60.0), 12.34, 0.7, 5.0)
                },
            }
            frame = _render_individual_frame(
                record, "DTB70", "seq", 1, "lstm", 100.0, 30.0, resize_width=0
            )
            self.assertEqual(frame.size, (800, 600))
            colors = {color for _, color in frame.getcolors(maxcolors=1_000_000)}
            self.assertIn((0, 220, 70), colors)
            self.assertIn((40, 120, 255), colors)
            self.assertIn((255, 60, 60), colors)
            # Resized panel uses the same coordinate scaling for all boxes.
            scaled = _render_individual_frame(
                record, "DTB70", "seq", 1, "lstm", 100.0, 30.0, resize_width=400
            )
            self.assertEqual(scaled.size, (400, 300))
            self.assertEqual(scaled.getpixel((200, 200)), (0, 220, 70))

    def test_comparison_frame_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "00001.jpg"
            Image.new("RGB", (800, 600), (0, 0, 0)).save(image_path)
            record = {
                "image_path": image_path,
                "anchor_frame": 10,
                "display_frame": 13,
                "target_frame_position": 13.0,
                "target_time_ms": 500.0,
                "fps": 30.0,
                "history_centers": [(100.0, 100.0), (120.0, 110.0)],
                "delayed_box": (50.0, 300.0, 60.0, 50.0),
                "target_box": (400.0, 200.0, 100.0, 100.0),
                "predictions": {
                    "lstm": ((460.0, 250.0, 80.0, 60.0), 12.34, 0.7, 5.0),
                    "cv_kalman": ((400.0, 200.0, 100.0, 100.0), 0.0, 1.0, 0.0),
                },
            }
            frame = _render_comparison_frame(
                record,
                ["lstm", "cv_kalman"],
                "DTB70",
                "seq",
                "test",
                1,
                100.0,
                30.0,
                160,
            )
            self.assertGreater(frame.width, 0)
            self.assertGreater(frame.height, 0)
            # Every comparison panel has a red method badge in its top-left area.
            top = frame.crop((0, 0, frame.width, min(60, frame.height)))
            colors = top.getcolors(maxcolors=1_000_000)
            red_pixels = sum(
                count
                for count, color in colors
                if color[0] > 150 and color[1] < 130 and color[2] < 130
            )
            self.assertGreater(red_pixels, 50)
            csv_path = Path(tmp) / "predictions_100ms.csv"
            write_prediction_csv(
                csv_path,
                [record],
                ["lstm", "cv_kalman"],
                100.0,
                "DTB70",
                "seq",
                "test",
                1,
            )
            with csv_path.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["method"], "lstm")
            self.assertAlmostEqual(float(rows[0]["center_error"]), 12.34)


if __name__ == "__main__":
    unittest.main()
