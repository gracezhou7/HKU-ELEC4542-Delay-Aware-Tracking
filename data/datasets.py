"""PyTorch datasets and DataLoader construction for delayed motion windows."""

import copy
import random
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from data.annotations import SequenceAnnotations, SequenceSpec, load_sequence
from data.features import (
    fourier_delay_encoding,
    normalized_motion,
    normalized_speed,
    relative_motion,
    time_interval,
)
from data.protocol import (
    DELAY_MAX_MS,
    DELAY_MIN_MS,
    EVAL_DELAYS_MS,
    FOURIER_FREQUENCIES,
    HISTORY,
    STRIDE,
    TRAJ_STEPS,
    trajectory_fractions,
)
from data.splits import DEFAULT_SEED, discover_splits
from data.windows import box_at_time, build_anchors, delay_to_future_frames


class SequenceWindowDataset(Dataset):
    """Generate per-track history windows and a target box after a simulated delay.

    Each sample contains pixel-space history boxes plus the normalized motion
    features used by the LSTM/Transformer models. The target box is interpolated
    at the exact requested delay, so delays are not quantized to frame boundaries.
    """

    def __init__(
        self,
        sequence: SequenceAnnotations,
        history: int = 8,
        stride: int = 8,
        delay_range_ms: Tuple[float, float] = (DELAY_MIN_MS, DELAY_MAX_MS),
        delay_ms: Optional[float] = None,
        max_delay_ms: Optional[float] = None,
        num_frequencies: int = FOURIER_FREQUENCIES,
        traj_steps: int = TRAJ_STEPS,
        load_images: bool = False,
        crop_size: int = 64,
    ) -> None:
        if history < 1:
            raise ValueError("history must be at least 1")
        if stride < 1:
            raise ValueError("stride must be at least 1")
        if num_frequencies < 1:
            raise ValueError("num_frequencies must be at least 1")
        if traj_steps < 1:
            raise ValueError("traj_steps must be at least 1")
        if crop_size < 1:
            raise ValueError("crop_size must be positive")
        low, high = delay_range_ms
        if low <= 0 or high < low:
            raise ValueError("delay_range_ms must satisfy 0 < min <= max")
        if delay_ms is not None and delay_ms <= 0:
            raise ValueError("delay_ms must be positive")

        if max_delay_ms is None:
            max_delay_ms = max(high, delay_ms if delay_ms is not None else high)
        if max_delay_ms <= 0:
            raise ValueError("max_delay_ms must be positive")
        if delay_ms is not None and delay_ms > max_delay_ms:
            raise ValueError("delay_ms cannot exceed max_delay_ms")

        self.sequence = sequence
        self.history = history
        self.stride = stride
        self.delay_range_ms = delay_range_ms
        self.fixed_delay_ms = delay_ms
        self.max_delay_ms = max_delay_ms
        self.num_frequencies = num_frequencies
        self.traj_steps = traj_steps
        self.load_images = load_images
        self.crop_size = crop_size
        self.max_future_frames = delay_to_future_frames(max_delay_ms, sequence.fps)
        self._tracks: Dict[int, Dict[int, Tuple[float, float, float, float]]] = {}
        for frame_id, boxes in sequence.frames.items():
            for track_id, box in boxes.items():
                self._tracks.setdefault(track_id, {})[frame_id] = box

        self._anchors = build_anchors(
            self._tracks,
            history=self.history,
            stride=self.stride,
            max_future_frames=self.max_future_frames,
        )
        if not self._anchors:
            raise ValueError(
                "No valid windows in {} for history={}, stride={} and max delay={} ms".format(
                    sequence.name, history, stride, max_delay_ms
                )
            )

    def __len__(self) -> int:
        return len(self._anchors)

    def __getitem__(self, index: int) -> Dict[str, Union[torch.Tensor, str]]:
        track_id, anchor_frame = self._anchors[index]
        if self.fixed_delay_ms is None:
            low, high = self.delay_range_ms
            # One simulated delay per training episode, in milliseconds.
            delay_ms = random.uniform(low, high)
        else:
            delay_ms = self.fixed_delay_ms

        track = self._tracks[track_id]
        trajectory = [
            box_at_time(track, anchor_frame, delay_ms * fraction, self.sequence.fps)
            for fraction in trajectory_fractions(self.traj_steps)
        ]
        target_box = trajectory[-1]
        history_frames = list(
            range(anchor_frame - self.history + 1, anchor_frame + 1)
        )
        history_boxes = [track[frame] for frame in history_frames]

        motions = [
            normalized_motion(history_boxes[index], history_boxes[index + 1])
            for index in range(len(history_boxes) - 1)
        ]
        intervals = [
            time_interval(history_frames[index], history_frames[index + 1], self.sequence.fps)
            for index in range(len(history_frames) - 1)
        ]
        speeds = [
            normalized_speed(motion, interval)
            for motion, interval in zip(motions, intervals)
        ]
        target_motion = relative_motion(history_boxes[-1], target_box)
        delay_encoding = fourier_delay_encoding(
            delay_ms, self.max_delay_ms, self.num_frequencies
        )
        target_frame_position = anchor_frame + delay_ms * self.sequence.fps / 1000.0

        sample = {
            "history_boxes": torch.tensor(history_boxes, dtype=torch.float32),
            "normalized_motion": torch.tensor(motions, dtype=torch.float32).reshape(-1, 2),
            "time_intervals": torch.tensor(intervals, dtype=torch.float32),
            "relative_motion_factor": torch.tensor(speeds, dtype=torch.float32),
            "delay_encoding": torch.tensor(delay_encoding, dtype=torch.float32),
            "target_box": torch.tensor(target_box, dtype=torch.float32),
            "trajectory_boxes": torch.tensor(trajectory, dtype=torch.float32),
            "target_motion": torch.tensor(target_motion, dtype=torch.float32),
            "frame_ids": torch.tensor(history_frames, dtype=torch.int64),
            "anchor_frame": torch.tensor(anchor_frame, dtype=torch.int64),
            "target_frame": torch.tensor(
                int(round(target_frame_position)), dtype=torch.int64
            ),
            "target_frame_position": torch.tensor(
                target_frame_position, dtype=torch.float32
            ),
            "target_time_ms": torch.tensor(
                (anchor_frame - 1) * 1000.0 / self.sequence.fps + delay_ms,
                dtype=torch.float32,
            ),
            "delay_ms": torch.tensor(delay_ms, dtype=torch.float32),
            "fps": torch.tensor(self.sequence.fps, dtype=torch.float32),
            "dataset": self.sequence.dataset,
            "sequence": self.sequence.name,
            "track_id": torch.tensor(track_id, dtype=torch.int64),
        }
        if self.load_images:
            frames, has_visual = self._load_history_frames(history_frames, history_boxes)
            sample["frames"] = frames
            sample["has_visual"] = torch.tensor(has_visual, dtype=torch.float32)
        return sample

    def _load_history_frames(self, frame_ids, boxes):
        """Return [T, 3, crop, crop] and 1 when every history frame exists."""
        from data.images import load_crop_array

        image_dir = self.sequence.image_dir
        crops = []
        if image_dir is not None:
            for frame_id, box in zip(frame_ids, boxes):
                flat = load_crop_array(image_dir, int(frame_id), box, size=self.crop_size)
                if flat is None:
                    crops = []
                    break
                crops.append(flat)
        if len(crops) != len(frame_ids):
            zeros = torch.zeros(
                len(frame_ids), 3, self.crop_size, self.crop_size, dtype=torch.float32
            )
            return zeros, 0.0
        frames = torch.tensor(crops, dtype=torch.float32).reshape(
            len(frame_ids), self.crop_size, self.crop_size, 3
        )
        return frames.permute(0, 3, 1, 2).contiguous(), 1.0



def seed_worker(worker_id: int) -> None:
    """Reseed ``random.uniform`` inside each DataLoader worker."""
    del worker_id
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)


def retarget_dataset(dataset: Dataset, delay_ms: float) -> Dataset:
    """Shallow-copy a window dataset so a new fixed delay reuses its anchors.

    Anchors are built from the maximum delay, so every delay in one evaluation
    pass sees the same episodes and the same observation windows.
    """
    if isinstance(dataset, ConcatDataset):
        return ConcatDataset(
            [retarget_dataset(part, delay_ms) for part in dataset.datasets]
        )
    if not isinstance(dataset, SequenceWindowDataset):
        raise TypeError("Cannot retarget {}".format(type(dataset).__name__))
    cloned = copy.copy(dataset)
    cloned.fixed_delay_ms = float(delay_ms)
    return cloned


def _join_sequences(
    specs: Sequence[SequenceSpec],
    history: int,
    stride: int,
    delay_range_ms: Tuple[float, float],
    fixed_delay_ms: Optional[float],
    max_delay_ms: float,
    num_frequencies: int,
    traj_steps: int = TRAJ_STEPS,
    load_images: bool = False,
    crop_size: int = 64,
) -> ConcatDataset:
    if not specs:
        raise ValueError("Cannot build a dataset from an empty sequence split")
    datasets = []
    for spec in specs:
        try:
            datasets.append(
                SequenceWindowDataset(
                    load_sequence(spec),
                    history=history,
                    stride=stride,
                    delay_range_ms=delay_range_ms,
                    delay_ms=fixed_delay_ms,
                    max_delay_ms=max_delay_ms,
                    num_frequencies=num_frequencies,
                    traj_steps=traj_steps,
                    load_images=load_images,
                    crop_size=crop_size,
                )
            )
        except ValueError as error:
            if "No valid windows" not in str(error):
                raise
    if not datasets:
        raise ValueError("No sequence produced a valid delayed-motion window")
    return ConcatDataset(datasets)


def _loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    seed: int,
    persistent_workers: bool = False,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent_workers and num_workers > 0,
        generator=generator,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )


def build_data_loaders(
    root: str,
    batch_size: int = 128,
    num_workers: int = 4,
    history: int = HISTORY,
    stride: int = STRIDE,
    delay_range_ms: Tuple[float, float] = (DELAY_MIN_MS, DELAY_MAX_MS),
    eval_delay_ms: float = 100.0,
    num_frequencies: int = FOURIER_FREQUENCIES,
    seed: int = DEFAULT_SEED,
    strict: bool = True,
    splits: Sequence[str] = ("train", "val", "test"),
    traj_steps: int = TRAJ_STEPS,
    load_images: bool = False,
    crop_size: int = 64,
) -> Dict[str, DataLoader]:
    """Build train/validation/test DataLoaders across all available datasets.

    Training samples a delay uniformly from delay_range_ms. Validation and test
    use one fixed delay, and all splits share the maximum-delay anchor set so
    model comparisons see the same windows.
    """
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers non-negative")
    if eval_delay_ms > delay_range_ms[1]:
        raise ValueError("eval_delay_ms cannot exceed the maximum training delay")
    split_specs = discover_splits(root, seed=seed, strict=strict)
    max_delay_ms = delay_range_ms[1]
    loaders: Dict[str, DataLoader] = {}
    for split in splits:
        if split not in ("train", "val", "test"):
            raise ValueError("Unknown split {}".format(split))
        fixed_delay = None if split == "train" else eval_delay_ms
        datasets = [
            _join_sequences(
                list(dataset_splits[split].values()),
                history,
                stride,
                delay_range_ms,
                fixed_delay,
                max_delay_ms,
                num_frequencies,
                traj_steps,
                load_images,
                crop_size,
            )
            for dataset_splits in split_specs.values()
            if dataset_splits[split]
        ]
        if not datasets:
            raise ValueError("No sequences available for the {} split".format(split))
        loaders[split] = _loader(
            ConcatDataset(datasets),
            batch_size,
            num_workers,
            shuffle=(split == "train"),
            seed=seed,
            persistent_workers=(split == "train"),
        )
    return loaders


def build_eval_loaders(
    root: str,
    delays_ms: Sequence[float] = EVAL_DELAYS_MS,
    split: str = "test",
    batch_size: int = 128,
    num_workers: int = 4,
    history: int = HISTORY,
    stride: int = STRIDE,
    delay_range_ms: Tuple[float, float] = (DELAY_MIN_MS, DELAY_MAX_MS),
    num_frequencies: int = FOURIER_FREQUENCIES,
    seed: int = DEFAULT_SEED,
    strict: bool = True,
    traj_steps: int = TRAJ_STEPS,
    load_images: bool = False,
    crop_size: int = 64,
) -> Dict[float, DataLoader]:
    """Build one evaluation loader per delay using an identical anchor set."""
    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test'")
    if not delays_ms or any(delay <= 0 for delay in delays_ms):
        raise ValueError("delays_ms must contain positive delays")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers non-negative")

    split_specs = discover_splits(root, seed=seed, strict=strict)
    max_delay_ms = max(max(delays_ms), delay_range_ms[1])
    pieces = [
        _join_sequences(
            list(dataset_splits[split].values()),
            history,
            stride,
            delay_range_ms,
            float(delays_ms[0]),
            max_delay_ms,
            num_frequencies,
            traj_steps,
            load_images,
            crop_size,
        )
        for dataset_splits in split_specs.values()
        if dataset_splits[split]
    ]
    if not pieces:
        raise ValueError("No sequences available for the {} split".format(split))
    base = ConcatDataset(pieces)
    return {
        float(delay_ms): _loader(
            retarget_dataset(base, float(delay_ms)),
            batch_size,
            num_workers,
            shuffle=False,
            seed=seed,
        )
        for delay_ms in delays_ms
    }
