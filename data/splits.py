"""Dataset sequence discovery and deterministic sequence-level splits."""

import math
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Set

from data.annotations import SequenceSpec, _read_seqinfo
from data.protocol import DTB_FPS, SPLIT_SEED

DEFAULT_SEED = SPLIT_SEED
SPLITS = ("train", "val", "test")


def split_names(
    names: Iterable[str],
    counts: Mapping[str, int],
    seed: int = DEFAULT_SEED,
) -> Dict[str, List[str]]:
    """Shuffle unique names reproducibly and assign the requested split sizes."""
    ordered_names = sorted(set(names))
    if sum(counts.values()) != len(ordered_names):
        raise ValueError(
            "Split sizes total {}, but {} unique sequences were found".format(
                sum(counts.values()), len(ordered_names)
            )
        )
    if any(count < 0 for count in counts.values()):
        raise ValueError("Split sizes cannot be negative")

    shuffled = list(ordered_names)
    random.Random(seed).shuffle(shuffled)
    result: Dict[str, List[str]] = {}
    offset = 0
    for split in SPLITS:
        count = counts.get(split, 0)
        result[split] = sorted(shuffled[offset : offset + count])
        offset += count
    return result


def _sequence_dirs(parent: Path) -> List[Path]:
    if not parent.is_dir():
        raise FileNotFoundError("Dataset directory does not exist: {}".format(parent))
    return sorted(
        path.parent.parent
        for path in parent.glob("*/gt/gt.txt")
        if path.is_file()
    )


def _spec(
    sequence_dir: Path,
    name: str,
    fps: float,
    annotation_format: str = "mot",
    dataset: str = "unknown",
) -> SequenceSpec:
    if annotation_format == "otb":
        preferred = sequence_dir / "groundtruth_rect.txt"
        candidates = [preferred] if preferred.is_file() else sorted(
            sequence_dir.glob("groundtruth_rect*.txt")
        )
        if not candidates:
            raise FileNotFoundError(
                "Missing OTB ground truth in {}".format(sequence_dir)
            )
        return SequenceSpec(
            name=name,
            annotation_path=candidates[0],
            fps=fps,
            format="otb",
            dataset=dataset,
        )
    annotation_path = sequence_dir / "gt" / "gt.txt"
    if not annotation_path.is_file():
        raise FileNotFoundError("Missing MOT ground truth: {}".format(annotation_path))
    return SequenceSpec(
        name=name, annotation_path=annotation_path, fps=fps, dataset=dataset
    )


def _require_count(
    dataset: str, split: str, actual: int, expected: int, strict: bool = True
) -> None:
    if actual != expected and strict:
        raise ValueError(
            "{} {}: expected {} sequences, found {}".format(
                dataset, split, expected, actual
            )
        )


def _dtb_sequence_dirs(parent: Path) -> List[Path]:
    dirs: Set[Path] = set()
    for path in parent.rglob("gt/gt.txt"):
        if path.is_file():
            dirs.add(path.parent.parent)
    for path in parent.rglob("groundtruth_rect*.txt"):
        if path.is_file():
            dirs.add(path.parent)
    return sorted(dirs)


def _native_fps(sequence_dir: Path, dataset: str) -> float:
    """Read the native frameRate from a sequence's seqinfo.ini."""
    fps, _, _ = _read_seqinfo(sequence_dir)
    if fps is None or not math.isfinite(fps) or fps <= 0:
        raise ValueError(
            "{} frameRate is missing or invalid in {}".format(
                dataset, sequence_dir / "seqinfo.ini"
            )
        )
    return fps


def discover_splits(
    root: Path,
    seed: int = DEFAULT_SEED,
    strict: bool = True,
) -> Dict[str, Dict[str, SequenceSpec]]:
    """Discover raw datasets and return train/val/test sequence specs.

    Supported layouts:
      root/DanceTrack/{train,val}/<sequence>/gt/gt.txt
      root/MOT17/train/<sequence>-<detector>/gt/gt.txt
      root/MOT17Labels/train/<sequence>-<detector>/gt/gt.txt
      root/DTB70/<sequence>/{gt/gt.txt or groundtruth_rect.txt}

    With strict=False, datasets that are entirely absent are skipped; datasets
    that are present must still contain the expected number of sequences.
    """
    root = Path(root)
    result: Dict[str, Dict[str, SequenceSpec]] = {}

    dance_root = root / "DanceTrack"
    # The official DanceTrack zip may contain an extra "dancetrack" folder:
    #   DanceTrack/dancetrack/train/<seq>/gt/gt.txt
    # Accept both that layout and the flat layout used by some mirrors.
    if (dance_root / "dancetrack").is_dir():
        dance_root = dance_root / "dancetrack"
    dance_train_root = dance_root / "train"
    dance_val_root = dance_root / "val"
    if dance_train_root.is_dir() and dance_val_root.is_dir():
        dance_train_dirs = _sequence_dirs(dance_train_root)
        dance_val_dirs = _sequence_dirs(dance_val_root)
        _require_count("DanceTrack", "train", len(dance_train_dirs), 40, strict)
        _require_count("DanceTrack", "val", len(dance_val_dirs), 25, strict)
        if len({path.name for path in dance_train_dirs}) != len(dance_train_dirs):
            raise ValueError("DanceTrack train contains duplicate sequence names")
        dance_val_split = split_names(
            (path.name for path in dance_val_dirs),
            {"train": 0, "val": 10, "test": 15},
            seed,
        )
        # Native DanceTrack clock: each sequence uses the frameRate=20 stored
        # in its own seqinfo.ini so millisecond delays map to real elapsed time.
        dance_train = {
            path.name: _spec(
                path,
                path.name,
                _native_fps(path, "DanceTrack"),
                dataset="DanceTrack",
            )
            for path in dance_train_dirs
        }
        dance_val_by_name = {path.name: path for path in dance_val_dirs}
        dance_specs: Dict[str, SequenceSpec] = dict(dance_train)
        for name, path in dance_val_by_name.items():
            dance_specs[name] = _spec(
                path,
                name,
                _native_fps(path, "DanceTrack"),
                dataset="DanceTrack",
            )
        result["DanceTrack"] = {
            "train": dance_train,
            "val": {name: dance_specs[name] for name in dance_val_split["val"]},
            "test": {name: dance_specs[name] for name in dance_val_split["test"]},
        }
    elif strict:
        raise FileNotFoundError(
            "Missing DanceTrack train/val directories under {}".format(dance_root)
        )

    mot_root = root / "MOT17" / "train"
    if not mot_root.is_dir():
        mot_root = root / "MOT17Labels" / "train"
    if mot_root.is_dir():
        mot_dirs = _sequence_dirs(mot_root)
        variants: Dict[str, List[Path]] = {}
        for path in mot_dirs:
            base_name = re.sub(r"-(FRCNN|DPM|SDP)$", "", path.name)
            variants.setdefault(base_name, []).append(path)
        _require_count("MOT17", "unique train", len(variants), 7, strict)
        mot_split = split_names(
            variants.keys(), {"train": 5, "val": 1, "test": 1}, seed
        )
        mot_specs: Dict[str, SequenceSpec] = {}
        for name, candidates in variants.items():
            selected = sorted(
                candidates,
                key=lambda path: (not path.name.endswith("-FRCNN"), path.name),
            )[0]
            fps = _native_fps(selected, "MOT17")
            mot_specs[name] = _spec(selected, name, fps, dataset="MOT17")
        result["MOT17"] = {
            split: {name: mot_specs[name] for name in mot_split[split]}
            for split in SPLITS
        }
    elif strict:
        raise FileNotFoundError(
            "Missing MOT17 train annotations under {} or {}".format(
                root / "MOT17" / "train", root / "MOT17Labels" / "train"
            )
        )

    dtb_root = root / "DTB70"
    if dtb_root.is_dir():
        dtb_dirs = _dtb_sequence_dirs(dtb_root)
        _require_count("DTB70", "all", len(dtb_dirs), 70, strict)
        dtb_split = split_names(
            (path.name for path in dtb_dirs),
            {"train": 50, "val": 10, "test": 10},
            seed,
        )
        dtb_by_name = {path.name: path for path in dtb_dirs}
        dtb_specs: Dict[str, SequenceSpec] = {}
        for name, sequence_dir in dtb_by_name.items():
            annotation_format = (
                "otb" if list(sequence_dir.glob("groundtruth_rect*.txt")) else "mot"
            )
            # DTB70 has no per-sequence seqinfo.ini; use its native 30 FPS.
            dtb_fps = _read_seqinfo(sequence_dir)[0] or DTB_FPS
            dtb_specs[name] = _spec(
                sequence_dir,
                name,
                dtb_fps,
                annotation_format,
                dataset="DTB70",
            )
        result["DTB70"] = {
            split: {name: dtb_specs[name] for name in dtb_split[split]}
            for split in SPLITS
        }
    elif strict:
        raise FileNotFoundError("Missing DTB70 directory under {}".format(dtb_root))

    return result


def assert_protocol_splits(
    splits: Mapping[str, Mapping[str, object]],
    require_dtb: bool = False,
) -> None:
    """Check the project split sizes.

    DTB70 may be absent. A dataset that is present must still match
    DanceTrack 40/10/15, MOT17 5/1/1, or DTB70 50/10/10.
    """
    expected = {
        "DanceTrack": {"train": 40, "val": 10, "test": 15},
        "MOT17": {"train": 5, "val": 1, "test": 1},
        "DTB70": {"train": 50, "val": 10, "test": 10},
    }
    for name, counts in expected.items():
        if name not in splits:
            if name == "DTB70" and not require_dtb:
                continue
            raise FileNotFoundError("Protocol split is missing dataset {}".format(name))
        for split, count in counts.items():
            actual = len(splits[name][split])
            if actual != count:
                raise ValueError(
                    "{} {}: expected {} sequences, found {}".format(
                        name, split, count, actual
                    )
                )
