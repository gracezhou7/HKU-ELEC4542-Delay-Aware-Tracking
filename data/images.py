"""Optional target-centered crops for the PVT++ visual branch.

The motion models do not need pixels. When ``load_images`` is on and a frame
file exists, the dataset reads a square crop around the annotated box and
resizes it for the 3D convolution. Missing frames are reported by the caller;
this module does not invent appearance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


def find_frame_file(sequence_dir: Path, frame_id: int) -> Optional[Path]:
    """Return the image path for one frame, or None when it is not on disk."""
    names = (
        "{:08d}.jpg".format(frame_id),
        "{:06d}.jpg".format(frame_id),
        "{:05d}.jpg".format(frame_id),
        "{:04d}.jpg".format(frame_id),
        "{}.jpg".format(frame_id),
        "{:08d}.png".format(frame_id),
        "{:06d}.png".format(frame_id),
        "{}.png".format(frame_id),
    )
    folders = ("img1", "img", "imgs", "")
    for folder in folders:
        parent = sequence_dir / folder if folder else sequence_dir
        if not parent.is_dir():
            continue
        for name in names:
            path = parent / name
            if path.is_file():
                return path
    return None


def crop_box(
    image: "Image.Image",
    box: Sequence[float],
    size: int = 64,
    context: float = 2.0,
) -> "Image.Image":
    """Crop a square window around an xywh box and resize it to ``size``."""
    if size < 1:
        raise ValueError("size must be positive")
    if context <= 0:
        raise ValueError("context must be positive")
    x, y, width, height = (float(value) for value in box)
    cx = x + width / 2.0
    cy = y + height / 2.0
    side = max(width, height) * context
    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    right = int(round(cx + side / 2.0))
    bottom = int(round(cy + side / 2.0))
    # Pad with the image edge when the crop leaves the frame.
    crop = image.crop((left, top, right, bottom))
    return crop.resize((size, size), Image.BILINEAR)


def load_crop_array(
    sequence_dir: Path,
    frame_id: int,
    box: Sequence[float],
    size: int = 64,
) -> Optional[Tuple[float, ...]]:
    """Load one RGB crop as a flat tuple of length 3*size*size, or None."""
    if Image is None:
        return None
    path = find_frame_file(sequence_dir, frame_id)
    if path is None:
        return None
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        resized = crop_box(rgb, box, size=size)
    pixels = list(resized.getdata())
    values = []
    for red, green, blue in pixels:
        values.extend((red / 255.0, green / 255.0, blue / 255.0))
    return tuple(values)
