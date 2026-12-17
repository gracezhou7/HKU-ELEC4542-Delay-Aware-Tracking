#!/usr/bin/env python3
"""Download only DanceTrack GT annotations from the official Hugging Face zips.

The full Hugging Face zips are 3-4 GB each because they contain all images.
This project only needs gt/gt.txt + seqinfo.ini, so this script uses HTTP range
requests (via remotezip) to fetch just those members.

Usage:
    pip install remotezip
    python scripts/download_dancetrack_annotations.py --out data/raw

Output:
    data/raw/DanceTrack/dancetrack/train/<seq>/gt/gt.txt
    data/raw/DanceTrack/dancetrack/train/<seq>/seqinfo.ini
    data/raw/DanceTrack/dancetrack/val/<seq>/...
"""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from remotezip import RemoteZip
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Please install remotezip first: pip install remotezip") from exc

BASE = "https://huggingface.co/datasets/noahcao/dancetrack/resolve/main/"
SOURCES = {
    "train": ["train1.zip", "train2.zip"],
    "val": ["val.zip"],
}


def fetch_zip(zip_name: str, split: str, out_root: Path) -> int:
    url = BASE + zip_name
    print(f"reading {zip_name} ...", flush=True)
    with RemoteZip(url) as z:
        names = z.namelist()
        wanted = [n for n in names if n.endswith("/gt/gt.txt") or n.endswith("/seqinfo.ini")]
        count = 0
        for name in wanted:
            parts = name.split("/")
            # e.g. train1/dancetrack0044/gt/gt.txt
            if len(parts) < 3:
                continue
            seq = parts[1]
            relative = "/".join(parts[2:])
            destination = out_root / "DanceTrack" / "dancetrack" / split / seq / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(z.read(name))
            count += 1
        print(f"  saved {count} files from {zip_name}", flush=True)
        return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"])
    args = parser.parse_args()
    total = 0
    for split in args.splits:
        for zip_name in SOURCES[split]:
            total += fetch_zip(zip_name, split, args.out)
    print(f"done: {total} annotation files under {args.out}")


if __name__ == "__main__":
    main()
