
#!/usr/bin/env python3
"""Download only DanceTrack GT annotations from Hugging Face dataset zips.

The full ZIP files contain all images and are several GB in size.
This script uses HTTP Range Requests via remotezip to extract only:
    - gt/gt.txt
    - seqinfo.ini

Usage:
    pip install remotezip
    python tools/download_dancetrack_annotations.py --out data/raw

You can change the dataset source using:
    --base-url https://huggingface.co/datasets/noahcao/dancetrack/resolve/main

Or set:
    DANCETRACK_BASE_URL=https://hf-mirror.com/datasets/noahcao/dancetrack/resolve/main
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

try:
    from remotezip import RemoteZip
except ImportError as exc:
    raise SystemExit(
        "Please install remotezip first: python -m pip install remotezip"
    ) from exc


# Default: Hugging Face mirror
DEFAULT_BASE_URL = (
    "https://hf-mirror.com/datasets/noahcao/dancetrack/resolve/main"
)

# Dataset ZIP files
SOURCES = {
    "train": ["train1.zip", "train2.zip"],
    "val": ["val.zip"],
}


def fetch_zip(
    zip_name: str,
    split: str,
    out_root: Path,
    base_url: str,
) -> int:
    """Extract GT annotations and sequence metadata from one remote ZIP."""

    url = f"{base_url.rstrip('/')}/{zip_name}"

    print(f"\nReading {zip_name} ...", flush=True)
    print(f"URL: {url}", flush=True)

    try:
        with RemoteZip(url) as z:
            names = z.namelist()

            wanted = [
                name
                for name in names
                if name.endswith("/gt/gt.txt")
                or name.endswith("/seqinfo.ini")
            ]

            count = 0

            for name in wanted:
                parts = name.split("/")

                # Expected structure:
                # train1/dancetrack0044/gt/gt.txt
                if len(parts) < 3:
                    continue

                seq = parts[1]
                relative = "/".join(parts[2:])

                destination = (
                    out_root
                    / "DanceTrack"
                    / "dancetrack"
                    / split
                    / seq
                    / relative
                )

                destination.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                destination.write_bytes(z.read(name))
                count += 1

            print(
                f"  Saved {count} annotation files from {zip_name}",
                flush=True,
            )

            return count

    except Exception as exc:
        raise RuntimeError(
            f"Failed to read {zip_name}.\n"
            f"URL: {url}\n"
            f"Please check whether the server is reachable "
            f"and supports HTTP Range Requests.\n"
            f"Original error: {exc}"
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download DanceTrack annotations only."
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw"),
        help="Output directory (default: data/raw)",
    )

    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        choices=["train", "val"],
        help="Dataset splits to download",
    )

    parser.add_argument(
        "--base-url",
        type=str,
        default=os.environ.get(
            "DANCETRACK_BASE_URL",
            DEFAULT_BASE_URL,
        ),
        help="Base URL of the DanceTrack ZIP files",
    )

    args = parser.parse_args()

    total = 0

    print(f"Dataset source: {args.base_url}")
    print(f"Output directory: {args.out}")

    for split in args.splits:
        for zip_name in SOURCES[split]:
            total += fetch_zip(
                zip_name=zip_name,
                split=split,
                out_root=args.out,
                base_url=args.base_url,
            )

    print(
        f"\nDone: {total} annotation files saved under {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
