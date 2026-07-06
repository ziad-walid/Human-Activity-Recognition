"""Prepare the UCI HAR (Human Activity Recognition) dataset.

The dataset ships with this repository as ``data/UCI_HAR_Dataset.zip`` (~58 MB).
The extracted folder (~270 MB) is regenerated here rather than committed.

Run this once from anywhere in the project:

    python scripts/download_dataset.py

Resolution order:
    1. If ``UCI HAR Dataset/`` is already extracted -> nothing to do.
    2. If the bundled ``data/UCI_HAR_Dataset.zip`` is present -> extract it (offline).
    3. Otherwise -> download the archive from the UCI repository.

Either way you end up with a ``UCI HAR Dataset/`` folder in the project root,
exactly where the notebook expects it.

Reference:
    Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013).
    A Public Domain Dataset for Human Activity Recognition Using Smartphones.
    UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

# Paths are resolved relative to the repository root (parent of this script's
# folder), so the script works regardless of the current working directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = REPO_ROOT / "UCI HAR Dataset"
BUNDLED_ZIP = REPO_ROOT / "data" / "UCI_HAR_Dataset.zip"
SENTINEL = TARGET_DIR / "train" / "X_train.txt"

# Remote mirrors, used only if the bundled zip is missing.
DATA_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
    "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
]


def _is_ready() -> bool:
    return SENTINEL.exists()


def _extract(zf: zipfile.ZipFile, dest: Path) -> None:
    """Extract, skipping macOS ``__MACOSX`` cruft and any nested archive."""
    nested = next((n for n in zf.namelist() if n.endswith("UCI HAR Dataset.zip")), None)
    if nested:
        print("Found nested archive, extracting inner dataset...")
        with zipfile.ZipFile(io.BytesIO(zf.read(nested))) as inner:
            _extract(inner, dest)
        return
    for member in zf.namelist():
        if member.startswith("__MACOSX/") or member.endswith(".DS_Store"):
            continue
        zf.extract(member, dest)


def _download(url: str) -> bytes:
    print(f"Downloading: {url}")
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req) as resp:  # noqa: S310 (trusted UCI host)
        total = resp.length or 0
        chunks, read = [], 0
        while True:
            chunk = resp.read(1 << 20)  # 1 MB
            if not chunk:
                break
            chunks.append(chunk)
            read += len(chunk)
            if total:
                print(f"  {read / 1e6:6.1f} / {total / 1e6:6.1f} MB", end="\r")
    print()
    return b"".join(chunks)


def main() -> int:
    if _is_ready():
        print(f"'{TARGET_DIR.name}' already extracted - nothing to do.")
        return 0

    # 1. Prefer the bundled zip (offline, no network needed).
    if BUNDLED_ZIP.exists():
        print(f"Extracting bundled '{BUNDLED_ZIP.relative_to(REPO_ROOT)}'...")
        with zipfile.ZipFile(BUNDLED_ZIP) as zf:
            _extract(zf, REPO_ROOT)
        if _is_ready():
            print(f"Done. Dataset ready at '{TARGET_DIR}'.")
            return 0
        print("Bundled zip extracted but expected files were not found.", file=sys.stderr)

    # 2. Fall back to downloading from UCI.
    last_error: Exception | None = None
    for url in DATA_URLS:
        try:
            data = _download(url)
            print("Extracting...")
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                _extract(zf, REPO_ROOT)
            break
        except Exception as exc:  # noqa: BLE001
            print(f"  Failed ({exc}); trying next mirror...")
            last_error = exc
    else:
        print("\nAll download mirrors failed.", file=sys.stderr)
        print(f"Last error: {last_error}", file=sys.stderr)
        print(
            "\nManual fallback: download from "
            "https://archive.ics.uci.edu/dataset/240/ and unzip into the project "
            f"root so that\n'{SENTINEL}' exists.",
            file=sys.stderr,
        )
        return 1

    if _is_ready():
        print(f"\nDone. Dataset ready at '{TARGET_DIR}'.")
        return 0

    print(f"\nExtraction finished but '{SENTINEL}' was not found.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
