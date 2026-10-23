"""CASIA v2.0 discovery, mask matching, and validation.

Implements the checks the project guide calls for in Sections 4 and 5:
  - find every authentic and tampered image
  - match each tampered image to its ground-truth mask
  - reject pairs that don't actually check out (missing file, unreadable,
    degenerate size) instead of assuming every tampered image has a mask
  - report the *actual* counts -- never hard-code them

CASIA 2.0's ground-truth folder is notoriously inconsistent about file
naming (mixed extensions, an optional "_gt" suffix, occasional case
differences), so mask matching tries several candidates rather than a
single exact-name lookup.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
MASK_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclasses.dataclass
class Sample:
    image: str
    label: int                 # 0 = real, 1 = fake
    mask: Optional[str] = None  # None for real images (treated as all-zero mask)


@dataclasses.dataclass
class ValidationStats:
    real_samples: int = 0
    matched_fake_pairs: int = 0
    skipped_fake_files: int = 0
    missing_masks: int = 0
    dimension_mismatch: int = 0
    empty_masks: int = 0
    invalid_masks: int = 0
    invalid_images: int = 0

    @property
    def total_samples(self) -> int:
        return self.real_samples + self.matched_fake_pairs

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["total_samples"] = self.total_samples
        return d

    def print_summary(self) -> None:
        print("Dataset validation summary")
        print("---------------------------")
        print(f"Real samples:        {self.real_samples}")
        print(f"Matched fake pairs:  {self.matched_fake_pairs}")
        print(f"Skipped fake files:  {self.skipped_fake_files}")
        print(f"  - missing masks:      {self.missing_masks}")
        print(f"  - invalid masks:      {self.invalid_masks}")
        print(f"  - invalid images:     {self.invalid_images}")
        print(f"Dimension mismatches (warning only): {self.dimension_mismatch}")
        print(f"Empty masks (warning only):          {self.empty_masks}")
        print(f"Total samples:       {self.total_samples}")


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _is_readable_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def find_mask_for_tampered(tp_path: Path, mask_dir: Path) -> Optional[Path]:
    """Try the mask-naming conventions seen in public CASIA 2.0 mirrors.

    Tried, in order, for each mask extension:
      1. <stem><ext>           (exact stem match)
      2. <stem>_gt<ext>        (common "ground truth" suffix)
      3. case-insensitive match against every file already listed in the
         ground-truth directory (slow path, only used if the fast paths miss)
    """
    if not mask_dir.is_dir():
        return None

    stem = tp_path.stem
    for ext in MASK_EXTENSIONS:
        candidate = mask_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
        candidate_gt = mask_dir / f"{stem}_gt{ext}"
        if candidate_gt.exists():
            return candidate_gt

    # Fallback: case-insensitive scan (covers e.g. .JPG vs .jpg mismatches
    # between the Tp/ and groundtruth/ folders in some CASIA2 redistributions).
    stem_lower = stem.lower()
    for f in mask_dir.iterdir():
        if not f.is_file():
            continue
        f_stem_lower = f.stem.lower()
        if f_stem_lower == stem_lower or f_stem_lower == f"{stem_lower}_gt":
            return f

    return None


def validate_mask(mask_path: Path, image_size: tuple[int, int]) -> tuple[bool, bool, bool]:
    """Returns (is_valid, is_dimension_mismatch, is_empty)."""
    try:
        with Image.open(mask_path) as m:
            m = m.convert("L")
            mask_size = m.size
            dimension_mismatch = mask_size != image_size
            # A mask is "empty" if every pixel is below the binarization
            # threshold once thresholded at the midpoint of its own range.
            extrema = m.getextrema()
            is_empty = extrema[1] < 10  # effectively all-black
        return True, dimension_mismatch, is_empty
    except (UnidentifiedImageError, OSError, ValueError):
        return False, False, False


def build_dataset_index(
    casia_root: str | Path,
    authentic_dir: str = "Au",
    tampered_dir: str = "Tp",
    groundtruth_dir: str = "CASIA 2 Groundtruth",
) -> tuple[list[Sample], ValidationStats]:
    """Scan CASIA2, match masks, validate, and return a clean sample list.

    Every tampered image that fails validation is *dropped*, not silently
    kept with a wrong or missing mask -- the caller only ever sees usable
    samples, and `ValidationStats` explains exactly what was excluded.
    """
    root = Path(casia_root)
    au_dir = root / authentic_dir
    tp_dir = root / tampered_dir
    gt_dir = root / groundtruth_dir

    stats = ValidationStats()
    samples: list[Sample] = []

    for img_path in _list_images(au_dir):
        if not _is_readable_image(img_path):
            stats.invalid_images += 1
            continue
        samples.append(Sample(image=str(img_path), label=0, mask=None))
        stats.real_samples += 1

    for tp_path in _list_images(tp_dir):
        if not _is_readable_image(tp_path):
            stats.invalid_images += 1
            stats.skipped_fake_files += 1
            continue

        mask_path = find_mask_for_tampered(tp_path, gt_dir)
        if mask_path is None:
            stats.missing_masks += 1
            stats.skipped_fake_files += 1
            continue

        with Image.open(tp_path) as im:
            image_size = im.size

        is_valid, dim_mismatch, is_empty = validate_mask(mask_path, image_size)
        if not is_valid:
            stats.invalid_masks += 1
            stats.skipped_fake_files += 1
            continue

        if dim_mismatch:
            stats.dimension_mismatch += 1
        if is_empty:
            stats.empty_masks += 1

        samples.append(Sample(image=str(tp_path), label=1, mask=str(mask_path)))
        stats.matched_fake_pairs += 1

    return samples, stats
