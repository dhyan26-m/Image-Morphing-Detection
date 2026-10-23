from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.dataset.casia import CASIADataset
from src.dataset.preprocessing import Sample, build_dataset_index
from src.dataset.split import split_dataset


def _make_image(path: Path, size=(64, 64), color=(120, 120, 120)):
    Image.new("RGB", size, color).save(path)


def _make_mask(path: Path, size=(64, 64), forged_box=(10, 10, 30, 30)):
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    x0, y0, x1, y1 = forged_box
    arr[y0:y1, x0:x1] = 255
    Image.fromarray(arr, mode="L").save(path)


def _build_synthetic_casia(root: Path, n_real=3, n_fake=3, n_missing_mask=1):
    au_dir = root / "Au"
    tp_dir = root / "Tp"
    gt_dir = root / "CASIA 2 Groundtruth"
    for d in (au_dir, tp_dir, gt_dir):
        d.mkdir(parents=True, exist_ok=True)

    for i in range(n_real):
        _make_image(au_dir / f"Au_ani_{i:05d}.jpg")

    for i in range(n_fake):
        stem = f"Tp_D_CND_S_N_ani{i:05d}_txt{i:05d}_{i:05d}"
        _make_image(tp_dir / f"{stem}.jpg")
        if i < n_fake - n_missing_mask:
            _make_mask(gt_dir / f"{stem}_gt.png")

    return au_dir, tp_dir, gt_dir


def test_build_dataset_index_matches_masks_and_counts_missing(tmp_path):
    root = tmp_path / "CASIA2"
    _build_synthetic_casia(root, n_real=3, n_fake=3, n_missing_mask=1)

    samples, stats = build_dataset_index(root)

    assert stats.real_samples == 3
    assert stats.matched_fake_pairs == 2
    assert stats.missing_masks == 1
    assert stats.skipped_fake_files == 1
    assert stats.total_samples == 5
    assert len(samples) == 5

    fake_samples = [s for s in samples if s.label == 1]
    assert all(s.mask is not None for s in fake_samples)


def test_build_dataset_index_empty_casia_root_returns_no_samples(tmp_path):
    samples, stats = build_dataset_index(tmp_path / "does_not_exist")
    assert samples == []
    assert stats.total_samples == 0


def test_split_dataset_is_disjoint_and_covers_all_samples(tmp_path):
    root = tmp_path / "CASIA2"
    _build_synthetic_casia(root, n_real=10, n_fake=10, n_missing_mask=0)
    samples, _ = build_dataset_index(root)

    splits = split_dataset(samples, seed=42)
    all_ids = set()
    for split_name, split_samples in splits.items():
        ids = {s.image for s in split_samples}
        assert not (ids & all_ids), f"Leakage detected involving split '{split_name}'"
        all_ids |= ids

    assert all_ids == {s.image for s in samples}


def test_casia_dataset_item_shapes_and_binarized_mask(tmp_path):
    root = tmp_path / "CASIA2"
    _build_synthetic_casia(root, n_real=1, n_fake=1, n_missing_mask=0)
    samples, _ = build_dataset_index(root)

    dataset = CASIADataset(samples, image_size=224, train=False)
    for i in range(len(dataset)):
        item = dataset[i]
        assert item["image"].shape == (3, 224, 224)
        assert item["mask"].shape == (1, 224, 224)
        assert item["label"].dtype == torch.long
        unique_vals = torch.unique(item["mask"])
        assert set(unique_vals.tolist()).issubset({0.0, 1.0})


def test_real_sample_gets_all_zero_mask(tmp_path):
    root = tmp_path / "CASIA2"
    _build_synthetic_casia(root, n_real=1, n_fake=0, n_missing_mask=0)
    samples, _ = build_dataset_index(root)

    real_sample = next(s for s in samples if s.label == 0)
    dataset = CASIADataset([real_sample], image_size=64, train=False)
    item = dataset[0]

    assert item["mask"].sum().item() == 0
