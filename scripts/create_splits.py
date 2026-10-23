#!/usr/bin/env python3
"""Build the dataset index, split it (group-aware, Section 26), and save
the splits to disk so every later script uses the exact same partition.

Usage:
    python scripts/create_splits.py [--config config.yaml]
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.dataset.preprocessing import build_dataset_index
from src.dataset.split import split_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg.paths
    data_cfg = cfg.data

    samples, stats = build_dataset_index(
        casia_root=paths.casia_root,
        authentic_dir=paths.authentic_dir,
        tampered_dir=paths.tampered_dir,
        groundtruth_dir=paths.groundtruth_dir,
    )
    stats.print_summary()

    if stats.total_samples == 0:
        print("No valid samples found; aborting split.")
        sys.exit(1)

    splits = split_dataset(
        samples,
        train_ratio=data_cfg.train_ratio,
        val_ratio=data_cfg.val_ratio,
        test_ratio=data_cfg.test_ratio,
        seed=cfg.seed,
    )

    splits_dir = Path(paths.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_samples in splits.items():
        out_path = splits_dir / f"{split_name}.json"
        payload = [dataclasses.asdict(s) for s in split_samples]
        out_path.write_text(json.dumps(payload, indent=2))

        n_real = sum(1 for s in split_samples if s.label == 0)
        n_fake = sum(1 for s in split_samples if s.label == 1)
        print(f"{split_name}: {len(split_samples)} samples ({n_real} real, {n_fake} fake) -> {out_path}")


if __name__ == "__main__":
    main()
