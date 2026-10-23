#!/usr/bin/env python3
"""Scan CASIA2, match masks, validate pairs, print real counts.

Usage:
    python scripts/validate_dataset.py [--config config.yaml]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.dataset.preprocessing import build_dataset_index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg.paths

    samples, stats = build_dataset_index(
        casia_root=paths.casia_root,
        authentic_dir=paths.authentic_dir,
        tampered_dir=paths.tampered_dir,
        groundtruth_dir=paths.groundtruth_dir,
    )

    stats.print_summary()

    if stats.total_samples == 0:
        print(
            f"\nNo samples found under '{paths.casia_root}'. "
            "Check that the CASIA2 Au/, Tp/, and groundtruth folders are in place "
            "(see Section 5 of the project guide for the expected layout)."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
