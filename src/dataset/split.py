"""Train/val/test splitting with leakage avoidance (Section 26).

CASIA 2.0's tampered filenames typically encode the two authentic source
images used to build the composite, e.g.:

    Tp_D_CND_S_N_arc00076_arc00077_11700.jpg

We parse that pattern where present and use it as a *group key* so that a
splice and (as much as the filename lets us tell) the authentic images it
was built from land in the same split. Where the pattern doesn't match
(naming in the wild is inconsistent), the sample simply becomes its own
group -- strictly more conservative than grouping everything together.

This is a heuristic, not a guarantee: it only catches leakage the filename
actually reveals. It is documented here, deliberately, rather than
presented as a solved problem.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

from src.dataset.preprocessing import Sample

_CASIA_TAMPERED_PATTERN = re.compile(
    r"^Tp_[A-Z]_[A-Z]{3}_[SM]_[NB]_"
    r"(?P<src1>[a-zA-Z]+\d+)_"
    r"(?P<src2>[a-zA-Z]+\d+)_",
)


def _group_key(sample: Sample) -> str:
    stem = Path(sample.image).stem

    if sample.label == 0:
        # Authentic image: its own identity is the group, plus it's linked
        # below if it also turns up as a parsed source id for some Tp image.
        return f"au::{stem}"

    match = _CASIA_TAMPERED_PATTERN.match(stem)
    if match:
        return f"src::{match.group('src1')}::{match.group('src2')}"

    return f"tp::{stem}"


def _link_authentic_groups_to_sources(samples: list[Sample], groups: list[str]) -> list[str]:
    """Best-effort: if an authentic image's stem matches a source id parsed
    from some tampered sample's group key, fold the authentic sample into
    that same group so it can't end up on the opposite side of a split from
    a composite built out of it.
    """
    source_ids_to_group: dict[str, str] = {}
    for g in groups:
        if g.startswith("src::"):
            _, src1, src2 = g.split("::")
            source_ids_to_group.setdefault(src1, g)
            source_ids_to_group.setdefault(src2, g)

    linked = list(groups)
    for i, sample in enumerate(samples):
        if sample.label != 0:
            continue
        stem = Path(sample.image).stem
        if stem in source_ids_to_group:
            linked[i] = source_ids_to_group[stem]
    return linked


def split_dataset(
    samples: list[Sample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[Sample]]:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    groups = [_group_key(s) for s in samples]
    groups = _link_authentic_groups_to_sources(samples, groups)

    indices = list(range(len(samples)))

    gss1 = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    train_idx, temp_idx = next(gss1.split(indices, groups=groups))

    temp_groups = [groups[i] for i in temp_idx]
    relative_val_size = val_ratio / (val_ratio + test_ratio)
    gss2 = GroupShuffleSplit(n_splits=1, train_size=relative_val_size, random_state=seed)
    val_rel_idx, test_rel_idx = next(gss2.split(temp_idx, groups=temp_groups))

    val_idx = [temp_idx[i] for i in val_rel_idx]
    test_idx = [temp_idx[i] for i in test_rel_idx]

    return {
        "train": [samples[i] for i in train_idx],
        "val": [samples[i] for i in val_idx],
        "test": [samples[i] for i in test_idx],
    }


def load_split(path: str | Path) -> list[Sample]:
    """Loads a split JSON file written by scripts/create_splits.py."""
    payload = json.loads(Path(path).read_text())
    return [Sample(**record) for record in payload]
