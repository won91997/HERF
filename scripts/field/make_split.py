#!/usr/bin/env python3
"""Five-way split of the field data by whole inlines, with guard bands between the groups.

The config lists, for each group, an inclusive inline range, and the guard ranges left unused:
{"splits": [["expert_train", 0, first, last], ["expert_val", 1, first, last],
            ["fusion_train", 2, first, last], ["fusion_val", 3, first, last], ["test", 4, first, last]],
 "guards": [[first, last], ...], "min_gap": 7}
The test group must equal the original test split of the dataset (split_by_inline.npy == 2).
Writes split_five_way.npy (one label per sample, -1 in guard bands) and manifest.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())

    inline = np.load(args.data_root / "sample_inline.npy", allow_pickle=False)
    original = np.load(args.data_root / "split_by_inline.npy", allow_pickle=False)
    if inline.ndim != 1 or original.shape != inline.shape:
        raise ValueError("Invalid source index shapes")
    for line in np.unique(inline):
        if len(np.unique(original[inline == line])) != 1:
            raise ValueError(f"Inline {line} crosses original splits")

    labels = np.full(inline.shape, -1, dtype=np.int8)
    groups = []
    for name, split_id, low, high in cfg["splits"]:
        mask = (inline >= low) & (inline <= high)
        if not mask.any() or np.any(labels[mask] != -1):
            raise ValueError(f"Empty or overlapping split: {name}")
        labels[mask] = split_id
        groups.append({"name": name, "id": split_id, "sample_count": int(mask.sum()),
                       "inline_count": int(np.unique(inline[mask]).size),
                       "observed_inline_minmax": [int(inline[mask].min()), int(inline[mask].max())]})
    if not np.array_equal(labels == 4, original == 2):
        raise ValueError("The test group must equal the original test split")
    expected_guard = np.zeros(len(inline), dtype=bool)
    for low, high in cfg["guards"]:
        expected_guard |= (inline >= low) & (inline <= high)
    if not np.array_equal(labels == -1, expected_guard):
        raise ValueError("Unassigned samples outside the guard bands")
    for left, right in zip(groups, groups[1:]):
        if right["observed_inline_minmax"][0] - left["observed_inline_minmax"][1] < cfg.get("min_gap", 7):
            raise ValueError("Adjacent groups are not separated by the guard band")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "split_five_way.npy", labels, allow_pickle=False)
    manifest = {"source_sample_count": int(len(inline)), "guard_sample_count": int((labels == -1).sum()), "splits": groups}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
