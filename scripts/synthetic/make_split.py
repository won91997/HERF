#!/usr/bin/env python3
"""Leakage-free five-way split of CurveFaultB by whole data files (500 samples each).

The original OpenFWI training files of every family are shuffled (seed 20260921) and assigned to
expert-train (20 per family), fusion-train (6) and fusion-val (2); the original validation files
become expert-val and the original test files the test set. The result is released as
splits/curvefaultb_split.csv, so this script need not be rerun. --source-csv lists the OpenFWI
files with columns split, family, block, samples, seis_file, vel_file, seis_shape, vel_shape,
seis_dtype, vel_dtype.
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


STRICT_SPLITS = ["expert_train", "expert_val", "fusion_train", "fusion_val", "test"]


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_family_train_rows(rows, seed, expert_train_blocks, fusion_train_blocks, fusion_val_blocks):
    grouped = defaultdict(list)
    for row in rows:
        grouped[int(row["family"])].append(row)

    out = []
    split_counts = Counter()
    rng = random.Random(seed)
    for family in sorted(grouped):
        family_rows = sorted(grouped[family], key=lambda r: int(r["block"]))
        rng.shuffle(family_rows)
        expected = expert_train_blocks + fusion_train_blocks + fusion_val_blocks
        if len(family_rows) != expected:
            raise ValueError(f"family={family} has {len(family_rows)} train rows, expected {expected}")

        assignments = (
            ["expert_train"] * expert_train_blocks
            + ["fusion_train"] * fusion_train_blocks
            + ["fusion_val"] * fusion_val_blocks
        )
        for row, split in zip(family_rows, assignments):
            item = dict(row)
            item["source_split"] = row["split"]
            item["split"] = split
            out.append(item)
            split_counts[(family, split)] += 1
    return out, split_counts


def passthrough_rows(rows, target_split):
    out = []
    for row in rows:
        item = dict(row)
        item["source_split"] = row["split"]
        item["split"] = target_split
        out.append(item)
    return out


def write_csv(path, rows):
    fieldnames = [
        "split",
        "source_split",
        "family",
        "block",
        "samples",
        "seis_file",
        "vel_file",
        "seis_shape",
        "vel_shape",
        "seis_dtype",
        "vel_dtype",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_npz(path, rows):
    payload = {}
    for split in STRICT_SPLITS:
        split_rows = [r for r in rows if r["split"] == split]
        payload[f"{split}_seis"] = np.array([r["seis_file"] for r in split_rows])
        payload[f"{split}_vel"] = np.array([r["vel_file"] for r in split_rows])
        payload[f"{split}_family"] = np.array([int(r["family"]) for r in split_rows], dtype=np.int16)
        payload[f"{split}_block"] = np.array([int(r["block"]) for r in split_rows], dtype=np.int16)
        payload[f"{split}_source_split"] = np.array([r["source_split"] for r in split_rows])
    np.savez(path, **payload)


def summarize(rows, args, out_dir):
    pair_keys = [(r["family"], r["block"], r["seis_file"], r["vel_file"]) for r in rows]
    overlaps = {}
    by_split = {split: set() for split in STRICT_SPLITS}
    for r in rows:
        by_split[r["split"]].add((r["family"], r["block"], r["seis_file"], r["vel_file"]))
    for i, left in enumerate(STRICT_SPLITS):
        for right in STRICT_SPLITS[i + 1:]:
            overlaps[f"{left}__{right}"] = len(by_split[left] & by_split[right])

    samples_by_split = Counter()
    pairs_by_split = Counter()
    pairs_by_family_split = Counter()
    blocks_by_family_split = defaultdict(lambda: defaultdict(list))
    source_by_split = Counter()
    for r in rows:
        split = r["split"]
        family = int(r["family"])
        block = int(r["block"])
        samples_by_split[split] += int(r["samples"])
        pairs_by_split[split] += 1
        pairs_by_family_split[(family, split)] += 1
        blocks_by_family_split[str(family)][split].append(block)
        source_by_split[(r["source_split"], split)] += 1

    return {
        "title": "CurveFaultB leakage-free five-way split",
        "source_csv": str(Path(args.source_csv)),
        "out_dir": str(out_dir),
        "seed": args.seed,
        "split_unit": "whole paired npy block; all 500 samples in a block stay in one split",
        "rule": {
            "old_train": {
                "expert_train_pairs_per_family": args.expert_train_blocks_per_family,
                "fusion_train_pairs_per_family": args.fusion_train_blocks_per_family,
                "fusion_val_pairs_per_family": args.fusion_val_blocks_per_family,
            },
            "old_val": "expert_val",
            "old_test": "test",
        },
        "total_pairs": len(rows),
        "unique_pairs": len(set(pair_keys)),
        "pairs_by_split": {split: pairs_by_split[split] for split in STRICT_SPLITS},
        "files_by_split": {split: pairs_by_split[split] * 2 for split in STRICT_SPLITS},
        "samples_by_split": {split: samples_by_split[split] for split in STRICT_SPLITS},
        "pairs_by_family_split": {
            f"{family}_{split}": count
            for (family, split), count in sorted(pairs_by_family_split.items())
        },
        "blocks_by_family_split": {
            family: {
                split: sorted(blocks)
                for split, blocks in split_map.items()
            }
            for family, split_map in sorted(blocks_by_family_split.items(), key=lambda x: int(x[0]))
        },
        "source_by_split": {
            f"{src}_to_{dst}": count
            for (src, dst), count in sorted(source_by_split.items())
        },
        "overlaps": overlaps,
        "leakage_policy": {
            "expert_train": "train experts only",
            "expert_val": "select expert best checkpoint only",
            "fusion_train": "train fusion model only after experts are frozen",
            "fusion_val": "select fusion best checkpoint only",
            "test": "final evaluation only",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=20260921)
    parser.add_argument("--expert-train-blocks-per-family", type=int, default=20)
    parser.add_argument("--fusion-train-blocks-per-family", type=int, default=6)
    parser.add_argument("--fusion-val-blocks-per-family", type=int, default=2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.source_csv)

    old_train = [r for r in rows if r["split"] == "train"]
    old_val = [r for r in rows if r["split"] == "val"]
    old_test = [r for r in rows if r["split"] == "test"]

    strict_rows, _ = split_family_train_rows(
        old_train,
        seed=args.seed,
        expert_train_blocks=args.expert_train_blocks_per_family,
        fusion_train_blocks=args.fusion_train_blocks_per_family,
        fusion_val_blocks=args.fusion_val_blocks_per_family,
    )
    strict_rows.extend(passthrough_rows(old_val, "expert_val"))
    strict_rows.extend(passthrough_rows(old_test, "test"))
    strict_rows = sorted(strict_rows, key=lambda r: (STRICT_SPLITS.index(r["split"]), int(r["family"]), int(r["block"])))

    write_csv(out_dir / "curvefaultb_strict_pairs_split.csv", strict_rows)
    write_npz(out_dir / "curvefaultb_strict_file_splits.npz", strict_rows)
    summary = summarize(strict_rows, args, out_dir)
    (out_dir / "curvefaultb_strict_split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if summary["total_pairs"] != summary["unique_pairs"]:
        raise SystemExit("duplicate pair detected in strict split")
    if any(summary["overlaps"].values()):
        raise SystemExit(f"split overlap detected: {summary['overlaps']}")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
