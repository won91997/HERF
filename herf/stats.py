"""Paired bootstrap tests on per-sample errors.

Synthetic data: resampling of samples, and a family-stratified bootstrap of whole data files
(file blocks), which respects the correlation between samples generated together.
Field data: resampling of whole test inlines.
"""
import numpy as np


def bootstrap_sample(values, rng, replicates, batch_size=200):
    means = []
    for start in range(0, replicates, batch_size):
        count = min(batch_size, replicates - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        means.append(values[indices].mean(axis=1))
    return np.concatenate(means)


def bootstrap_stratified_blocks(values, family, block, rng, replicates):
    keys = np.stack((family, block), axis=1)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    block_means = np.array([values[inverse == i].mean() for i in range(len(unique_keys))])
    block_sizes = np.array([(inverse == i).sum() for i in range(len(unique_keys))])
    if not np.all(block_sizes == block_sizes[0]):
        raise ValueError("File-block bootstrap requires equal-sized blocks")
    family_means = []
    for family_id in np.unique(unique_keys[:, 0]):
        family_blocks = block_means[unique_keys[:, 0] == family_id]
        indices = rng.integers(0, len(family_blocks), size=(replicates, len(family_blocks)))
        family_means.append(family_blocks[indices].mean(axis=1))
    return np.stack(family_means, axis=1).mean(axis=1), len(unique_keys)


def interval(means):
    return {
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
        "bootstrap_fraction_ge_zero": float((means >= 0).mean()),
    }


def per_sample_mae(paths, target, batch_size):
    arrays = [np.load(p, mmap_mode="r") for p in paths]
    if any(a.shape != target.shape for a in arrays):
        raise ValueError("Prediction and target shapes differ")
    out = np.empty((len(arrays), len(target)), dtype=np.float64)
    for start in range(0, len(target), batch_size):
        end = min(start + batch_size, len(target))
        y = np.asarray(target[start:end], dtype=np.float32)
        for i, a in enumerate(arrays):
            p = np.clip(np.asarray(a[start:end], dtype=np.float32), -1.0, 1.0)
            out[i, start:end] = np.abs(p - y).mean(axis=(1, 2, 3))
    return out


def inline_bootstrap_ci(per_inline_difference, seed=20261117, replicates=10000):
    """95% interval of the mean per-inline difference, resampling whole inlines."""
    d = np.asarray(per_inline_difference, dtype=np.float64)
    draws = np.random.default_rng(seed).integers(0, len(d), size=(replicates, len(d)))
    return np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist()
