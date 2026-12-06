"""Field data reader: seismic_full/seismic<k>.npy and vmodel_full/vmodel<k>.npy (500 samples per file).

Gathers are standardised per shot and clipped to [-8, 8]; velocities are scaled to [0, 1] per model.
The split file holds one label per sample: 0 expert-train, 1 expert-val, 2 fusion-train,
3 fusion-val, 4 test, -1 guard band (unused).
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


SPLIT_NAMES = {
    "train": 0,
    "val": 1,
    "test": 2,
}


class OpenFWI256Dataset(Dataset):
    def __init__(
        self,
        data_root,
        split="train",
        split_id=None,
        max_samples=None,
        normalize_seismic=True,
        normalize_velocity=True,
        split_file=None,
    ):
        self.data_root = Path(data_root)
        if split_id is None:
            split_id = SPLIT_NAMES[split]
        self.split = split
        self.split_id = int(split_id)
        self.normalize_seismic = normalize_seismic
        self.normalize_velocity = normalize_velocity
        self._seismic_cache = {}
        self._vmodel_cache = {}

        split_flags = np.load(split_file if split_file is not None else self.data_root / "split_by_inline.npy", allow_pickle=False)
        indices = np.flatnonzero(split_flags == self.split_id).astype(np.int64)
        if max_samples is not None:
            indices = indices[: int(max_samples)]
        self.indices = indices
        if len(self.indices) == 0:
            raise ValueError(f"No samples found for split_id={self.split_id}")

    def __len__(self):
        return len(self.indices)

    @staticmethod
    def global_to_file_offset(global_index):
        return int(global_index // 500 + 1), int(global_index % 500)

    def _load_array(self, cache, subdir, prefix, file_id):
        if file_id not in cache:
            cache[file_id] = np.load(self.data_root / subdir / f"{prefix}{file_id}.npy", mmap_mode="r")
        return cache[file_id]

    def __getitem__(self, idx):
        global_index = int(self.indices[idx])
        file_id, offset = self.global_to_file_offset(global_index)
        seismic_file = self._load_array(self._seismic_cache, "seismic_full", "seismic", file_id)
        vmodel_file = self._load_array(self._vmodel_cache, "vmodel_full", "vmodel", file_id)

        x = np.array(seismic_file[offset], dtype=np.float32, copy=True)
        y = np.array(vmodel_file[offset], dtype=np.float32, copy=True)

        x = np.nan_to_num(x)
        if self.normalize_seismic:
            x_mean = x.mean(axis=(1, 2), keepdims=True)
            x_std = x.std(axis=(1, 2), keepdims=True)
            x = (x - x_mean) / np.maximum(x_std, 1e-6)
            x = np.clip(x, -8.0, 8.0)

        y_min = float(y.min())
        y_max = float(y.max())
        if self.normalize_velocity:
            y = (y - y_min) / max(y_max - y_min, 1e-6)

        return {
            "seismic": torch.from_numpy(x),
            "vmodel": torch.from_numpy(y[None, :, :]),
            "vmin": torch.tensor(y_min, dtype=torch.float32),
            "vmax": torch.tensor(y_max, dtype=torch.float32),
            "global_index": torch.tensor(global_index, dtype=torch.long),
        }
