"""The five DL-FWI experts on OpenFWI (70 x 70) and the OpenFWI data reader.

The expert networks are the authors' released code, fetched by third_party/setup.sh;
this module only builds them. Set HERF_THIRD_PARTY to use another location.
"""
import csv
import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

EXPERTS = ("inversionnet", "aba_fwi", "ddnet70", "futefwi_adapted", "tdmf_fwi")
THIRD_PARTY = Path(os.environ.get("HERF_THIRD_PARTY", Path(__file__).resolve().parent.parent / "third_party"))


def add_code_paths(code_root):
    code_root = Path(code_root)
    for path in [
        code_root / "OpenFWI",
        code_root / "ABA-FWI_2.0",
        code_root / "fute-fwi",
        code_root / "TDMF-FWI",
    ]:
        sys.path.insert(0, str(path))


def import_from_file(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_model(model_name, code_root=THIRD_PARTY):
    add_code_paths(code_root)
    code_root = Path(code_root)
    if model_name == "inversionnet":
        module = import_from_file("openfwi_network", code_root / "OpenFWI" / "network.py")
        return module.InversionNet()
    if model_name == "aba_fwi":
        # ABA_FWI imports data.show only for plotting helpers, which need a display.
        sys.modules.setdefault("data.show", types.ModuleType("data.show"))
        module = import_from_file("aba_fwi_net", code_root / "ABA-FWI_2.0" / "net" / "ABA_FWI.py")
        return module.ABA_FWI()
    if model_name == "ddnet70":
        module = import_from_file("ddnet70_net", code_root / "ABA-FWI_2.0" / "net" / "DDNet70.py")
        return module.DDNet70Model(n_classes=1, in_channels=5, is_deconv=True, is_batchnorm=True)
    if model_name == "futefwi_adapted":
        from models import FuteFWI

        class FuteFWI70Adapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = FuteFWI()

            def forward(self, x):
                # FuTE-FWI expects 5 x 2000 x 70 and predicts 140 x 70; we resample the
                # gathers in time and the output to the 70 x 70 OpenFWI model.
                x = nn.functional.interpolate(x, size=(2000, 70), mode="bilinear", align_corners=False)
                y = self.base(x)
                return nn.functional.interpolate(y, size=(70, 70), mode="bilinear", align_corners=False)

        return FuteFWI70Adapter()
    if model_name == "tdmf_fwi":
        sys.modules.setdefault("data.show", types.ModuleType("data.show"))
        module = import_from_file("tdmf_fwi_net", code_root / "TDMF-FWI" / "net" / "TDMF_FWI.py")
        return module.TDMF_FWI()
    raise ValueError(f"Unknown model: {model_name}")


def first_prediction(output):
    """Velocity output of single- and dual-head networks (DDNet70 also returns boundaries)."""
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def read_split_rows(index_csv, split):
    rows = []
    with Path(index_csv).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == split:
                rows.append(row)
    rows = sorted(rows, key=lambda r: (int(r["family"]), int(r["block"])))
    if not rows:
        raise ValueError(f"No rows for split={split}")
    return rows


def normalize_gather(x):
    """Per-shot standardisation, clipped to [-8, 8]."""
    x = np.nan_to_num(x)
    x_mean = x.mean(axis=(1, 2), keepdims=True)
    x_std = x.std(axis=(1, 2), keepdims=True)
    return np.clip((x - x_mean) / np.maximum(x_std, 1e-6), -8.0, 8.0)


def normalize_model(y):
    """Per-model min-max scaling of the velocity to [-1, 1]."""
    y_min, y_max = float(y.min()), float(y.max())
    return ((y - y_min) / max(y_max - y_min, 1e-6)) * 2.0 - 1.0, y_min, y_max


class OpenFWISplit(Dataset):
    """Samples of one split, listed file by file in the split CSV (family, block, seis_file, vel_file, samples)."""

    def __init__(self, data_root, index_csv, split, max_files=None, max_samples=None, transform_gather=None):
        self.data_root = Path(data_root)
        rows = read_split_rows(index_csv, split)
        if max_files is not None and int(max_files) > 0:
            rows = rows[: int(max_files)]
        self.rows = rows
        self.samples_per_file = int(rows[0]["samples"])
        self.length = len(rows) * self.samples_per_file
        if max_samples is not None and int(max_samples) > 0:
            self.length = min(self.length, int(max_samples))
        self.transform_gather = transform_gather
        self._seis_cache = {}
        self._vel_cache = {}

    def __len__(self):
        return self.length

    def _load(self, cache, filename):
        if filename not in cache:
            cache[filename] = np.load(self.data_root / filename, mmap_mode="r")
        return cache[filename]

    def __getitem__(self, index):
        file_idx = int(index // self.samples_per_file)
        offset = int(index % self.samples_per_file)
        row = self.rows[file_idx]
        seis = self._load(self._seis_cache, row["seis_file"])
        vel = self._load(self._vel_cache, row["vel_file"])
        x = np.nan_to_num(np.array(seis[offset], dtype=np.float32, copy=True))
        if self.transform_gather is not None:
            x = self.transform_gather(x, int(row["family"]), int(row["block"]), offset)
        x = normalize_gather(x)
        y_phys = np.array(vel[offset], dtype=np.float32, copy=True)
        y_norm, y_min, y_max = normalize_model(y_phys)
        return {
            "seismic": torch.from_numpy(x),
            "target_norm": torch.from_numpy(y_norm),
            "target_phys": torch.from_numpy(y_phys),
            "y_min": torch.tensor(y_min, dtype=torch.float32),
            "y_max": torch.tensor(y_max, dtype=torch.float32),
            "family": torch.tensor(int(row["family"]), dtype=torch.int32),
            "block": torch.tensor(int(row["block"]), dtype=torch.int32),
            "offset": torch.tensor(offset, dtype=torch.int32),
        }
