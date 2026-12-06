#!/usr/bin/env python3
"""Field-data fusion: cache expert predictions, fit fixed combinations, train and test fusion networks.

Stages (run in order; every output goes under --work):
  export     run one trained expert on fusion-train (2), fusion-val (3) and test (4); AMP, batch 2
  baselines  fit the weighted mean (simplex) and ridge stacking on fusion-train, ridge alpha on fusion-val
  train      train one learned combination (see METHODS) on fusion-train, select on fusion-val
  test       evaluate experts, fixed combinations and every trained method once on the test inlines,
             with paired inline-bootstrap intervals
  diversity  expert diversity on fusion-val (no fusion network involved)
  hull       share of test pixels outside the expert range, and the error of HERF and gating there

Velocities are in [0, 1]; the fusion network works in [-1, 1], as on the synthetic data, with the
synthetic recipe (AdamW 1e-3, weight decay 1e-4, cosine schedule, at most 200 epochs, patience 30,
AMP) and a batch of 8.
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data import OpenFWI256Dataset  # noqa: E402
from herf.diversity import diag  # noqa: E402
from herf.fusion import FusionUNet, GateUNet, build_fusion_input  # noqa: E402
from herf.hull import Acc  # noqa: E402
from herf.stats import inline_bootstrap_ci  # noqa: E402
from field_models import FIELD_EXPERTS, build_field_model, split_output  # noqa: E402

FIVE = ("inversionnet256", "aba256", "tdmf256", "ddnet70_256", "futefwi256")
THREE = ("inversionnet256", "aba256", "tdmf256")
METHODS = {  # name: (input experts, network)
    "herf5": (FIVE, "residual"),
    "herf3": (THREE, "residual"),
    "sec": (("aba256",) * 3, "residual"),  # single-expert correction: the best expert repeated
    "gate5": (FIVE, "gate"),
}
SEEDS = (20260922, 20260923, 20260924)
SPLITS = ((2, "fusion_train"), (3, "fusion_val"), (4, "test"))
PAIRS = (("herf5", "sec"), ("herf5", "gate5"), ("gate5", "sec"), ("herf5", "herf3"), ("herf3", "sec"), ("herf5", "aba256"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def metrics(p, y):
    p, y = p.astype(np.float64), y.astype(np.float64)
    e = p - y
    mse = np.square(e).mean()
    gy, gx = np.gradient(y)
    py, px = np.gradient(p)
    g = np.hypot(gy, gx)
    k = int(np.ceil(y.size * .1))
    boundary = np.argpartition(g.ravel(), -k)[-k:]
    return dict(mae=float(np.abs(e).mean()), mse=float(mse),
                rmse=float(np.sqrt(mse)), psnr=float(-10 * np.log10(max(mse, 1e-30))),
                ssim=float(structural_similarity(y, p, data_range=1., gaussian_weights=True,
                                                 sigma=1.5, use_sample_covariance=False)),
                gradient_error=float((np.abs(py - gy).mean() + np.abs(px - gx).mean()) / 2),
                boundary_mae=float(np.abs(e).ravel()[boundary].mean()),
                shallow_mae=float(np.abs(e[:85]).mean()),
                middle_mae=float(np.abs(e[85:170]).mean()),
                deep_mae=float(np.abs(e[170:]).mean()))


# ------------------------------------------------------------------ export
@torch.inference_mode()
def stage_export(a):
    model = build_field_model(a.model)
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model = model.cuda().eval()
    model.requires_grad_(False)
    inline = np.load(Path(a.data_root) / "sample_inline.npy", allow_pickle=False)
    for split_id, split_name in SPLITS:
        ds = OpenFWI256Dataset(a.data_root, split_id=split_id, split_file=a.split_file)
        folder = a.work / "cache" / a.model / split_name
        folder.mkdir(parents=True, exist_ok=True)
        n = len(ds)
        pred = np.lib.format.open_memmap(folder / "prediction.npy", mode="w+", dtype="float32", shape=(n, 1, 256, 256))
        ref = np.lib.format.open_memmap(folder / "reference.npy", mode="w+", dtype="float32", shape=(n, 1, 256, 256))
        np.save(folder / "global_index.npy", ds.indices)
        np.save(folder / "inline.npy", inline[ds.indices])
        off = 0
        for batch in DataLoader(ds, batch_size=2, shuffle=False, num_workers=2):
            with torch.autocast("cuda"):
                v, _ = split_output(model(batch["seismic"].cuda()))
            b = v.shape[0]
            pred[off:off + b] = v.float().cpu().numpy()
            ref[off:off + b] = batch["vmodel"].numpy()
            off += b
        pred.flush(); ref.flush()
        del pred, ref
        print(f"{a.model} {split_name}: {n} samples", flush=True)


# ------------------------------------------------------------------ data
def load_split(work, split_name, experts):
    preds = [np.load(work / "cache" / e / split_name / "prediction.npy", mmap_mode="r") for e in experts]
    first = work / "cache" / experts[0] / split_name
    ref = np.load(first / "reference.npy", mmap_mode="r")
    ids, inline = np.load(first / "global_index.npy"), np.load(first / "inline.npy")
    for e in set(experts):
        if not np.array_equal(np.load(work / "cache" / e / split_name / "global_index.npy"), ids):
            raise RuntimeError(f"{e}: cached samples are not in the same order")
    return preds, ref, ids, inline


class Cache(Dataset):
    def __init__(self, work, split_name, experts, limit=0):
        self.pred, self.target, self.ids, self.inline = load_split(work, split_name, experts)
        self.n = min(limit, len(self.ids)) if limit else len(self.ids)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return (torch.from_numpy(np.concatenate([p[i] for p in self.pred]).astype(np.float32)),
                torch.from_numpy(np.array(self.target[i], dtype=np.float32, copy=True)))


def build_network(method):
    experts, kind = METHODS[method]
    k = len(experts)
    if kind == "gate":
        return GateUNet(k + 2, 32, k)
    return FusionUNet(k + 2, 32, residual=True, mean_channel=k)


# ------------------------------------------------------------------ fixed combinations
def stage_baselines(a):
    experts = FIVE if a.set == "five" else THREE
    K = len(experts)
    tr, va = Cache(a.work, "fusion_train", experts), Cache(a.work, "fusion_val", experts)
    gram, cross, pixels = np.zeros((K + 1, K + 1)), np.zeros(K + 1), 0
    for i in range(len(tr)):
        x = np.stack([p[i, 0].ravel() for p in tr.pred]).astype(np.float64)
        x = np.vstack([x, np.ones(x.shape[1])]); y = tr.target[i, 0].ravel().astype(np.float64)
        gram += x @ x.T; cross += x @ y; pixels += len(y)
    gram /= pixels; cross /= pixels
    res = minimize(lambda w: float(w @ gram[:K, :K] @ w - 2 * w @ cross[:K]), np.ones(K) / K,
                   jac=lambda w: 2 * gram[:K, :K] @ w - 2 * cross[:K], method="SLSQP", bounds=[(0, 1)] * K,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(K)}],
                   options={"maxiter": 1000, "ftol": 1e-12})
    if not (res.success and abs(res.x.sum() - 1) < 1e-7):
        raise RuntimeError("weighted-mean fit failed")
    coefs = {str(al): np.linalg.solve(gram + np.diag([al] * K + [0.]), cross) for al in (1e-6, 1e-4, 1e-2)}
    val_mae = {al: 0. for al in coefs}
    for i in range(len(va)):
        x = np.concatenate([p[i] for p in va.pred]).astype(np.float64); y = va.target[i, 0].astype(np.float64)
        for al, c in coefs.items():
            val_mae[al] += float(np.abs(np.clip(np.einsum("i,ihw->hw", c[:K], x) + c[K], 0, 1) - y).mean()) / len(va)
    sel = min(val_mae, key=val_mae.get)
    write_json(a.work / f"baselines_{a.set}.json", {
        "experts": list(experts), "weighted_coefficients": res.x.tolist(),
        "ridge_coefficients": {al: c.tolist() for al, c in coefs.items()}, "ridge_val_mae": val_mae,
        "ridge_selected_alpha": sel, "fit_split": "fusion_train", "selection_split": "fusion_val"})


# ------------------------------------------------------------------ training
@torch.inference_mode()
def val_eval(model, loader, dev):
    model.eval(); ab = sq = 0.; px = 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast("cuda"):
            raw = model(build_fusion_input(x * 2 - 1, "residual_mean_std"))
        e = (raw.float().clamp(-1, 1) + 1) * .5 - y
        ab += e.abs().double().sum().item(); sq += e.double().square().sum().item(); px += y.numel()
    return {"mae": ab / px, "mse": sq / px}


def stage_train(a):
    seed = a.seed
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = torch.device("cuda")
    experts = METHODS[a.method][0]
    out = a.work / a.method / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=a.smoke)
    limit = 16 if a.smoke else 0
    tr, va = Cache(a.work, "fusion_train", experts, limit), Cache(a.work, "fusion_val", experts, limit)
    model = build_network(a.method).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
    scaler = torch.amp.GradScaler("cuda")
    tl = DataLoader(tr, batch_size=8, shuffle=True, num_workers=2, pin_memory=True)
    vl = DataLoader(va, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
    cfg = {"method": a.method, "seed": seed, "experts": list(experts), "params": sum(p.numel() for p in model.parameters()),
           "batch": 8, "epochs_max": 200, "patience": 30, "lr": 1e-3, "loss": "L1 in [-1,1]", "amp": True}
    write_json(out / "config.json", cfg)
    best, stale, hist = float("inf"), 0, []
    for ep in range(1, (1 if a.smoke else 200) + 1):
        t0 = time.monotonic(); model.train(); s = n = 0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = (model(build_fusion_input(x * 2 - 1, "residual_mean_std")) - (y * 2 - 1)).abs().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            s += loss.item() * len(x); n += len(x)
        sch.step()
        m = val_eval(model, vl, dev)
        hist.append({"epoch": ep, "train_l1": s / n, "val": m, "sec": time.monotonic() - t0})
        print(json.dumps(hist[-1]), flush=True)
        if m["mae"] < best:
            best, stale = m["mae"], 0
            torch.save({"epoch": ep, "best_val_mae": best, "model_state_dict": model.state_dict(), "config": cfg}, out / "best.pth")
        else:
            stale += 1
        write_json(out / "history.json", hist)
        if stale >= 30:
            break


def load_trained(work, method, seed):
    path = work / method / f"seed{seed}" / "best.pth"
    if not path.exists():
        return None
    m = build_network(method).cuda().eval()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    return m


def fused(model, x):
    inp = build_fusion_input(torch.from_numpy(np.ascontiguousarray(x)).float().cuda() * 2 - 1, "residual_mean_std")
    return np.clip(((model(inp).clamp(-1, 1) + 1) * .5).float().cpu().numpy()[:, 0], 0, 1)


# ------------------------------------------------------------------ test
@torch.inference_mode()
def stage_test(a):
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    preds, ref, ids, inline = load_split(a.work, "test", FIVE)
    n = len(ids)
    models = {}
    for method in METHODS:
        for s in SEEDS:
            m = load_trained(a.work, method, s)
            if m is not None:
                models[f"{method}_{s}"] = m
    combos = {}
    for name in ("five", "three"):
        p = a.work / f"baselines_{name}.json"
        if p.exists():
            combos[name] = json.loads(p.read_text())
    rows = []
    for st in range(0, n, 8):
        b = min(n, st + 8)
        x5 = np.concatenate([p[st:b] for p in preds], axis=1)
        x3 = x5[:, :3]
        P = {e: x5[:, i] for i, e in enumerate(FIVE)}
        for name, x in (("five", x5), ("three", x3)):
            P[f"mean_{name}"] = x.mean(1); P[f"median_{name}"] = np.median(x, 1)
            if name in combos:
                w = np.array(combos[name]["weighted_coefficients"])
                c = np.array(combos[name]["ridge_coefficients"][combos[name]["ridge_selected_alpha"]])
                P[f"weighted_{name}"] = np.einsum("i,bihw->bhw", w, x)
                P[f"linear_{name}"] = np.einsum("i,bihw->bhw", c[:-1], x) + c[-1]
        for k, m in models.items():
            experts = METHODS[k.rsplit("_", 1)[0]][0]
            x = np.concatenate([x5[:, [FIVE.index(e)]] for e in experts], axis=1)
            P[k] = fused(m, x)
        for j, i in enumerate(range(st, b)):
            for k, p in P.items():
                rows.append(dict(method=k, global_index=int(ids[i]), inline=int(inline[i]), **metrics(np.clip(p[j], 0, 1), ref[i, 0])))
    out = a.work / "test"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_sample.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    keys = [k for k in rows[0] if k not in ("method", "global_index", "inline")]
    lines = np.unique(inline)
    by = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    summary, per_inline, per_sample = {}, {}, {}
    for m, rs in by.items():
        li = np.array([r["inline"] for r in rs])
        summary[m] = {k: float(np.mean([r[k] for r in rs])) for k in keys}
        per_inline[m] = {k: np.array([np.array([r[k] for r in rs])[li == L].mean() for L in lines]) for k in keys}
        per_sample[m] = {k: np.array([r[k] for r in rs]) for k in keys}

    def family(name, k, table):  # seed mean for learned methods
        members = [f"{name}_{s}" for s in SEEDS if f"{name}_{s}" in table]
        return np.mean([table[m][k] for m in members], axis=0) if members else table[name][k]

    seed_means = {f: {k: float(np.mean(family(f, k, per_sample))) for k in keys}
                  for f in METHODS if any(f"{f}_{s}" in summary for s in SEEDS)}
    paired = {}
    for A, B in PAIRS:
        if not ((A in seed_means or A in summary) and (B in seed_means or B in summary)):
            continue
        paired[f"{A}_minus_{B}"] = {}
        for k in keys:
            d = family(A, k, per_inline) - family(B, k, per_inline)
            ds = family(A, k, per_sample) - family(B, k, per_sample)
            higher_is_better = k in ("ssim", "psnr")
            paired[f"{A}_minus_{B}"][k] = {
                "mean": float(ds.mean()), "relative_pct": float(100 * ds.mean() / family(B, k, per_sample).mean()),
                "inline_ci95": inline_bootstrap_ci(d), "A_better_inlines": int(((d > 0) if higher_is_better else (d < 0)).sum()),
                "inlines": len(lines), "A_better_samples": float(((ds > 0) if higher_is_better else (ds < 0)).mean())}
    write_json(out / "summary.json", {"samples": n, "inlines": len(lines), "metrics": summary,
                                      "seed_means": seed_means, "paired": paired,
                                      "note": "paired intervals resample whole test inlines (10000 draws, seed 20261117)"})
    print(json.dumps({"seed_means_mae": {k: v["mae"] for k, v in seed_means.items()},
                      "paired_mae": {k: v["mae"] for k, v in paired.items()}}, indent=2), flush=True)


# ------------------------------------------------------------------ analyses
def stage_diversity(a):
    preds, ref, _, _ = load_split(a.work, "fusion_val", FIVE)
    P = {n: np.asarray(p[:, 0], np.float32) for n, p in zip(FIVE, preds)}
    y = np.asarray(ref[:, 0], np.float32)
    res = {"five_experts": diag(P, y, list(FIVE)), "three_experts": diag(P, y, list(THREE))}
    write_json(a.work / "diversity_fusion_val.json", res)
    for k, v in res.items():
        print(k, round(v["mean_error_corr_pixel"], 3), round(v["mean_over_best"], 3), round(v["pixel_oracle_over_best"], 3))


@torch.inference_mode()
def stage_hull(a):
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    preds, ref, ids, _ = load_split(a.work, "test", FIVE)
    models = {f"{m}_{s}": load_trained(a.work, m, s) for m in ("herf5", "gate5") for s in SEEDS}
    acc = Acc(list(models))
    for i in range(0, len(ids), 8):
        x = np.concatenate([p[i:i + 8] for p in preds], axis=1)
        P = {k: fused(m, x).astype(np.float64) for k, m in models.items()}
        acc.add(x.astype(np.float64), np.asarray(ref[i:i + 8, 0], np.float64), P)
    res = acc.summary(1.0)
    write_json(a.work / "hull_test.json", res)
    print(json.dumps(res, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("export", "baselines", "train", "test", "diversity", "hull"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--data-root", help="export: field dataset")
    p.add_argument("--split-file", help="export: five-way split labels")
    p.add_argument("--model", choices=FIELD_EXPERTS, help="export")
    p.add_argument("--checkpoint", help="export: best_mae.pth of the expert")
    p.add_argument("--set", choices=("five", "three"), default="five", help="baselines")
    p.add_argument("--method", choices=tuple(METHODS), help="train")
    p.add_argument("--seed", type=int, default=SEEDS[0], help="train")
    p.add_argument("--smoke", action="store_true", help="train: 16 samples, 1 epoch")
    a = p.parse_args()
    {"export": stage_export, "baselines": stage_baselines, "train": stage_train, "test": stage_test,
     "diversity": stage_diversity, "hull": stage_hull}[a.stage](a)


if __name__ == "__main__":
    main()
