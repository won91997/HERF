#!/usr/bin/env python3
"""Pixel-wise gating baseline on CurveFaultB, capacity-matched to HERF.

Same U-Net trunk, input and training settings as HERF; the last layer predicts one logit per
expert, a softmax over experts gives pixel-wise weights, and the output is the weighted sum of
the expert predictions (zero-initialised last layer = equal weights at the start).
Trained on fusion-train, selected on fusion-val, then evaluated on CurveFaultB test and FlatFaultB.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from herf.fusion import FusionPredictionDataset, GateUNet, build_fusion_input  # noqa: E402
from herf.metrics import evaluate_prediction  # noqa: E402

EXPERTS = ["inversionnet", "aba_fwi", "ddnet70", "futefwi_adapted", "tdmf_fwi"]
HERF_SETTINGS = {"epochs": 200, "batch_size": 128, "num_workers": 4, "lr": 1e-3, "base_channels": 32,
                 "early_stop_patience": 30}


@torch.no_grad()
def save_predictions(loader, model, device, path, n):
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n, 1, 70, 70))
    i = 0
    for x, _, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=True):
            p = model(build_fusion_input(x, "residual_mean_std")).float().clamp(-1, 1)
        out[i:i + len(p)] = p.cpu().numpy().astype(np.float16); i += len(p)
    del out
    assert i == n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cf-root", required=True, help="CurveFaultB prediction cache")
    ap.add_argument("--ff-root", required=True, help="FlatFaultB prediction cache")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = dict(HERF_SETTINGS)
    epochs = 1 if a.smoke else cfg["epochs"]
    np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = torch.device("cuda")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "config.json").write_text(json.dumps({"settings": cfg, "epochs": epochs, "seed": a.seed, "smoke": a.smoke}, indent=2))

    tr = FusionPredictionDataset(a.cf_root, "fusion_train", EXPERTS)
    va = FusionPredictionDataset(a.cf_root, "fusion_val", EXPERTS)
    tl = DataLoader(tr, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], pin_memory=True)
    vl = DataLoader(va, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"], pin_memory=True)
    model = GateUNet(len(EXPERTS) + 2, cfg["base_channels"], len(EXPERTS)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    crit = nn.L1Loss()
    fwd = lambda x: model(build_fusion_input(x, "residual_mean_std"))
    best, stall, hist, t0 = math.inf, 0, [], time.time()
    for ep in range(1, epochs + 1):
        model.train(); s = n = 0
        for x, y, _ in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=True):
                loss = crit(fwd(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            s += float(loss.detach()); n += 1
        sch.step(); model.eval()
        m = evaluate_prediction(vl, dev, fwd)
        hist.append({"epoch": ep, "train_loss": s / n, "val_mae_norm": m["mae_norm"]}); print(json.dumps(hist[-1]), flush=True)
        if m["mae_norm"] < best:
            best, stall = m["mae_norm"], 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "best_val_mae_norm": best, "experts": EXPERTS},
                       a.out / "best_val_mae.pth")
        else:
            stall += 1
        if cfg["early_stop_patience"] > 0 and stall >= cfg["early_stop_patience"]:
            break
    (a.out / "train_history.json").write_text(json.dumps(hist, indent=2))
    ck = torch.load(a.out / "best_val_mae.pth", map_location=dev)
    model.load_state_dict(ck["model_state_dict"]); model.eval()
    res = {"best_epoch": ck["epoch"], "best_val_mae_norm": ck["best_val_mae_norm"], "fusion_val": evaluate_prediction(vl, dev, fwd),
           "params": sum(p.numel() for p in model.parameters()), "elapsed_sec": time.time() - t0}
    if not a.smoke:  # test sets are evaluated once, after selection on fusion-val
        for tag, root, split in (("cf_test", a.cf_root, "test"), ("ff_external", a.ff_root, "external_test")):
            ds = FusionPredictionDataset(root, split, EXPERTS)
            dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"], pin_memory=True)
            res[tag] = evaluate_prediction(dl, dev, fwd)
            save_predictions(dl, model, dev, a.out / f"{tag}_pred.npy", len(ds))
    (a.out / "final_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: (v if not isinstance(v, dict) else v.get("mae_norm")) for k, v in res.items()}, indent=2))


if __name__ == "__main__":
    main()
