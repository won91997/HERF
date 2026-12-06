#!/usr/bin/env python3
"""Stage 3: train a fusion network on cached expert predictions (fusion-train), select on fusion-val.

The same script trains every learned combination of the paper; only --experts and --fusion-mode change:
  HERF                         --experts inversionnet aba_fwi ddnet70 futefwi_adapted tdmf_fwi
  single-expert correction     --experts tdmf_fwi tdmf_fwi tdmf_fwi tdmf_fwi tdmf_fwi
  homogeneous ensembles        --experts tdmf_m0 ... tdmf_m4 (or ... tdmf_m8)
  ablations                    --fusion-mode direct | direct_mean_std, or a subset of experts
The defaults are the paper's settings; the seeds are 20260922, 20260923 and 20260924.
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
from herf.fusion import FusionPredictionDataset, FusionUNet, build_fusion_input  # noqa: E402
from herf.metrics import evaluate_prediction  # noqa: E402

EXPERTS = ["inversionnet", "aba_fwi", "ddnet70", "futefwi_adapted", "tdmf_fwi"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--experts", nargs="+", default=EXPERTS)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument(
        "--fusion-mode",
        choices=["direct", "direct_mean_std", "residual_mean_std"],
        default="residual_mean_std",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--seed", type=int, default=20260922)
    parser.add_argument("--early-stop-patience", type=int, default=30)
    parser.add_argument("--skip-test", action="store_true", help="do not read the test split (the paper evaluates it later)")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_set = FusionPredictionDataset(args.pred_root, "fusion_train", args.experts)
    val_set = FusionPredictionDataset(args.pred_root, "fusion_val", args.experts)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_set = None
    test_loader = None
    if not args.skip_test:
        test_set = FusionPredictionDataset(args.pred_root, "test", args.experts)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    use_stats = args.fusion_mode != "direct"
    residual = args.fusion_mode == "residual_mean_std"
    input_channels = len(args.experts) + (2 if use_stats else 0)
    model = FusionUNet(
        input_channels,
        args.base_channels,
        residual=residual,
        mean_channel=len(args.experts) if residual else None,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    criterion = nn.L1Loss()

    print(json.dumps({
        "experts": args.experts,
        "train_samples": len(train_set),
        "val_samples": len(val_set),
        "test_samples": len(test_set) if test_set is not None else 0,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "early_stop_patience": args.early_stop_patience,
        "skip_test": args.skip_test,
        "fusion_mode": args.fusion_mode,
        "input_channels": input_channels,
    }, indent=2), flush=True)

    baseline = {}
    baseline_loaders = [("fusion_val", val_loader)]
    if test_loader is not None:
        baseline_loaders.append(("test", test_loader))
    for split_name, loader in baseline_loaders:
        baseline[f"{split_name}_mean"] = evaluate_prediction(loader, device, lambda x: x.mean(dim=1, keepdim=True))
        baseline[f"{split_name}_median"] = evaluate_prediction(loader, device, lambda x: x.median(dim=1, keepdim=True).values)
    (out_dir / "baseline_metrics.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    print(json.dumps({"baseline": baseline}, indent=2), flush=True)

    history = []
    best_val_mae = math.inf
    epochs_without_improvement = 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss_sum = 0.0
        train_batches = 0
        for x, y_norm, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y_norm = y_norm.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                pred = model(build_fusion_input(x, args.fusion_mode))
                loss = criterion(pred, y_norm)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.detach().cpu())
            train_batches += 1
        scheduler.step()

        model.eval()
        val_metrics = evaluate_prediction(
            val_loader,
            device,
            lambda x: model(build_fusion_input(x, args.fusion_mode)),
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(train_batches, 1),
            "val_mae_norm": val_metrics["mae_norm"],
            "val_mse_norm": val_metrics["mse_norm"],
            "val_ssim_norm": val_metrics["ssim_norm"],
            "val_psnr_norm_db": val_metrics["psnr_norm_db"],
            "epoch_elapsed_sec": time.time() - epoch_start,
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(row)
        print(json.dumps(row), flush=True)

        is_best = row["val_mae_norm"] < best_val_mae
        if is_best:
            best_val_mae = row["val_mae_norm"]
            epochs_without_improvement = 0
            checkpoint = {
                "model": "FusionUNet",
                "experts": args.experts,
                "fusion_mode": args.fusion_mode,
                "epoch": epoch,
                "best_val_mae_norm": best_val_mae,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "args": vars(args),
                "elapsed_sec": time.time() - start,
            }
            torch.save(checkpoint, out_dir / "best_val_mae.pth")
        else:
            epochs_without_improvement += 1
        torch.save(
            {
                "model": "FusionUNet",
                "experts": args.experts,
                "fusion_mode": args.fusion_mode,
                "epoch": epoch,
                "best_val_mae_norm": best_val_mae,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "args": vars(args),
                "elapsed_sec": time.time() - start,
            },
            out_dir / "last.pth",
        )
        if epoch % 10 == 0:
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "history": history}, out_dir / f"epoch_{epoch:03d}.pth")
        (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if args.early_stop_patience > 0 and epochs_without_improvement >= args.early_stop_patience:
            print(json.dumps({
                "early_stop": True,
                "epoch": epoch,
                "best_val_mae_norm": best_val_mae,
                "patience": args.early_stop_patience,
            }), flush=True)
            break

    best = torch.load(out_dir / "best_val_mae.pth", map_location=device)
    model.load_state_dict(best["model_state_dict"])
    model.eval()
    final = {
        "best_epoch": best["epoch"],
        "best_val_mae_norm": best["best_val_mae_norm"],
        "fusion_mode": args.fusion_mode,
        "fusion_val": evaluate_prediction(
            val_loader,
            device,
            lambda x: model(build_fusion_input(x, args.fusion_mode)),
        ),
        "baseline": baseline,
        "elapsed_sec": time.time() - start,
    }
    if test_loader is not None:
        final["test"] = evaluate_prediction(
            test_loader,
            device,
            lambda x: model(build_fusion_input(x, args.fusion_mode)),
        )
    (out_dir / "final_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "out_dir": str(out_dir), "final": final}, indent=2), flush=True)


if __name__ == "__main__":
    main()
