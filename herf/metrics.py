"""Image metrics on normalized velocity models, accumulated over a data loader."""
import math

import torch
import torch.nn as nn


def ssim_uqi_batch(pred, target, data_range=2.0):
    dims = (1, 2, 3)
    pred_mean = pred.mean(dim=dims)
    target_mean = target.mean(dim=dims)
    pred_centered = pred - pred_mean[:, None, None, None]
    target_centered = target - target_mean[:, None, None, None]
    pred_var = (pred_centered * pred_centered).mean(dim=dims)
    target_var = (target_centered * target_centered).mean(dim=dims)
    cov = (pred_centered * target_centered).mean(dim=dims)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim = ((2 * pred_mean * target_mean + c1) * (2 * cov + c2)) / (
        (pred_mean.square() + target_mean.square() + c1) * (pred_var + target_var + c2)
    )
    uqi = (4 * cov * pred_mean * target_mean) / (
        (pred_var + target_var + 1e-12) * (pred_mean.square() + target_mean.square() + 1e-12)
    )
    return ssim, uqi


def grad_error_batch(pred, target):
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    pred_dz = pred[..., 1:, :] - pred[..., :-1, :]
    target_dz = target[..., 1:, :] - target[..., :-1, :]
    return (pred_dx - target_dx).abs().mean(dim=(1, 2, 3)) + (pred_dz - target_dz).abs().mean(dim=(1, 2, 3))


def boundary_error_batch(pred, target, quantile=0.9):
    dx = target[..., :, 1:] - target[..., :, :-1]
    dz = target[..., 1:, :] - target[..., :-1, :]
    grad = nn.functional.pad(dx.abs(), (0, 1, 0, 0)) + nn.functional.pad(dz.abs(), (0, 0, 0, 1))
    threshold = torch.quantile(grad.flatten(1), quantile, dim=1).view(-1, 1, 1, 1)
    mask = grad >= threshold
    err = (pred - target).abs()
    return (err * mask).sum(dim=(1, 2, 3)) / mask.sum(dim=(1, 2, 3)).clamp_min(1)


def norm_to_phys(pred_norm, target_phys):
    y_min = target_phys.amin(dim=(1, 2, 3), keepdim=True)
    y_max = target_phys.amax(dim=(1, 2, 3), keepdim=True)
    return ((pred_norm + 1.0) * 0.5) * (y_max - y_min).clamp_min(1e-6) + y_min


@torch.no_grad()
def evaluate_prediction(loader, device, predict_fn):
    sums = {
        "norm_abs": 0.0,
        "norm_sq": 0.0,
        "phys_abs": 0.0,
        "phys_sq": 0.0,
        "phys_target_sum": 0.0,
        "phys_target_sq_sum": 0.0,
        "ssim": 0.0,
        "uqi": 0.0,
        "grad": 0.0,
        "boundary": 0.0,
        "pixels": 0,
        "samples": 0,
    }
    for x, y_norm, y_phys in loader:
        x = x.to(device, non_blocking=True)
        y_norm = y_norm.to(device, non_blocking=True)
        y_phys = y_phys.to(device, non_blocking=True)
        pred = predict_fn(x).float().clamp(-1.0, 1.0)
        pred_phys = norm_to_phys(pred, y_phys)
        norm_err = pred - y_norm
        phys_err = pred_phys - y_phys
        ssim, uqi = ssim_uqi_batch(pred, y_norm)
        sums["norm_abs"] += float(norm_err.abs().sum().cpu())
        sums["norm_sq"] += float(norm_err.square().sum().cpu())
        sums["phys_abs"] += float(phys_err.abs().sum().cpu())
        sums["phys_sq"] += float(phys_err.square().sum().cpu())
        sums["phys_target_sum"] += float(y_phys.sum().cpu())
        sums["phys_target_sq_sum"] += float(y_phys.square().sum().cpu())
        sums["ssim"] += float(ssim.sum().cpu())
        sums["uqi"] += float(uqi.sum().cpu())
        sums["grad"] += float(grad_error_batch(pred, y_norm).sum().cpu())
        sums["boundary"] += float(boundary_error_batch(pred, y_norm).sum().cpu())
        sums["pixels"] += int(y_norm.numel())
        sums["samples"] += int(y_norm.shape[0])
    pixels = max(sums["pixels"], 1)
    samples = max(sums["samples"], 1)
    norm_mse = sums["norm_sq"] / pixels
    phys_mse = sums["phys_sq"] / pixels
    target_mean = sums["phys_target_sum"] / pixels
    target_sst = sums["phys_target_sq_sum"] - pixels * target_mean * target_mean
    return {
        "samples": sums["samples"],
        "mae_norm": sums["norm_abs"] / pixels,
        "mse_norm": norm_mse,
        "rmse_norm": math.sqrt(norm_mse),
        "ssim_norm": sums["ssim"] / samples,
        "uqi_norm": sums["uqi"] / samples,
        "gradient_error_norm": sums["grad"] / samples,
        "boundary_error_norm": sums["boundary"] / samples,
        "psnr_norm_db": 20.0 * math.log10(2.0) - 10.0 * math.log10(max(norm_mse, 1e-12)),
        "mae_phys_mps": sums["phys_abs"] / pixels,
        "mse_phys_mps2": phys_mse,
        "rmse_phys_mps": math.sqrt(phys_mse),
        "r2_phys": 1.0 - sums["phys_sq"] / max(target_sst, 1e-12),
    }
