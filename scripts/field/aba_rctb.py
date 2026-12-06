"""Boundary (RCTB) loss of ABA-FWI 2.0, re-implemented with device-agnostic and empty-edge guards."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def canny_edges(normalized_velocity):
    image = normalized_velocity.squeeze(0).numpy()
    image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    edges = cv2.Canny(image, 10, 15)
    return torch.from_numpy((edges > 0).astype(np.float32))[None]


def _dilate(edges):
    kernel = torch.ones((1, 1, 3, 3), dtype=edges.dtype, device=edges.device)
    return (F.conv2d(edges, kernel, padding=1) != 0).to(edges.dtype)


def rctb_loss(prediction, target, edges, reference_batch_size=20):
    prediction = prediction.float()
    target = target.float()
    edges = edges.float()
    if prediction.shape != target.shape or edges.shape != target.shape:
        raise ValueError("Prediction, target and edge shapes must match")
    if reference_batch_size <= 0:
        raise ValueError("Reference batch size must be positive")

    pred_dz = F.pad(prediction[:, :, 1:, :] - prediction[:, :, :-1, :], (0, 0, 1, 0))
    target_dz = F.pad(target[:, :, 1:, :] - target[:, :, :-1, :], (0, 0, 1, 0))
    pred_dx = F.pad(prediction[:, :, :, 1:] - prediction[:, :, :, :-1], (1, 0, 0, 0))
    target_dx = F.pad(target[:, :, :, 1:] - target[:, :, :, :-1], (1, 0, 0, 0))
    variation = torch.abs(pred_dz - target_dz) + torch.abs(pred_dx - target_dx)

    reflection = (target[:, :, 1:, :] - target[:, :, :-1, :]) / (
        target[:, :, 1:, :] + target[:, :, :-1, :]
    )
    reflection = F.pad(torch.nan_to_num(reflection, nan=0.0, posinf=0.0, neginf=0.0).abs(), (0, 0, 1, 0))
    edge_weight = _dilate(edges)
    reflection_max = F.max_pool2d(reflection, kernel_size=3, stride=1, padding=1)
    ideal = reflection_max * edge_weight
    reflection_weight = torch.where((ideal != 0) & (ideal < 0.05), 2.0, 1.0) * edge_weight
    return (variation * reflection_weight).sum() / (reference_batch_size * edge_weight.sum().clamp_min(1.0))
