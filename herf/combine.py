"""Fixed combinations fitted on fusion-train: simplex-constrained weighted mean and linear stacking."""
import numpy as np
import torch


def project_simplex(values):
    ordered = np.sort(values)[::-1]
    cumulative = np.cumsum(ordered) - 1.0
    indices = np.arange(1, len(values) + 1)
    valid = ordered - cumulative / indices > 0
    rho = np.nonzero(valid)[0][-1]
    threshold = cumulative[rho] / (rho + 1.0)
    return np.maximum(values - threshold, 0.0)


def fit_sufficient_statistics(loader, expert_count, device):
    gram = torch.zeros((expert_count, expert_count), dtype=torch.float64, device=device)
    rhs = torch.zeros(expert_count, dtype=torch.float64, device=device)
    sum_x = torch.zeros(expert_count, dtype=torch.float64, device=device)
    sum_y = torch.zeros((), dtype=torch.float64, device=device)
    sum_y2 = torch.zeros((), dtype=torch.float64, device=device)
    count = 0

    for predictions, target, _ in loader:
        predictions = predictions.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        rows = predictions.permute(0, 2, 3, 1).reshape(-1, expert_count).double()
        values = target.reshape(-1).double()
        gram += rows.T @ rows
        rhs += rows.T @ values
        sum_x += rows.sum(dim=0)
        sum_y += values.sum()
        sum_y2 += values.square().sum()
        count += values.numel()

    scale = float(count)
    return {
        "gram": (gram / scale).cpu().numpy(),
        "rhs": (rhs / scale).cpu().numpy(),
        "mean_x": (sum_x / scale).cpu().numpy(),
        "mean_y": float((sum_y / scale).cpu()),
        "mean_y2": float((sum_y2 / scale).cpu()),
        "pixels": count,
    }


def fit_weighted_mean(stats, tolerance=1e-14, max_iterations=100000):
    gram = stats["gram"]
    rhs = stats["rhs"]
    weights = np.full(rhs.shape, 1.0 / len(rhs), dtype=np.float64)
    lipschitz = 2.0 * max(float(np.linalg.eigvalsh(gram).max()), 1e-12)
    step = 1.0 / lipschitz
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        gradient = 2.0 * (gram @ weights - rhs)
        updated = project_simplex(weights - step * gradient)
        if np.linalg.norm(updated - weights) <= tolerance:
            weights = updated
            break
        weights = updated
    train_mse = float(weights @ gram @ weights - 2.0 * rhs @ weights + stats["mean_y2"])
    return weights, train_mse, iterations


def fit_linear_stacking(stats, ridge=1e-8):
    expert_count = len(stats["rhs"])
    system = np.empty((expert_count + 1, expert_count + 1), dtype=np.float64)
    system[:expert_count, :expert_count] = stats["gram"]
    system[:expert_count, expert_count] = stats["mean_x"]
    system[expert_count, :expert_count] = stats["mean_x"]
    system[expert_count, expert_count] = 1.0
    system[:expert_count, :expert_count] += np.eye(expert_count) * ridge
    target = np.concatenate([stats["rhs"], [stats["mean_y"]]])
    solution = np.linalg.solve(system, target)
    weights = solution[:expert_count]
    bias = float(solution[expert_count])
    train_mse = float(solution @ system @ solution - 2.0 * target @ solution + stats["mean_y2"])
    return weights, bias, train_mse
