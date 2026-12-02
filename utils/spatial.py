import math

import numpy as np
import torch


def sigma_from_threshold_epsilon(threshold: float, epsilon: float) -> float:
    """Choose sigma so the weight at the spatial radius equals epsilon."""
    threshold, epsilon = float(threshold), float(epsilon)
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must be between zero and one")
    return threshold / math.sqrt(2.0 * math.log(1.0 / epsilon))


def gaussian_distance_weight(distance, *, sigma: float):
    """Compute exp(-d²/(2σ²)); spatial eligibility is checked by the caller."""
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    is_tensor = torch.is_tensor(distance)
    if not is_tensor:
        distance = np.asarray(distance)
    exponent = -(distance * distance) / (2.0 * sigma ** 2)
    return torch.exp(exponent) if is_tensor else np.exp(exponent)
