"""Class-conditional summaries of post-ReLU activations."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class EncodingStats:
    """Class-by-neuron moments and per-neuron preference and selectivity."""

    classes: Tensor
    means: Tensor
    variances: Tensor
    preferred_classes: Tensor
    silent: Tensor
    tied: Tensor
    selectivity: Tensor


def summarize_encoding(
    activations: Tensor, labels: Tensor, epsilon: float = 1e-8
) -> EncodingStats:
    """Summarize (sample, neuron) activations and one label per sample.

    Variances are population variances within each class. Preferred classes
    are defined only where both the silent and tied masks are false.
    """
    if activations.ndim != 2 or activations.numel() == 0:
        raise ValueError("activations must be a nonempty (sample, neuron) tensor")
    if labels.shape != activations.shape[:1]:
        raise ValueError("labels must contain one class per activation row")
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be positive and finite")

    responses = activations.to(torch.float64)
    labels = labels.to(responses.device)
    if not torch.isfinite(responses).all() or (responses < 0).any():
        raise ValueError("activations must be finite and nonnegative")
    if not torch.isfinite(labels).all():
        raise ValueError("labels must be finite")

    classes = labels.unique(sorted=True)
    by_class = [responses[labels == label] for label in classes]
    means = torch.stack([group.mean(dim=0) for group in by_class])
    variances = torch.stack([group.var(dim=0, correction=0) for group in by_class])
    max_means, winner_indices = means.max(dim=0)
    min_means = means.min(dim=0).values
    silent = (responses == 0).all(dim=0)
    tied = ((means == max_means).sum(dim=0) > 1) & ~silent
    selectivity = (max_means - min_means) / (max_means + min_means + epsilon)
    return EncodingStats(
        classes, means, variances, classes[winner_indices], silent, tied, selectivity
    )
