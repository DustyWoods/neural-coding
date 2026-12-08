"""Calibration-based binning and empirical single-neuron mutual information."""

import torch
from torch import Tensor


def _relu_responses(activations: Tensor) -> Tensor:
    if activations.ndim != 2 or activations.numel() == 0:
        raise ValueError("activations must be a nonempty (sample, neuron) tensor")
    if not torch.isfinite(activations).all() or (activations < 0).any():
        raise ValueError("activations must be finite and nonnegative")
    return activations.to(torch.float64)


def fit_response_bins(calibration: Tensor, bin_count: int = 12) -> tuple[Tensor, ...]:
    """Return sorted positive-response boundaries for each neuron column.

    Bin zero contains only zero responses. The effective count per neuron is
    two plus its number of interior boundaries, including the zero bin.
    """
    if bin_count < 2:
        raise ValueError("bin_count must include at least zero and positive bins")
    responses = _relu_responses(calibration)
    quantiles = torch.linspace(
        0, 1, bin_count, dtype=responses.dtype, device=responses.device
    )
    edges = []
    for column in responses.unbind(dim=1):
        positive = column[column > 0]
        if positive.numel() == 0:
            edges.append(positive)
            continue
        # Treat the two outer bins as open-ended and collapse repeated edges.
        edges.append(torch.quantile(positive, quantiles).unique(sorted=True)[1:-1])
    return tuple(edges)


def binned_mutual_information(
    activations: Tensor, labels: Tensor, edges: tuple[Tensor, ...]
) -> Tensor:
    """Estimate one empirical I(class; binned response) in bits per neuron."""
    responses = _relu_responses(activations)
    if labels.shape != responses.shape[:1] or len(edges) != responses.shape[1]:
        raise ValueError("expected one label per row and one boundary tensor per column")
    if not torch.isfinite(labels).all():
        raise ValueError("labels must be finite")
    classes, class_indices = labels.to(responses.device).unique(return_inverse=True)

    estimates = []
    for column, boundaries in zip(responses.unbind(dim=1), edges, strict=True):
        boundaries = boundaries.to(responses)
        count = boundaries.numel() + 2
        response_bins = torch.bucketize(column.contiguous(), boundaries) + 1
        response_bins[column == 0] = 0
        joint_counts = torch.bincount(
            class_indices * count + response_bins, minlength=classes.numel() * count
        ).reshape(classes.numel(), count)
        joint = joint_counts.to(responses.dtype) / len(labels)
        independent = joint.sum(dim=1, keepdim=True) * joint.sum(dim=0, keepdim=True)
        observed = joint > 0
        observed_joint = joint[observed]
        log_ratio = (observed_joint / independent[observed]).log2()
        estimates.append((observed_joint * log_ratio).sum())
    return torch.stack(estimates)
