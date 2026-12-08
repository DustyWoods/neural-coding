"""Conditionally independent Gaussian decoding of hidden-layer activations."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class GaussianDecoder:
    """Class labels and fitted Gaussian parameters in (class, neuron) order."""

    classes: Tensor
    means: Tensor
    variances: Tensor

    @classmethod
    def fit(
        cls, activations: Tensor, labels: Tensor, variance_floor: float = 1e-6
    ) -> "GaussianDecoder":
        """Fit class-wise population variances and means on calibration rows."""
        if not math.isfinite(variance_floor) or variance_floor <= 0:
            raise ValueError("variance_floor must be positive and finite")
        if activations.ndim != 2 or activations.numel() == 0:
            raise ValueError("activations must be a nonempty (sample, neuron) tensor")
        if labels.shape != activations.shape[:1]:
            raise ValueError("labels must contain one class per activation row")

        responses = activations.to(torch.float64)
        classes = labels.unique(sorted=True).to(responses.device)
        labels = labels.to(responses.device)
        if not torch.isfinite(responses).all() or not torch.isfinite(labels).all():
            raise ValueError("activations and labels must be finite")

        means, variances = [], []
        for label in classes:
            variance, mean = torch.var_mean(
                responses[labels == label], dim=0, correction=0
            )
            means.append(mean)
            variances.append(variance)
        return cls(
            classes, torch.stack(means), torch.stack(variances).clamp_min(variance_floor)
        )

    def log_likelihood_terms(self, activations: Tensor) -> Tensor:
        """Return natural log densities in (sample, class, neuron) order."""
        if activations.ndim != 2 or activations.shape[1] != self.means.shape[1]:
            raise ValueError("activations must have the fitted number of neuron columns")
        responses = activations.to(self.means)
        if not torch.isfinite(responses).all():
            raise ValueError("activations must be finite")
        squared_errors = (responses[:, None, :] - self.means).square()
        return -0.5 * (
            math.log(2 * math.pi) + self.variances.log() + squared_errors / self.variances
        )

    def predict(self, activations: Tensor) -> Tensor:
        """Return one maximum-likelihood class label per activation row."""
        scores = self.log_likelihood_terms(activations).sum(dim=-1)
        return self.classes[scores.argmax(dim=1)]
