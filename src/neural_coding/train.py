"""Train the shared MNIST MLP and export aligned experiment inputs."""

import argparse
import hashlib
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision.datasets import MNIST


class MNISTMLP(nn.Module):
    """Classify flattened MNIST images with two ReLU hidden layers."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU()
        )
        self.output = nn.Linear(128, 10)

    def forward(self, images: Tensor) -> Tensor:
        """Return logits with shape (batch, 10)."""
        return self.output(self.hidden(images))


def stratified_split(labels: Tensor, seed: int) -> tuple[Tensor, Tensor]:
    """Return sorted indices for training and a stratified 10% calibration set."""
    generator = torch.Generator().manual_seed(seed)
    by_class = [torch.where(labels == label)[0] for label in labels.unique()]
    quotas = [len(indices) // 10 for indices in by_class]
    # Assign leftover places by fractional quota to retain the overall split size.
    leftover = round(len(labels) / 10) - sum(quotas)
    remainder_order = sorted(
        range(len(quotas)), key=lambda i: len(by_class[i]) % 10, reverse=True
    )
    for i in remainder_order[:leftover]:
        quotas[i] += 1

    training, calibration = [], []
    for indices, cutoff in zip(by_class, quotas, strict=True):
        shuffled = indices[torch.randperm(len(indices), generator=generator)]
        calibration.append(shuffled[:cutoff])
        training.append(shuffled[cutoff:])
    return torch.cat(training).sort().values, torch.cat(calibration).sort().values


def _load_mnist(root: Path, train: bool) -> TensorDataset:
    dataset = MNIST(root, train=train, download=True)
    images = dataset.data.flatten(1).to(torch.float32).div_(255)
    return TensorDataset(images, dataset.targets)


@torch.no_grad()
def _extract(
    model: MNISTMLP,
    dataset: TensorDataset,
    indices: Tensor,
    source: str,
    batch_size: int,
) -> dict[str, str | Tensor]:
    model.eval()
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=batch_size)
    activations, logits, labels = [], [], []
    for images, targets in loader:
        responses = model.hidden(images)
        activations.append(responses)
        logits.append(model.output(responses))
        labels.append(targets)
    return {
        "source": source,
        "indices": indices,
        "labels": torch.cat(labels),
        "activations": torch.cat(activations),
        "logits": torch.cat(logits),
    }


def main() -> None:
    """Fit the MLP on the training split and write one PyTorch artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/mnist_mlp.pt"))
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--training-seed", type=int, default=43)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if not 0 < args.learning_rate < float("inf"):
        parser.error("learning rate must be positive and finite")

    official_train = _load_mnist(args.data_root, train=True)
    training, calibration = stratified_split(official_train.tensors[1], args.split_seed)
    torch.manual_seed(args.training_seed)
    model = MNISTMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loader = DataLoader(
        Subset(official_train, training.tolist()),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.training_seed),
    )

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for images, labels in loader:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        print(f"Epoch {epoch + 1}/{args.epochs}: loss={total_loss / len(training):.4f}")

    official_test = _load_mnist(args.data_root, train=False)
    test = torch.arange(len(official_test))
    state_dict = model.state_dict()
    checkpoint = io.BytesIO()
    torch.save(state_dict, checkpoint)
    artifact = {
        "checkpoint_id": hashlib.sha256(checkpoint.getbuffer()).hexdigest(),
        "model_state_dict": state_dict,
        "config": {
            "split_seed": args.split_seed,
            "training_seed": args.training_seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "optimizer": "Adam",
            "calibration_fraction": 0.1,
            "preprocessing": "flatten 28x28, cast to float32, divide by 255",
        },
        "splits": {
            "train": _extract(
                model, official_train, training, "train", args.batch_size
            ),
            "calibration": _extract(
                model, official_train, calibration, "train", args.batch_size
            ),
            "test": _extract(model, official_test, test, "test", args.batch_size),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        torch.save(artifact, temporary_path)
        os.replace(temporary_path, args.output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {args.output} (checkpoint {artifact['checkpoint_id']})")


if __name__ == "__main__":
    main()
