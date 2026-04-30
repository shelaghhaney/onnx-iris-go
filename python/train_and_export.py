"""
train_and_export.py
-------------------
Trains a multi-layer perceptron (MLP) on the Iris dataset using PyTorch,
measures prediction latency on a large synthetic test set, and exports
the trained model to ONNX format for cross-language inference in Go.

Usage:
    python train_and_export.py [--epochs N] [--test-size N] [--output PATH]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

class IrisMLP(nn.Module):
    """Three-class MLP for the Iris classification task.

    Architecture:
        Input (4) -> Hidden (32) -> ReLU -> Hidden (16) -> ReLU -> Output (3)
    """

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_and_scale_iris():
    """Load Iris, split into train/validation, and z-score scale features."""
    iris = load_iris()
    X, y = iris.data.astype(np.float32), iris.target

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    return (
        torch.from_numpy(X_train), torch.tensor(y_train, dtype=torch.long),
        torch.from_numpy(X_val),   torch.tensor(y_val,   dtype=torch.long),
        scaler,
    )


def build_large_test_set(scaler: StandardScaler, n_samples: int) -> torch.Tensor:
    """Generate a large synthetic test set by adding Gaussian noise to Iris samples.

    This gives us enough samples for a statistically meaningful timing benchmark
    without relying on a larger external dataset.
    """
    iris = load_iris()
    rng = np.random.default_rng(seed=0)
    indices = rng.integers(0, len(iris.data), size=n_samples)
    X_large = iris.data[indices].astype(np.float32)
    X_large += rng.normal(0, 0.1, X_large.shape).astype(np.float32)
    X_scaled = scaler.transform(X_large).astype(np.float32)
    return torch.from_numpy(X_scaled)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(model: IrisMLP, X_train, y_train, epochs: int, lr: float = 1e-3):
    """Train the model with cross-entropy loss and Adam optimiser."""
    criterion = nn.CrossEntropyLoss()
    optimiser = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        optimiser.zero_grad()
        logits = model(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimiser.step()

        if epoch % max(1, epochs // 5) == 0:
            model.eval()
            with torch.no_grad():
                preds = model(X_train).argmax(dim=1)
                acc = (preds == y_train).float().mean().item()
            print(f"  Epoch {epoch:4d}/{epochs}  loss={loss.item():.4f}  train_acc={acc:.3f}")

    return model


# ---------------------------------------------------------------------------
# Evaluation + timing
# ---------------------------------------------------------------------------

def evaluate_and_time(model: IrisMLP, X_test: torch.Tensor, label: str):
    """Run inference on X_test, return predictions and wall-clock duration."""
    model.eval()
    with torch.no_grad():
        start = time.perf_counter()
        logits = model(X_test)
        preds = logits.argmax(dim=1).numpy()
        elapsed = time.perf_counter() - start

    throughput = len(X_test) / elapsed
    print(f"\n[{label}] {len(X_test):,} samples in {elapsed*1000:.2f} ms "
          f"({throughput:,.0f} samples/s)")
    return preds, elapsed


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------

def export_to_onnx(model: IrisMLP, output_path: Path):
    """Export the trained model to ONNX opset 17."""
    dummy_input = torch.zeros(1, 4)
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=17,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch_size"}, "logits": {0: "batch_size"}},
        verbose=False,
    )
    print(f"\nONNX model written to: {output_path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train Iris MLP and export to ONNX")
    parser.add_argument("--epochs",    type=int,  default=500,
                        help="Training epochs (default: 500)")
    parser.add_argument("--test-size", type=int,  default=100_000,
                        help="Synthetic test-set size for timing (default: 100000)")
    parser.add_argument("--output",    type=str,  default="../data/iris_mlp.onnx",
                        help="Output path for the ONNX file")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Load and preprocess data ===")
    X_train, y_train, X_val, y_val, scaler = load_and_scale_iris()
    print(f"  Train: {len(X_train)} samples  |  Val: {len(X_val)} samples")

    print("\n=== Step 2: Train the model ===")
    model = IrisMLP()
    model = train(model, X_train, y_train, epochs=args.epochs)

    print("\n=== Step 3: Validate on held-out set ===")
    model.eval()
    with torch.no_grad():
        val_preds = model(X_val).argmax(dim=1)
        val_acc = (val_preds == y_val).float().mean().item()
    print(f"  Validation accuracy: {val_acc:.3f}")

    print("\n=== Step 4: Build large test set and time Python inference ===")
    X_large = build_large_test_set(scaler, n_samples=args.test_size)
    python_preds, python_time = evaluate_and_time(model, X_large, "PyTorch")

    print("\n=== Step 5: Export to ONNX ===")
    export_to_onnx(model, output_path)

    # Save predictions and timing so the Go program can verify correctness
    results = {
        "python_time_seconds": python_time,
        "n_samples":           args.test_size,
        "predictions":         python_preds.tolist(),
        "validation_accuracy": val_acc,
    }
    results_path = output_path.parent / "python_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Python results saved to: {results_path}")

    # Also save the scaled test features for Go to load
    features_path = output_path.parent / "test_features.npy"
    np.save(features_path, X_large.numpy())
    print(f"Test features saved to: {features_path}")

    print("\n=== Done ===")
    print(f"  Python inference time : {python_time*1000:.2f} ms for {args.test_size:,} samples")


if __name__ == "__main__":
    main()
