"""
End-to-end training + evaluation for the EMNIST OCR character classifier.

Trains BOTH the custom CNN and the ResNet18 transfer model with
augmentation, cosine LR schedule and label smoothing. Saves best
checkpoints, training history and a per-class evaluation report.

Usage (from project root or src/):
    python src/run_experiment.py
or:
    python src/run_experiment.py --models cnn
    python src/run_experiment.py --models cnn resnet --epochs 20
"""

import argparse
import sys

# Make stdout/stderr UTF-8 safe on Windows so unicode glyphs in logs
# don't crash the run on cp1252 consoles.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from torch.utils.data import DataLoader

from loading_data import load_raw_datasets
from models.cnn_model import CNNModel
from models.resnet_model import ResNetModel
from train import train_model, make_loaders
from evaluate import evaluate_model


MODEL_REGISTRY = {
    "cnn": ("cnn_model", CNNModel),
    "resnet": ("resnet_model", ResNetModel),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["cnn", "resnet"],
                        choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    train_ds, val_ds, test_ds = load_raw_datasets()

    train_loader, val_loader = make_loaders(
        train_ds, val_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             num_workers=args.num_workers, pin_memory=True)

    for key in args.models:
        name, ModelCls = MODEL_REGISTRY[key]

        print(f"\n{'='*60}\n  TRAINING {name}\n{'='*60}")
        model = ModelCls()
        train_model(
            model, train_loader, val_loader,
            model_name=name, epochs=args.epochs, lr=args.lr,
        )

        print(f"\n{'-'*60}\n  EVALUATING {name}\n{'-'*60}")
        # Always evaluate the best checkpoint, not the last-epoch weights
        evaluate_model(ModelCls(), test_loader, model_name=name)


if __name__ == "__main__":
    main()