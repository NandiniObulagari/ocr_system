import os
import sys
import argparse
import pandas as pd
import matplotlib.pyplot as plt

_SRC = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="cnn_model", choices=["cnn_model", "resnet_model"])
args, _ = parser.parse_known_args()

data = pd.read_csv(os.path.join(_SRC, f"{args.model}_training_history.csv"))

epochs = data["epoch"]

plt.figure()
plt.plot(epochs, data["train_accuracy"], label="Train Accuracy")
plt.plot(epochs, data["val_accuracy"], label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(f"Accuracy vs Epoch ({args.model})")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(_SRC, f"{args.model}_accuracy.png"), dpi=150)
plt.show()


plt.figure()
plt.plot(epochs, data["train_loss"], label="Train Loss")
if "val_loss" in data.columns:
    plt.plot(epochs, data["val_loss"], label="Val Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"Loss vs Epoch ({args.model})")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(_SRC, f"{args.model}_loss.png"), dpi=150)
plt.show()