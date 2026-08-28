import os
import sys
import torch

_THIS = os.path.dirname(os.path.abspath(__file__))
if _THIS not in sys.path:
    sys.path.insert(0, _THIS)

from loading_data import load_datasets
from models.cnn_model import CNNModel


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------- LOAD DATASET --------
train_loader, val_loader, test_loader = load_datasets()


# -------- LOAD MODEL --------
model = CNNModel()
model.load_state_dict(torch.load(os.path.join(_THIS, "cnn_model.pth"), map_location=device))
model.to(device)
model.eval()


# -------- LOAD MAPPING --------
def load_mapping(path):

    mapping = {}

    with open(path, "r") as f:
        for line in f:
            idx, ascii_code = line.strip().split()
            mapping[int(idx)] = chr(int(ascii_code))

    return mapping


idx_to_char = load_mapping(os.path.join(_THIS, "data", "emnist-balanced-mapping.txt"))


# -------- TEST 10 SAMPLES --------
correct = 0

for images, labels in test_loader:

    images = images.to(device)

    outputs = model(images)

    _, preds = torch.max(outputs, 1)

    for i in range(10):

        true_label = labels[i].item()
        pred_label = preds[i].item()

        true_char = idx_to_char[true_label]
        pred_char = idx_to_char[pred_label]

        print(f"TRUE: {true_char} | PRED: {pred_char}")

        if true_label == pred_label:
            correct += 1

    break