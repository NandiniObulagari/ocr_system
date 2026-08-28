"""
Single-character and multi-character (word / sentence) prediction
using the locally trained EMNIST classifier.

Key fixes vs. the previous version:
  * Removes the duplicate `fix_rotation` call. The training
    tensors in `data/processed/*.pt` were ALREADY rotated/flipped
    to human-readable orientation by `preprocess.py`, so applying
    the rotation again on a real input image produced a mis-oriented
    canvas and bad predictions.
  * Auto-detects light vs. dark background (no longer assumes
    black-on-white).
  * Centers the character on a square canvas with padding (matches
    the EMNIST style the model was trained on).
  * Supports both the custom `CNNModel` and `ResNetModel`.
  * Adds a contour-based multi-character mode for words/sentences.

Run:
    python src/predict.py
"""

import argparse
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# Allow running from project root or from inside src/
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from models.cnn_model import CNNModel  # noqa: E402
from models.resnet_model import ResNetModel  # noqa: E402


# --------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_REGISTRY = {
    "cnn": ("cnn_model.pth", CNNModel),
    "resnet": ("resnet_model.pth", ResNetModel),
}

MAPPING_PATH = os.path.join(THIS_DIR, "data", "emnist-balanced-mapping.txt")


# --------------------------------------------------------------------
# MAPPING
# --------------------------------------------------------------------
def load_mapping(path=MAPPING_PATH):
    mapping = {}
    with open(path, "r") as f:
        for line in f:
            idx, ascii_code = line.strip().split()
            mapping[int(idx)] = chr(int(ascii_code))
    return mapping


# --------------------------------------------------------------------
# MODEL LOADING
# --------------------------------------------------------------------
def load_model(arch="cnn"):
    if arch not in MODEL_REGISTRY:
        raise ValueError(f"Unknown arch '{arch}'. Choose from {list(MODEL_REGISTRY)}")

    fname, ModelCls = MODEL_REGISTRY[arch]
    # Try common locations
    candidates = [
        os.path.join(THIS_DIR, fname),
        os.path.join(os.path.dirname(THIS_DIR), fname),
        os.path.join(os.path.dirname(THIS_DIR), "models", fname),
    ]
    weights_path = next((p for p in candidates if os.path.exists(p)), None)
    if weights_path is None:
        raise FileNotFoundError(
            f"Could not find {fname}. Train first with `python src/run_experiment.py`."
        )

    model = ModelCls()
    state = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model, weights_path


# --------------------------------------------------------------------
# PREPROCESSING
# --------------------------------------------------------------------
def _to_emnist_canvas(binary_char):
    """Center a binary (white-on-black) char crop on a 28x28 canvas
    with padding, matching the EMNIST training distribution."""
    coords = cv2.findNonZero(binary_char)
    if coords is None:
        # Empty crop - return blank
        return np.zeros((28, 28), dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(coords)
    char = binary_char[y:y + h, x:x + w]

    # Resize so the longest side is 20 px (EMNIST has ~4 px padding)
    if h > w:
        new_h = 20
        new_w = max(1, int(round(w * 20 / h)))
    else:
        new_w = 20
        new_h = max(1, int(round(h * 20 / w)))

    char = cv2.resize(char, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = char

    # Shift so the center of mass sits in the middle of the canvas
    M = cv2.moments(canvas)
    if M["m00"] > 0:
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        shift_x = int(round(14 - cx))
        shift_y = int(round(14 - cy))
        T = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas = cv2.warpAffine(canvas, T, (28, 28),
                                borderValue=0)
    return canvas


def _binarize(gray):
    """Return a white-on-black binary image regardless of source polarity."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, otsu = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    # If background is white (most pixels are 255), invert so chars are white
    if otsu.mean() > 127:
        otsu = 255 - otsu
    return otsu


def preprocess_single(image_path):
    """Read one image, return a (1,1,28,28) float tensor in [0,1]."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(image_path)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"OpenCV could not read: {image_path}")

    binary = _binarize(img)
    canvas = _to_emnist_canvas(binary)

    tensor = torch.tensor(canvas / 255.0, dtype=torch.float32)
    tensor = tensor.unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1,1,28,28)
    return tensor, canvas


# --------------------------------------------------------------------
# PREDICTION (single character)
# --------------------------------------------------------------------
@torch.no_grad()
def predict_single(image_path, model, idx_to_char, topk=3):
    tensor, _ = preprocess_single(image_path)
    logits = model(tensor)
    probs = F.softmax(logits, dim=1)[0]
    top_p, top_i = torch.topk(probs, k=topk)
    return [
        (idx_to_char[int(i)], float(p))
        for i, p in zip(top_i.cpu().numpy(), top_p.cpu().numpy())
    ]


# --------------------------------------------------------------------
# MULTI-CHARACTER (word / sentence) PREDICTION
# --------------------------------------------------------------------
def _segment_characters(binary):
    """Segment characters left-to-right via contour bounding boxes.
    Returns list of (x, y, w, h) sorted by x."""
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    boxes = []
    img_area = binary.shape[0] * binary.shape[1]
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        # Filter trivial noise: at least 3 px and at least 0.05% of image
        if w < 3 or h < 5:
            continue
        if (w * h) < img_area * 0.0005:
            continue
        boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: b[0])
    return boxes


@torch.no_grad()
def predict_word(image_path, model, idx_to_char, debug=False):
    """Predict a sequence of characters in a single line image."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    binary = _binarize(img)
    boxes = _segment_characters(binary)
    if not boxes:
        return "", []

    # Estimate inter-character gap to insert spaces
    gaps = [boxes[i + 1][0] - (boxes[i][0] + boxes[i][2])
            for i in range(len(boxes) - 1)]
    space_threshold = (np.median(gaps) * 1.8) if gaps else 0

    chars = []
    details = []
    prev_right = None
    for (x, y, w, h) in boxes:
        if prev_right is not None and (x - prev_right) > space_threshold:
            chars.append(" ")
        crop = binary[y:y + h, x:x + w]
        canvas = _to_emnist_canvas(crop)
        tensor = (torch.tensor(canvas / 255.0, dtype=torch.float32)
                  .unsqueeze(0).unsqueeze(0).to(DEVICE))
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]
        idx = int(torch.argmax(probs).item())
        ch = idx_to_char[idx]
        chars.append(ch)
        details.append({
            "bbox": (x, y, w, h),
            "char": ch,
            "confidence": float(probs[idx].item()),
        })
        prev_right = x + w

    if debug:
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for d in details:
            x, y, w, h = d["bbox"]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 1)
            cv2.putText(vis, d["char"], (x, max(15, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
        out_path = os.path.splitext(image_path)[0] + "_debug.png"
        cv2.imwrite(out_path, vis)
        print(f"[debug] segmentation overlay: {out_path}")

    return "".join(chars), details


# --------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="EMNIST character / word predictor"
    )
    parser.add_argument("image", nargs="?", help="Path to input image")
    parser.add_argument("--arch", choices=list(MODEL_REGISTRY.keys()),
                        default="cnn")
    parser.add_argument("--mode", choices=["char", "word"], default="char",
                        help="char: single character | word: segment line")
    parser.add_argument("--debug", action="store_true",
                        help="Save debug visualization (word mode only)")
    args = parser.parse_args()

    image_path = args.image or input("Enter image path: ").strip().strip('"')

    idx_to_char = load_mapping()
    model, ckpt = load_model(args.arch)
    print(f"[info] loaded {args.arch} from {ckpt} on {DEVICE}")

    if args.mode == "char":
        topk = predict_single(image_path, model, idx_to_char, topk=3)
        print("\nTop predictions:")
        for ch, p in topk:
            print(f"  {ch!r:>4}   {p*100:6.2f}%")
        print(f"\n=> Predicted character: {topk[0][0]}")
    else:
        text, _ = predict_word(image_path, model, idx_to_char, debug=args.debug)
        print(f"\n=> Predicted text: {text!r}")


if __name__ == "__main__":
    main()