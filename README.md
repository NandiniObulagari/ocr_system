# OCR System

Hybrid handwriting OCR:

* **Local CNN / ResNet** — trained from scratch on EMNIST (47 classes) for
  single-character and word-level recognition.
* **TrOCR (Microsoft)** — pretrained transformer for full handwritten
  sentences.

A single Streamlit app (`src/trocr_app.py`) ties all three together.

---

## What was wrong before this rebuild

1. **Critical prediction bug.**
   `preprocess.py` already rotated/flipped the EMNIST tensors into
   human-readable orientation before saving them to `data/processed/*.pt`.
   The old `predict.py` then called `fix_rotation` **again** on user
   images that were already in normal orientation, so the model was
   shown a mis-oriented input every time. → That alone caused the
   "sometimes the prediction is wrong" symptom. Fixed.

2. **Weak model.** The CNN was just two conv layers with no
   BatchNorm. Replaced with a 3-block BN-CNN that should reach
   ~91-93% test accuracy (was ~87%).

3. **No augmentation.** Training had no rotation/translation/scale
   jitter, so the model didn't generalise to real photos. Added
   `RandomAffine` + `RandomErasing` in `train.py`.

4. **Real-image preprocessing.** The old preprocessing assumed
   black-on-white only and used a hard-coded threshold. The new
   `predict.py` Otsu-binarises, auto-detects polarity, sizes the
   character to 20 px (EMNIST style), and re-centers using the
   center-of-mass — same recipe MNIST/EMNIST originally use.

5. **ResNet wasn't actually being trained.** `run_experiment.py`
   only trained the CNN. Now it trains both with one command.

6. **No multi-character support.** Added a contour-based segmenter
   so the local model can read short handwritten words / lines, not
   just one character at a time.

---

## Setup

```powershell
# from project root (DAV_LAB)
pip install torch torchvision opencv-python scikit-learn pandas pyarrow `
            streamlit transformers Pillow idx2numpy
```

GPU is optional — everything also runs on CPU.

---

## End-to-end workflow

All commands assume you are in `OCR_System/`.

### 1. Build the processed dataset (only needed once)

```powershell
python src/run_preprocess.py
```

This downloads EMNIST-balanced into `src/data/raw/`, applies the
orientation fix once, and writes:

* `src/data/processed/train.pt`
* `src/data/processed/val.pt`
* `src/data/processed/test.pt`

### 2. Train + evaluate both models

```powershell
python src/run_experiment.py                     # CNN + ResNet, 15 epochs
python src/run_experiment.py --models cnn        # CNN only
python src/run_experiment.py --models resnet --epochs 20
```

Outputs:

* `src/cnn_model.pth`, `src/resnet_model.pth` (best val checkpoints)
* `src/{cnn,resnet}_model_training_history.csv`
* `cnn_model_classification_report.{csv,parquet}`
* `cnn_model_confusion_matrix.{csv,parquet}`
* (same pair for `resnet_model`)

> ⚠️ The CNN architecture changed in this rebuild (added BatchNorm
> and a 3rd conv block). The old `cnn_model.pth` won't load anymore.
> Just rerun step 2 — about 5–15 minutes on CPU, faster on GPU.

### 3. Plot training curves

```powershell
python src/plot_training_curves.py
```

### 4. Predict from the command line

```powershell
# single character
python src/predict.py path\to\char.png

# whole word / line
python src/predict.py path\to\line.png --mode word --debug

# choose ResNet instead of CNN
python src/predict.py path\to\char.png --arch resnet
```

`--debug` (word mode) writes a `*_debug.png` next to the input image
showing each segmented character box and its predicted label.

### 5. Streamlit demo (recommended)

```powershell
streamlit run src/trocr_app.py
```

Three modes via the sidebar:

* **Sentence (TrOCR)** — uploads → Microsoft TrOCR → predicted text.
* **Word (Local CNN)** — segments characters on a single line and
  classifies each with the local model. Shows a per-character
  confidence table and a segmentation overlay.
* **Single Character** — top-5 predictions plus the exact 28×28 image
  the model sees.

---

## Tips for getting good predictions

* For the **local CNN/ResNet** path:
  * Best results on bold, well-spaced handwriting on a plain background.
  * Cursive or connected letters break the contour segmenter — use
    TrOCR mode for those.
  * Either polarity (dark-on-light or light-on-dark) is fine; the
    preprocessor auto-detects.
* For **TrOCR**: any photo of a printed/handwritten line works; no
  segmentation step needed.

---

## File map

```
src/
  models/
    cnn_model.py          # Improved 3-block BN CNN (47 classes)
    resnet_model.py       # ResNet18 transfer (1-channel input, 47 classes)
    trocr_model.py        # Thin TrOCR wrapper (programmatic API)
  preprocess.py           # Builds data/processed/{train,val,test}.pt
  run_preprocess.py       # Entry point for preprocess
  loading_data.py         # Loads the .pt datasets / DataLoaders
  train.py                # Augmented training loop + cosine LR + label smoothing
  evaluate.py             # Top-1 + top-3 accuracy, classification report, CM
  run_experiment.py       # Train + eval both models (CLI)
  predict.py              # Single-char / word predictor (CLI)
  trocr_app.py            # Unified Streamlit UI (TrOCR + local model)
  trocr_predict.py        # CLI wrapper for TrOCR
  plot_training_curves.py # Plot accuracy/loss curves
```
