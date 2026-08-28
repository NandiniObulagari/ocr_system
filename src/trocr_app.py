"""
Unified Streamlit OCR demo:
  - 'Sentence (TrOCR)'  : Microsoft TrOCR for full handwritten lines.
  - 'Word (Local CNN)'  : Segments characters and predicts each via
                          the locally-trained EMNIST classifier.
  - 'Single Character'  : One character at a time via local CNN/ResNet.

Run:
    streamlit run src/trocr_app.py
"""

import io
import os
import re
import sys
from typing import List

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from predict import (  # noqa: E402
    load_mapping, load_model,
    preprocess_single, predict_single, predict_word,
)


st.set_page_config(page_title="OCR Lab", page_icon="✦", layout="wide")


def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

        *, *::before, *::after { box-sizing: border-box; }

        html, body, [class*="stApp"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
        }

        /* ── DEEP DARK BASE ── */
        .stApp {
            background: #080c14 !important;
            min-height: 100vh;
        }

        /* animated gradient noise layer */
        .stApp::before {
            content: "";
            position: fixed;
            inset: 0;
            background:
                radial-gradient(ellipse 80% 60% at 10% 5%,  rgba(120,40,255,0.22) 0%, transparent 55%),
                radial-gradient(ellipse 60% 50% at 90% 15%, rgba(0,200,200,0.16) 0%, transparent 50%),
                radial-gradient(ellipse 70% 60% at 50% 95%, rgba(30,80,220,0.18) 0%, transparent 55%);
            animation: bgPulse 12s ease-in-out infinite alternate;
            pointer-events: none;
            z-index: 0;
        }

        @keyframes bgPulse {
            0%   { opacity: 1; }
            50%  { opacity: 0.7; }
            100% { opacity: 1; }
        }

        .block-container {
            position: relative;
            z-index: 1;
            max-width: 1080px !important;
            padding: 1.2rem 2rem 3rem !important;
        }

        /* ── SIDEBAR ── */
        section[data-testid="stSidebar"] {
            background: rgba(10,14,26,0.96) !important;
            border-right: 1px solid rgba(120,80,255,0.25) !important;
            backdrop-filter: blur(20px);
        }
        section[data-testid="stSidebar"] > div { padding-top: 1.5rem; }
        section[data-testid="stSidebar"] * { color: #c8d0f0 !important; }
        section[data-testid="stSidebar"] label {
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.06em !important;
            text-transform: uppercase !important;
            color: rgba(160,140,255,0.7) !important;
        }

        /* sidebar radio items */
        div[data-testid="stSidebarContent"] div[role="radiogroup"] label {
            font-size: 0.95rem !important;
            font-weight: 500 !important;
            text-transform: none !important;
            letter-spacing: 0 !important;
            color: #c8d0f0 !important;
            padding: 6px 4px;
            border-radius: 8px;
            transition: color 0.2s;
        }
        div[data-testid="stSidebarContent"] div[role="radiogroup"] label:hover {
            color: #a78bfa !important;
        }

        /* ── HERO ── */
        .hero-outer {
            position: relative;
            border-radius: 22px;
            margin: 0 0 20px 0;
            padding: 1px; /* border gradient trick */
            background: linear-gradient(135deg, rgba(120,80,255,0.55), rgba(0,200,200,0.35), rgba(30,80,220,0.45));
            animation: borderSpin 6s linear infinite;
        }
        @keyframes borderSpin {
            0%   { filter: hue-rotate(0deg); }
            100% { filter: hue-rotate(360deg); }
        }
        .hero {
            position: relative;
            z-index: 1;
            background: rgba(10,14,26,0.88);
            border-radius: 21px;
            padding: 22px 28px;
            backdrop-filter: blur(24px);
            overflow: hidden;
        }
        .hero::before {
            content: "";
            position: absolute;
            top: -60px; left: -60px;
            width: 260px; height: 260px;
            background: radial-gradient(circle, rgba(120,80,255,0.3), transparent 70%);
            animation: orbA 7s ease-in-out infinite;
        }
        .hero::after {
            content: "";
            position: absolute;
            bottom: -50px; right: -40px;
            width: 220px; height: 220px;
            background: radial-gradient(circle, rgba(0,200,200,0.25), transparent 70%);
            animation: orbB 9s ease-in-out infinite;
        }
        @keyframes orbA {
            0%,100% { transform: translate(0,0) scale(1); }
            50%      { transform: translate(20px,-15px) scale(1.1); }
        }
        @keyframes orbB {
            0%,100% { transform: translate(0,0) scale(1); }
            50%      { transform: translate(-15px,20px) scale(1.12); }
        }
        .hero-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            background: linear-gradient(90deg, #7850ff, #00c8c8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 6px;
        }
        .hero h1 {
            position: relative;
            z-index: 2;
            margin: 0 0 6px 0;
            font-size: clamp(1.6rem, 2.2vw, 2.6rem);
            font-weight: 800;
            letter-spacing: -0.03em;
            background: linear-gradient(120deg, #e8eaff 0%, #a78bfa 40%, #38bdf8 80%, #34d399 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            line-height: 1.1;
        }
        .hero p {
            position: relative;
            z-index: 2;
            margin: 0;
            color: rgba(180,190,220,0.8);
            font-size: 0.95rem;
            font-weight: 500;
        }
        .hero-dots {
            position: absolute;
            top: 12px; right: 20px;
            display: flex; gap: 6px;
            z-index: 3;
        }
        .hero-dots span {
            width: 10px; height: 10px;
            border-radius: 50%;
        }
        .hero-dots .d1 { background: #ff5f57; }
        .hero-dots .d2 { background: #febc2e; }
        .hero-dots .d3 { background: #28c840; }

        /* ── GLASS CARDS (uploader, radio, etc) ── */
        div[data-testid="stFileUploaderDropzone"],
        div[data-testid="stFileUploader"],
        div[data-testid="stRadio"],
        div[data-testid="stSelectbox"],
        div[data-testid="stDataFrame"],
        div[data-testid="stExpander"] {
            background: rgba(18,24,42,0.72) !important;
            border: 1px solid rgba(120,80,255,0.22) !important;
            border-radius: 16px !important;
            padding: 10px 12px !important;
            backdrop-filter: blur(12px);
            transition: border-color 0.3s;
        }
        div[data-testid="stFileUploaderDropzone"]:hover,
        div[data-testid="stRadio"]:hover {
            border-color: rgba(120,80,255,0.5) !important;
        }

        /* text inside components */
        div[data-testid="stRadio"] label,
        div[data-testid="stSelectbox"] label,
        div[data-testid="stFileUploader"] label,
        .stMarkdown p, .stMarkdown li {
            color: #c0cce8 !important;
        }

        /* ── RESULT CARD ── */
        .result-panel {
            position: relative;
            background: rgba(18,24,42,0.85);
            border: 1px solid rgba(120,80,255,0.28);
            border-radius: 18px;
            padding: 20px 22px;
            margin: 12px 0;
            backdrop-filter: blur(16px);
            overflow: hidden;
        }
        .result-panel::before {
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 2px;
            background: linear-gradient(90deg, #7850ff, #00c8c8, #38bdf8);
            border-radius: 18px 18px 0 0;
            animation: shimmer 3s linear infinite;
            background-size: 200% 100%;
        }
        @keyframes shimmer {
            0%   { background-position: -200% 0; }
            100% { background-position: 200% 0; }
        }
        .result-title {
            margin: 0 0 10px 0;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: rgba(160,140,255,0.7);
        }
        .result-text {
            white-space: pre-wrap;
            line-height: 1.75;
            color: #e2e8f8;
            font-size: 1.05rem;
            font-weight: 500;
        }

        /* ── CONFIDENCE PILL ── */
        .pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(120,80,255,0.15);
            border: 1px solid rgba(120,80,255,0.4);
            color: #c4b5fd;
            border-radius: 999px;
            padding: 5px 14px;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            margin-bottom: 10px;
            animation: pillGlow 3s ease-in-out infinite;
        }
        @keyframes pillGlow {
            0%,100% { box-shadow: 0 0 0px rgba(120,80,255,0); }
            50%      { box-shadow: 0 0 12px rgba(120,80,255,0.4); }
        }

        /* ── ALERTS / INFO / SUCCESS ── */
        div[data-testid="stAlert"] {
            background: rgba(18,24,42,0.7) !important;
            border: 1px solid rgba(120,80,255,0.25) !important;
            border-radius: 12px !important;
            color: #c0cce8 !important;
        }
        div[data-baseweb="notification"] {
            border-radius: 12px !important;
        }

        /* success green → neon teal override */
        div[data-testid="stAlert"][kind="success"],
        .element-container .stSuccess {
            background: rgba(0,200,150,0.1) !important;
            border-color: rgba(0,200,150,0.35) !important;
        }

        /* ── HEADINGS ── */
        h1,h2,h3 {
            color: #e8eaff !important;
            letter-spacing: -0.02em;
        }
        h2 { font-size: 1.25rem !important; }
        h3 { font-size: 1.05rem !important; }

        /* ── MONO / CODE ── */
        code, .stCode {
            font-family: 'JetBrains Mono', monospace !important;
            background: rgba(120,80,255,0.12) !important;
            color: #a78bfa !important;
            border-radius: 6px;
        }

        /* ── CAPTION / SMALL TEXT ── */
        .stCaption, small {
            color: rgba(160,170,210,0.6) !important;
        }

        /* ── SPINNER ── */
        div[data-testid="stSpinner"] * {
            color: #a78bfa !important;
        }

        /* ── DATAFRAME ── */
        .stDataFrame th {
            background: rgba(120,80,255,0.18) !important;
            color: #c4b5fd !important;
        }
        .stDataFrame td {
            color: #c0cce8 !important;
        }

        /* ── SCROLLBAR ── */
        ::-webkit-scrollbar { width: 5px; height: 5px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: rgba(120,80,255,0.4); border-radius: 99px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_custom_css()

st.markdown(
    """
    <div class="hero-outer">
      <div class="hero">
        <div class="hero-dots"><span class="d1"></span><span class="d2"></span><span class="d3"></span></div>
        <div class="hero-badge">✦ Neural OCR Engine</div>
        <h1>Handwritten OCR Lab</h1>
        <p>Digitize paragraphs, sentences, words &amp; characters using TrOCR + local CNN/ResNet.</p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

mode = st.sidebar.radio(
    "Mode",
    ["Paragraph (TrOCR)", "Sentence (TrOCR)", "Word (Local CNN)", "Single Character"],
)


# ====================================================================
# UTILITIES
# ====================================================================
def _clean_text(text):
    text = re.sub(r"\s+", " ", text).strip()
    # Drop obvious garbage generations like isolated punctuation-only tokens.
    if re.fullmatch(r"[\W_]+", text or ""):
        return ""
    return text


def _extract_first_valid_char(text):
    for ch in text:
        if ch.isalnum():
            return ch
    return "?"


def _text_quality_score(text):
    if not text:
        return 0.0
    letters = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    total = len(text)
    alpha_ratio = letters / max(1, total)
    digit_penalty = digits / max(1, total)
    length_bonus = min(1.0, total / 18.0)
    return (0.6 * alpha_ratio) + (0.3 * length_bonus) - (0.25 * digit_penalty)


def _enhance_for_trocr(image):
    rgb = np.array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    norm = clahe.apply(gray)
    denoise = cv2.fastNlMeansDenoising(norm, h=7)
    enhanced = cv2.cvtColor(denoise, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(enhanced)


def _upscale_if_small(image, min_w=900, min_h=80):
    w, h = image.size
    scale = max(float(min_w) / max(1, w), float(min_h) / max(1, h))
    if scale <= 1.0:
        return image
    return image.resize((int(w * scale), int(h * scale)), Image.Resampling.BICUBIC)


def segment_lines(image):
    """Segment a paragraph image into line crops using horizontal projection."""
    rgb = np.array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Binarize and connect nearby character strokes per line.
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bin_inv = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    connected = cv2.morphologyEx(bin_inv, cv2.MORPH_CLOSE, kernel, iterations=1)

    row_activity = np.sum(connected > 0, axis=1).astype(np.float32)
    if row_activity.max() == 0:
        return []

    win = max(5, (gray.shape[0] // 120) * 2 + 1)
    smoothed = np.convolve(row_activity, np.ones(win) / win, mode="same")
    active = smoothed > max(3.0, smoothed.max() * 0.08)

    # Collect contiguous active row ranges as lines.
    spans = []
    start = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif (not flag) and start is not None:
            spans.append((start, i - 1))
            start = None
    if start is not None:
        spans.append((start, len(active) - 1))

    min_h = max(12, int(gray.shape[0] * 0.02))
    lines = []
    for y0, y1 in spans:
        if (y1 - y0 + 1) < min_h:
            continue
        y0p = max(0, y0 - 6)
        y1p = min(gray.shape[0] - 1, y1 + 6)

        line_bin = bin_inv[y0p:y1p + 1, :]
        col_activity = np.sum(line_bin > 0, axis=0)
        cols = np.where(col_activity > 0)[0]
        if cols.size == 0:
            continue

        x0 = max(0, int(cols[0]) - 8)
        x1 = min(gray.shape[1] - 1, int(cols[-1]) + 8)
        crop = rgb[y0p:y1p + 1, x0:x1 + 1]
        if crop.size == 0:
            continue
        lines.append(Image.fromarray(crop))

    return lines


@torch.no_grad()
def trocr_decode(image, processor, model, device, max_new_tokens=128):
    boosted = _upscale_if_small(image)
    candidates = [boosted, _enhance_for_trocr(boosted)]
    best = ("", float("nan"), -1e9)

    for candidate in candidates:
        pixel_values = processor(images=candidate, return_tensors="pt").pixel_values.to(device)
        out = model.generate(
            pixel_values,
            output_scores=True,
            return_dict_in_generate=True,
            max_new_tokens=max_new_tokens,
            num_beams=5,
            early_stopping=True,
            repetition_penalty=1.3,
            length_penalty=0.8,
        )
        text = _clean_text(processor.batch_decode(out.sequences, skip_special_tokens=True)[0])
        if out.scores:
            probs = [torch.softmax(s, dim=-1).max().item() for s in out.scores]
            confidence = float(np.mean(probs)) * 100.0
        else:
            confidence = float("nan")
        quality = _text_quality_score(text)
        score = (0.7 * (0.0 if np.isnan(confidence) else confidence / 100.0)) + (0.3 * quality)
        if score > best[2]:
            best = (text, confidence, score)

    return best[0], best[1]


def _confidence_label(confidence):
    if np.isnan(confidence):
        return "Unknown"
    if confidence >= 90:
        return "Excellent"
    if confidence >= 75:
        return "Good"
    if confidence >= 60:
        return "Moderate"
    return "Low"


def render_result(text, confidence, label="Confidence"):
    safe_text = (text or "No readable text detected.").replace("<", "&lt;").replace(">", "&gt;")
    chip = _confidence_label(confidence)
    st.markdown(
        f"<span class='pill'>{label}: {chip}</span>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="result-panel">
          <div class="result-title">Digitized Text</div>
          <div class="result-text">{safe_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(f"{float(confidence):.2f}%" if not np.isnan(confidence) else "nan")


def decode_line_list(lines: List[Image.Image], processor, model, device):
    all_text = []
    all_conf = []
    for line_img in lines:
        line_text, line_conf = trocr_decode(
            line_img, processor, model, device, max_new_tokens=96
        )
        all_text.append(line_text)
        all_conf.append(line_conf)
    full_text = "\n".join([t for t in all_text if t])
    mean_conf = float(np.nanmean(all_conf)) if all_conf else float("nan")
    return full_text, mean_conf, all_text


# ====================================================================
# TrOCR
# ====================================================================
@st.cache_resource
def load_trocr():
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    processor = TrOCRProcessor.from_pretrained(
        "microsoft/trocr-base-handwritten"
    )
    model = VisionEncoderDecoderModel.from_pretrained(
        "microsoft/trocr-base-handwritten"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return processor, model, device


# ====================================================================
# Local CNN
# ====================================================================
@st.cache_resource
def load_local(arch):
    model, ckpt = load_model(arch)
    return model, ckpt, load_mapping()


def _read_uploaded_image(uploaded_file, mode="RGB"):
    bytes_data = uploaded_file.read()
    return Image.open(io.BytesIO(bytes_data)).convert(mode), bytes_data


# --------------------------------------------------------------------
# UI per mode
# --------------------------------------------------------------------
if mode == "Paragraph (TrOCR)":
    st.write("Upload a **full page or paragraph** of handwritten text. The system will digitize it completely! 📄")
    uploaded = st.file_uploader("Image", type=["png", "jpg", "jpeg"], key="paragraph")

    if uploaded:
        image, _ = _read_uploaded_image(uploaded, "RGB")
        st.image(image, caption="Uploaded page", width="stretch")

        with st.spinner("Loading TrOCR…"):
            processor, model, device = load_trocr()

        # Option to segment or process as whole
        process_mode = st.radio(
            "Processing mode:",
            ["Full page", "Line-by-line"],
            horizontal=True,
            index=1,
        )

        if process_mode == "Full page":
            with st.spinner("Recognizing paragraph…"):
                text, confidence = trocr_decode(
                    image, processor, model, device, max_new_tokens=256
                )
                render_result(text, confidence)

        else:  # Line-by-line
            with st.spinner("Segmenting lines…"):
                lines = segment_lines(image)
            
            if not lines:
                st.error("Could not detect any text lines. Try uploading a clearer image.")
            else:
                st.info(f"Detected **{len(lines)}** text lines")
                
                with st.spinner(f"Recognizing {len(lines)} lines…"):
                    full_text, mean_conf, all_text = decode_line_list(
                        lines, processor, model, device
                    )

                render_result(full_text, mean_conf)

                # Show preview of each line
                with st.expander("View each line individually"):
                    for idx, (line_img, line_text) in enumerate(zip(lines, all_text)):
                        col1, col2 = st.columns([2, 3])
                        with col1:
                            st.image(line_img, width="stretch")
                        with col2:
                            st.write(f"**Line {idx + 1}:**")
                            st.write(line_text or "(empty)")


elif mode == "Sentence (TrOCR)":
    st.write("Upload an image containing a handwritten line / sentence.")
    uploaded = st.file_uploader("Image", type=["png", "jpg", "jpeg"])

    if uploaded:
        image, _ = _read_uploaded_image(uploaded, "RGB")
        st.image(image, caption="Uploaded image", width="stretch")

        with st.spinner("Loading TrOCR…"):
            processor, model, device = load_trocr()

        with st.spinner("Recognizing…"):
            text, confidence = trocr_decode(
                image, processor, model, device, max_new_tokens=96
            )
            # Only fall back to line segmentation if result is completely empty/trivial
            if not text or len(text.strip()) < 2:
                lines = segment_lines(image)
                if lines:
                    best_line = max(lines, key=lambda x: x.size[0] * x.size[1])
                    fallback_text, fallback_conf = trocr_decode(
                        best_line, processor, model, device, max_new_tokens=96
                    )
                    if _text_quality_score(fallback_text) > _text_quality_score(text):
                        text, confidence = fallback_text, fallback_conf

        render_result(text, confidence)


elif mode == "Word (Local CNN)":
    st.write("Upload an image of a **single handwritten word or short phrase**.")
    uploaded = st.file_uploader("Image", type=["png", "jpg", "jpeg"])

    if uploaded:
        tmp_path = os.path.join(THIS_DIR, "_uploaded.png")
        with open(tmp_path, "wb") as f:
            f.write(uploaded.read())

        st.image(tmp_path, caption="Uploaded image", width="stretch")

        with st.spinner("Recognizing…"):
            processor, tmodel, device = load_trocr()
            text_img = Image.open(tmp_path).convert("RGB")
            text, conf = trocr_decode(text_img, processor, tmodel, device, max_new_tokens=30)

        render_result(text, conf)


else:  # Single Character
    st.write("Upload an image of **one** handwritten character.")
    arch = st.sidebar.selectbox("Model", ["cnn", "resnet"], index=0)
    uploaded = st.file_uploader("Image", type=["png", "jpg", "jpeg"])

    if uploaded:
        tmp_path = os.path.join(THIS_DIR, "_uploaded.png")
        with open(tmp_path, "wb") as f:
            f.write(uploaded.read())

        st.image(tmp_path, caption="Uploaded image", width="stretch")

        # Run EMNIST local model
        canvas = None
        topk = []
        emnist_char = "?"
        emnist_conf = 0.0
        try:
            lmodel, ckpt, idx_to_char = load_local(arch)
            st.caption(f"EMNIST model: {ckpt}")
            _, canvas = preprocess_single(tmp_path)
            topk = predict_single(tmp_path, lmodel, idx_to_char, topk=5)
            emnist_char = topk[0][0]
            emnist_conf = topk[0][1] * 100.0
        except Exception as e:
            st.caption(f"Local model: {e}")

        # Always run TrOCR as cross-check (better on real handwriting)
        with st.spinner("Running TrOCR cross-check…"):
            processor, tmodel, device = load_trocr()
            text_img = Image.open(tmp_path).convert("RGB")
            trocr_text, trocr_conf = trocr_decode(text_img, processor, tmodel, device, max_new_tokens=8)
            trocr_char = _extract_first_valid_char(trocr_text) if trocr_text else "?"

        # Pick the result with higher confidence
        use_trocr = (
            trocr_char != "?" and not np.isnan(trocr_conf)
            and (emnist_char == "?" or trocr_conf > emnist_conf)
        )
        pred_char = trocr_char if use_trocr else emnist_char
        pred_conf = trocr_conf if use_trocr else emnist_conf

        col1, col2 = st.columns(2)
        with col1:
            if canvas is not None:
                st.subheader("EMNIST input (28×28)")
                st.image(canvas, width=140, clamp=True)
            if topk:
                st.caption("EMNIST Top-5")
                st.dataframe({
                    "char": [c for c, _ in topk],
                    "prob (%)": [round(p * 100, 2) for _, p in topk],
                })
        with col2:
            st.subheader("TrOCR result")
            tconf_str = f"{trocr_conf:.1f}%" if not np.isnan(trocr_conf) else "n/a"
            st.write(f"**{trocr_char}** — {tconf_str}")

        st.success(f"Predicted: **{pred_char}**  ({pred_conf:.1f}%)")