"""
FishClassifier — Sistem Klasifikasi Ikan Cerdas
Klasifikasi Jenis Ikan: Ikan Kakap Merah, Ikan Kakap Putih, Ikan Layang
Model: CNN MobileNetV2 | Framework: Streamlit + TensorFlow

Pipeline 2 Model:
  - Fish_Mix.h5   → Gate: apakah ikan target atau ikan_lain?
  - model_ikan.h5 → Classifier final: spesies mana?

Cara menjalankan:
    pip install streamlit tensorflow pillow numpy
    streamlit run app.py
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ── KONFIGURASI HALAMAN ─────────────────────────────────────────
st.set_page_config(
    page_title="FishClassifier",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS KUSTOM ──────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    .stApp {
        background: linear-gradient(160deg, #e8f4fd 0%, #d0eaf7 40%, #b8dff0 100%);
        color: #1a3a4a;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0e7490 0%, #0c6680 60%, #0a5a72 100%);
        border-right: 2px solid rgba(255,255,255,0.15);
    }
    section[data-testid="stSidebar"] * { color: #e0f7fa !important; }
    section[data-testid="stSidebar"] .stMetric label {
        color: #a5f3fc !important; font-size: 0.72rem !important;
        letter-spacing: 1.5px; text-transform: uppercase;
    }
    section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
        color: #ffffff !important; font-family: 'DM Mono', monospace !important;
        font-size: 1.7rem !important; font-weight: 700;
    }
    section[data-testid="stSidebar"] [data-testid="metric-container"] {
        background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.2);
        border-radius: 12px; padding: 14px;
    }

    [data-testid="metric-container"] {
        background: rgba(255,255,255,0.7); border: 1px solid rgba(14,116,144,0.2);
        border-radius: 12px; padding: 16px; transition: all 0.3s ease;
        backdrop-filter: blur(10px);
    }
    [data-testid="metric-container"]:hover {
        border-color: rgba(14,116,144,0.5);
        box-shadow: 0 6px 20px rgba(14,116,144,0.15); transform: translateY(-2px);
    }
    [data-testid="metric-container"] label {
        color: #0e7490 !important; font-size: 0.72rem !important;
        letter-spacing: 1.5px; text-transform: uppercase;
    }
    [data-testid="stMetricValue"] {
        color: #0c6680 !important; font-size: 1.7rem !important;
        font-weight: 700; font-family: 'DM Mono', monospace !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #0e7490, #0891b2);
        color: white; border: none; border-radius: 10px; padding: 12px 24px;
        font-weight: 600; font-size: 0.95rem; width: 100%;
        transition: all 0.3s ease; letter-spacing: 0.5px;
        box-shadow: 0 4px 15px rgba(14,116,144,0.3);
    }
    .stButton > button:hover {
        transform: translateY(-2px); box-shadow: 0 8px 25px rgba(14,116,144,0.45);
        background: linear-gradient(135deg, #0891b2, #06b6d4);
    }

    .stProgress > div > div {
        background: linear-gradient(90deg, #0e7490, #06b6d4, #67e8f9);
        border-radius: 6px;
    }

    [data-testid="stDataFrame"] {
        border-radius: 10px; overflow: hidden;
        border: 1px solid rgba(14,116,144,0.2); background: white;
    }
    .streamlit-expanderHeader { color: #0e7490 !important; font-weight: 600; }
    .streamlit-expanderContent { background: rgba(255,255,255,0.6); border-radius: 0 0 10px 10px; }
    hr { border-color: rgba(14,116,144,0.15) !important; }
    [data-testid="stAlert"] { border-radius: 10px; backdrop-filter: blur(8px); }

    .species-badge {
        display: inline-block; background: rgba(14,116,144,0.12);
        border: 1px solid rgba(14,116,144,0.35); border-radius: 20px;
        padding: 4px 14px; font-size: 0.8rem; color: #0e7490;
        font-family: 'DM Mono', monospace; letter-spacing: 0.5px;
    }
    .unknown-badge {
        display: inline-block; background: rgba(185,28,28,0.08);
        border: 1px solid rgba(185,28,28,0.4); border-radius: 20px;
        padding: 4px 14px; font-size: 0.8rem; color: #b91c1c;
        font-family: 'DM Mono', monospace; letter-spacing: 0.5px;
    }

    h1, h2, h3 { color: #0a5a72 !important; }
    p, span, li { color: #1a3a4a; }
    .stSelectbox > div, .stTextInput > div { background: rgba(255,255,255,0.8); border-radius: 8px; }
    .stTabs [data-baseweb="tab-list"] { background: rgba(255,255,255,0.5); border-radius: 10px; padding: 4px; }
    .stTabs [data-baseweb="tab"] { color: #0e7490; font-weight: 500; }
    .stTabs [aria-selected="true"] { background: white; border-radius: 8px; color: #0c6680 !important; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# KONFIGURASI MODEL & THRESHOLD
# ══════════════════════════════════════════════════════════════════

# ── Path dua model ──────────────────────────────────────────────
MODEL_PATH_MIX   = "Fish_Mix.h5"        # Gate: ikan target vs ikan_lain
MODEL_PATH_IKAN  = "model_ikan.h5"      # Classifier final: 3 spesies

IMG_SIZE = (224, 224)

# Kelas Fish_Mix.h5 (4 kelas, termasuk ikan_lain)
if os.path.exists('class_indices.json'):
    with open('class_indices.json', 'r') as f:
        ci = json.load(f)
    CLASS_NAMES_MIX = [k for k, v in sorted(ci.items(), key=lambda x: x[1])]
else:
    CLASS_NAMES_MIX = ['ikan_lain', 'kakap_merah', 'kakap_putih', 'layang']

# Kelas model_ikan.h5 (3 kelas, alfabetis)
CLASS_NAMES_IKAN = ['kakap_merah', 'kakap_putih', 'layang']

# ── Threshold KETAT — dipakai jika ImageNet gate TIDAK aktif / tidak konfirmasi ──
CONFIDENCE_THRESHOLD        = 70.0
ENTROPY_RATIO_THRESHOLD     = 0.60

# ── Threshold LONGGAR — dipakai jika ImageNet gate sudah KONFIRMASI ikan ──
# Rasionale: ImageNet adalah model 1000-kelas general yang sudah verifikasi
# secara semantik bahwa objek ini adalah ikan. Maka threshold classifier
# bisa diturunkan karena risiko false-positive non-ikan sudah dieliminasi.
CONFIDENCE_THRESHOLD_RELAXED    = 55.0
ENTROPY_RATIO_THRESHOLD_RELAXED = 0.85

GATE_BYPASS_THRESHOLD   = 0.15   # ImageNet bypass visual check (bukan bypass ImageNet itu sendiri)

VISUAL_CHECKS = {
    "brightness_min":      30.0,
    "brightness_max":      235.0,
    "std_min":             12.0,
    "saturation_min":      4.0,
    "aspect_ratio_min":    0.25,
    "aspect_ratio_max":    4.0,
    "edge_density_min":    0.01,
    "edge_density_max":    0.70,
    "color_dominance_max": 0.65,
}

FISH_RELATED_LABELS = {
    'tench', 'goldfish', 'great_white_shark', 'tiger_shark', 'hammerhead',
    'electric_ray', 'stingray', 'barracouta', 'eel', 'coho', 'rock_beauty',
    'anemone_fish', 'sturgeon', 'gar', 'lionfish', 'puffer', 'sea_snake',
    'loggerhead', 'leatherback_turtle', 'mud_turtle', 'terrapin', 'box_turtle',
    'starfish', 'sea_urchin', 'sea_cucumber', 'coral_reef', 'jellyfish',
    'chambered_nautilus',
}

UNKNOWN_LABEL = "Tidak_Dikenali"


# ── LOAD SEMUA MODEL ────────────────────────────────────────────
@st.cache_resource
def load_mix_model():
    """Load Fish_Mix.h5 — gate penyaring ikan target vs ikan_lain."""
    return load_model(MODEL_PATH_MIX, compile=False)

@st.cache_resource
def load_ikan_model():
    """Load model_ikan.h5 — classifier final 3 spesies."""
    return load_model(MODEL_PATH_IKAN, compile=False)

@st.cache_resource
def load_gate_model():
    """Load MobileNetV2 pre-trained ImageNet sebagai gate classifier."""
    from tensorflow.keras.applications import MobileNetV2
    return MobileNetV2(weights='imagenet', include_top=True)

mix_model_loaded = False
try:
    mix_model = load_mix_model()
    mix_model_loaded = True
except Exception:
    pass

ikan_model_loaded = False
try:
    ikan_model = load_ikan_model()
    ikan_model_loaded = True
except Exception:
    pass

gate_model_loaded = False
try:
    gate_model = load_gate_model()
    gate_model_loaded = True
except Exception:
    pass

both_models_loaded = mix_model_loaded and ikan_model_loaded


# ══════════════════════════════════════════════════════════════════
# DATABASE SPESIES
# ══════════════════════════════════════════════════════════════════
SPECIES_DB = {
    "ikan_lain": {
        "nama_lokal": "Tidak Dikenali",
        "nama_inggris": "-",
        "scientific": "-",
        "habitat": "-",
        "nutrition": "-",
        "economic": "-",
        "conservation": "-",
        "emoji": "❌",
        "desc": (
            "Gambar yang diunggah tidak termasuk salah satu spesies ikan "
            "yang dilatih pada model atau kualitas gambar kurang sesuai."
        ),
    },
    "kakap_merah": {
        "nama_lokal":   "Ikan Kakap Merah",
        "nama_inggris": "Red Snapper / Red Sea Bream",
        "scientific":   "Lutjanus campechanus / Pagrus major",
        "habitat":      "Perairan laut karang & pantai tropis",
        "nutrition":    "Protein tinggi, omega-3, fosfor, vitamin D",
        "economic":     "⭐⭐⭐⭐ Tinggi — pasar lokal & ekspor Asia",
        "conservation": "Least Concern (LC)",
        "emoji":        "🐠",
        "desc": (
            "Kakap merah dikenal luas di pasar perikanan Indonesia dan Asia. "
            "Warna merah cerahnya menjadi daya tarik tersendiri, dagingnya padat "
            "dan gurih, cocok untuk berbagai olahan masakan."
        ),
    },
    "kakap_putih": {
        "nama_lokal":   "Ikan Kakap Putih",
        "nama_inggris": "Barramundi / Sea Bass",
        "scientific":   "Lates calcarifer",
        "habitat":      "Perairan laut, muara, & payau tropis",
        "nutrition":    "Protein tinggi, omega-3, vitamin B12, selenium",
        "economic":     "⭐⭐⭐⭐⭐ Sangat tinggi — ekspor & lokal",
        "conservation": "Least Concern (LC)",
        "emoji":        "🐟",
        "desc": (
            "Kakap putih (Barramundi) adalah ikan laut & payau bernilai ekonomi "
            "sangat tinggi di Indonesia. Dagingnya putih, lembut, dan rendah lemak, "
            "menjadikannya komoditas budidaya dan tangkap unggulan."
        ),
    },
    "layang": {
        "nama_lokal":   "Ikan Layang",
        "nama_inggris": "Indian Scad / Horse Mackerel",
        "scientific":   "Decapterus russelli / Decapterus macrosoma",
        "habitat":      "Laut terbuka, pelagis kecil, perairan tropis",
        "nutrition":    "Omega-3 tinggi, protein, vitamin B3, zat besi",
        "economic":     "⭐⭐⭐ Menengah — tangkapan massal & ikan kaleng",
        "conservation": "Least Concern (LC)",
        "emoji":        "🐡",
        "desc": (
            "Ikan layang adalah salah satu hasil tangkapan pelagis kecil terbesar "
            "di Indonesia. Banyak diolah menjadi ikan asin, pindang, dan bahan baku "
            "industri pengalengan ikan nasional."
        ),
    },
}


# ══════════════════════════════════════════════════════════════════
# LAPIS 1 — IMAGENET GATE (selalu jalan pertama)
# ══════════════════════════════════════════════════════════════════
def check_imagenet_gate(image: Image.Image) -> tuple:
    if not gate_model_loaded:
        return True, "unknown", 0.0, []
    from tensorflow.keras.applications.mobilenet_v2 import decode_predictions
    img = image.convert("RGB").resize((224, 224))
    arr = preprocess_input(
        np.expand_dims(np.array(img, dtype=np.float32), axis=0)
    )
    preds = gate_model.predict(arr, verbose=0)
    top5  = decode_predictions(preds, top=5)[0]
    for _, label, conf in top5:
        if label in FISH_RELATED_LABELS:
            return True, label, float(conf), top5
    top_label = top5[0][1]
    top_conf  = float(top5[0][2])
    return False, top_label, top_conf, top5


# ══════════════════════════════════════════════════════════════════
# LAPIS 2 — ANALISIS VISUAL
# ══════════════════════════════════════════════════════════════════
def extract_visual_features(image: Image.Image) -> dict:
    img_rgb = image.convert("RGB").resize((224, 224))
    arr     = np.array(img_rgb, dtype=np.float32)
    brightness = float(np.mean(arr))
    std        = float(np.std(arr))
    r = arr[:, :, 0] / 255.0
    g = arr[:, :, 1] / 255.0
    b = arr[:, :, 2] / 255.0
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat  = np.where(cmax == 0, 0.0, (cmax - cmin) / (cmax + 1e-9))
    saturation = float(np.mean(sat) * 255)
    w, h   = image.size
    aspect = w / h if h > 0 else 1.0
    gray = np.array(image.convert("L").resize((224, 224)), dtype=np.float32)
    try:
        from numpy.lib.stride_tricks import sliding_window_view
        windows    = sliding_window_view(gray, (3, 3))
        lap_kernel = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)
        laplacian  = np.sum(windows * lap_kernel, axis=(-2, -1))
        edge_density = float(np.mean(np.abs(laplacian) > 15))
    except Exception:
        gy = np.diff(gray, axis=0)
        gx = np.diff(gray, axis=1)
        edge_density = float(
            (np.mean(np.abs(gy[:, :-1])) + np.mean(np.abs(gx[:-1, :]))) / 255
        )
    try:
        quantized = image.convert("RGB").resize((112, 112)).quantize(colors=16)
        hist      = np.array(quantized.histogram())
        hist      = hist[hist > 0]
        color_dominance = float(hist.max() / hist.sum()) if hist.sum() > 0 else 0.0
    except Exception:
        color_dominance = 0.0
    return {
        "brightness":      brightness,
        "std":             std,
        "saturation":      saturation,
        "aspect_ratio":    aspect,
        "edge_density":    edge_density,
        "color_dominance": color_dominance,
    }


def check_visual_anomaly(features: dict) -> tuple:
    reasons = []
    v = VISUAL_CHECKS
    if features["brightness"] < v["brightness_min"]:
        reasons.append(f"Gambar terlalu gelap (brightness {features['brightness']:.1f})")
    if features["brightness"] > v["brightness_max"]:
        reasons.append(f"Gambar overexposed (brightness {features['brightness']:.1f})")
    if features["std"] < v["std_min"]:
        reasons.append(f"Variasi warna sangat rendah (std {features['std']:.1f})")
    if features["saturation"] < v["saturation_min"]:
        reasons.append(f"Saturasi terlalu rendah (sat {features['saturation']:.1f})")
    if not (v["aspect_ratio_min"] <= features["aspect_ratio"] <= v["aspect_ratio_max"]):
        reasons.append(f"Proporsi gambar tidak wajar (aspect {features['aspect_ratio']:.2f})")
    if features["edge_density"] < v["edge_density_min"]:
        reasons.append(f"Hampir tidak ada tekstur/tepi (edge {features['edge_density']:.3f})")
    if features["edge_density"] > v["edge_density_max"]:
        reasons.append(f"Pola tepi sangat padat (edge {features['edge_density']:.3f})")
    if features["color_dominance"] > v["color_dominance_max"]:
        reasons.append(f"Satu warna mendominasi {features['color_dominance']*100:.1f}% gambar")
    return len(reasons) > 0, reasons


# ══════════════════════════════════════════════════════════════════
# LAPIS 3 — FISH_MIX GATE (ikan target vs ikan_lain)
# ══════════════════════════════════════════════════════════════════
def check_mix_gate(image: Image.Image) -> tuple:
    img  = image.convert("RGB").resize(IMG_SIZE)
    arr  = preprocess_input(np.expand_dims(np.array(img, dtype=np.float32), axis=0))
    pred = mix_model.predict(arr, verbose=0)[0]
    idx  = int(np.argmax(pred))
    mix_label = CLASS_NAMES_MIX[idx]
    mix_conf  = round(float(pred[idx]) * 100, 2)
    all_mix_probs = sorted(
        [(CLASS_NAMES_MIX[i], round(float(pred[i]) * 100, 2)) for i in range(len(CLASS_NAMES_MIX))],
        key=lambda x: x[1], reverse=True
    )
    is_target = (mix_label != "ikan_lain")
    return is_target, mix_label, mix_conf, all_mix_probs


# ══════════════════════════════════════════════════════════════════
# LAPIS 4 — MODEL_IKAN CLASSIFIER (spesies final)
# ══════════════════════════════════════════════════════════════════
def classify_species(image: Image.Image, gate_confirmed: bool = False) -> tuple:
    """
    Klasifikasi spesies final dengan threshold adaptif.

    Parameters
    ----------
    image          : gambar ikan
    gate_confirmed : True jika ImageNet gate sudah konfirmasi ini adalah ikan.
                     Jika True, pakai threshold LONGGAR karena risiko false-positive
                     non-ikan sudah dieliminasi di Lapis 1.
                     Jika False, pakai threshold KETAT (default).
    """
    img  = image.convert("RGB").resize(IMG_SIZE)
    arr  = preprocess_input(np.expand_dims(np.array(img, dtype=np.float32), axis=0))
    pred = ikan_model.predict(arr, verbose=0)[0]
    idx  = int(np.argmax(pred))
    label      = CLASS_NAMES_IKAN[idx]
    confidence = round(float(pred[idx]) * 100, 2)
    all_probs  = sorted(
        [(CLASS_NAMES_IKAN[i], round(float(pred[i]) * 100, 2)) for i in range(len(CLASS_NAMES_IKAN))],
        key=lambda x: x[1], reverse=True
    )

    # Pilih threshold berdasarkan apakah ImageNet sudah konfirmasi ikan
    if gate_confirmed:
        conf_threshold    = CONFIDENCE_THRESHOLD_RELAXED
        entropy_threshold = ENTROPY_RATIO_THRESHOLD_RELAXED
        threshold_mode    = "longgar (ImageNet sudah konfirmasi ikan)"
    else:
        conf_threshold    = CONFIDENCE_THRESHOLD
        entropy_threshold = ENTROPY_RATIO_THRESHOLD
        threshold_mode    = "ketat (ImageNet tidak aktif)"

    reasons = []
    eps           = 1e-9
    max_conf      = float(np.max(pred)) * 100
    entropy       = -np.sum(pred * np.log(pred + eps))
    entropy_ratio = entropy / np.log(len(pred))

    if max_conf < conf_threshold:
        reasons.append(
            f"Confidence {max_conf:.1f}% di bawah batas {conf_threshold:.0f}% "
            f"(mode: {threshold_mode})"
        )
    if entropy_ratio > entropy_threshold:
        reasons.append(
            f"Model tidak yakin — entropy ratio {entropy_ratio:.2f} > {entropy_threshold} "
            f"(mode: {threshold_mode})"
        )

    return label, confidence, all_probs, len(reasons) > 0, reasons


# ══════════════════════════════════════════════════════════════════
# FUNGSI KLASIFIKASI UTAMA — PIPELINE 4 LAPIS BERURUTAN
# ══════════════════════════════════════════════════════════════════
def classify_fish(image: Image.Image):
    """
    Pipeline klasifikasi 4 lapis berurutan tanpa bypass:

    Lapis 1 — ImageNet Gate (SELALU jalan pertama):
        MobileNetV2 ImageNet verifikasi semantik.
        Non-ikan → tolak langsung. Tidak bisa di-bypass oleh apapun.

    Lapis 2 — Analisis Visual:
        Cek brightness, saturasi, edge density, dll.
        Dilewati hanya jika ImageNet sudah sangat yakin (conf >= GATE_BYPASS_THRESHOLD).
        Kakap putih latar putih tetap lolos karena ImageNet sudah konfirmasi ikan.

    Lapis 3 — Fish_Mix Gate:
        Fish_Mix.h5 memastikan ini salah satu dari 3 spesies target,
        bukan ikan_lain. Jika ikan_lain → tolak.

    Lapis 4 — model_ikan Classifier:
        model_ikan.h5 menentukan spesies final.
        Threshold ADAPTIF: longgar jika ImageNet sudah konfirmasi ikan,
        ketat jika ImageNet tidak aktif.

    Returns:
        label, confidence, all_probs, unknown, reasons, features,
        rejection_layer, top5, mix_probs
    """
    features = extract_visual_features(image)

    # ── Lapis 1: ImageNet Gate — SELALU jalan, tidak bisa di-bypass ──
    is_fish, top_label, top_conf, top5 = check_imagenet_gate(image)
    if not is_fish:
        top5_str = ", ".join([f"{lbl} ({c*100:.1f}%)" for _, lbl, c in top5])
        return (
            UNKNOWN_LABEL, 0.0, [], True,
            [f"ImageNet mendeteksi objek non-ikan: {top5_str}"],
            features, "imagenet", top5, []
        )

    # ── Lapis 2: Visual Check ─────────────────────────────────────
    # Dilewati hanya jika ImageNet sudah konfirmasi ikan dengan
    # confidence >= GATE_BYPASS_THRESHOLD. Ini menangani foto produk
    # ikan (latar putih, saturasi rendah) yang valid secara semantik
    # tapi gagal uji piksel-level.
    gate_confident = gate_model_loaded and (top_conf >= GATE_BYPASS_THRESHOLD)
    if not gate_confident:
        visual_anomaly, visual_reasons = check_visual_anomaly(features)
        if visual_anomaly:
            return (
                UNKNOWN_LABEL, 0.0, [], True,
                visual_reasons, features, "visual", None, []
            )

    # ── Lapis 3: Fish_Mix Gate ────────────────────────────────────
    if not mix_model_loaded:
        return None, 0.0, [], False, [], features, None, None, []

    is_target, mix_label, mix_conf, mix_probs = check_mix_gate(image)
    if not is_target:
        return (
            UNKNOWN_LABEL, mix_conf, [], True,
            [
                f"Fish_Mix.h5 mengklasifikasikan gambar ini sebagai '{mix_label}' "
                f"(confidence {mix_conf:.1f}%) — bukan salah satu dari 3 spesies yang didukung."
            ],
            features, "mix_gate", None, mix_probs
        )

    # ── Lapis 4: model_ikan Classifier ───────────────────────────
    # Kirim gate_confirmed agar threshold disesuaikan:
    # - gate_confirmed=True  → threshold LONGGAR (ImageNet sudah verifikasi ikan)
    # - gate_confirmed=False → threshold KETAT   (ImageNet tidak aktif)
    if not ikan_model_loaded:
        return None, 0.0, [], False, [], features, None, None, mix_probs

    label, confidence, all_probs, is_anomaly, softmax_reasons = classify_species(
        image, gate_confirmed=gate_confident
    )
    if is_anomaly:
        return (
            UNKNOWN_LABEL, confidence, all_probs, True,
            softmax_reasons, features, "softmax", None, mix_probs
        )

    return label, confidence, all_probs, False, [], features, None, None, mix_probs


# ══════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════
if "history" not in st.session_state:
    st.session_state.history = []


# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🐟 FishClassifier")
    st.caption("Sistem Klasifikasi Ikan — CNN MobileNetV2")
    st.markdown("`Supervised Learning · Dual Model Pipeline`")

    if mix_model_loaded:
        st.success("✅ Fish_Mix.h5 aktif (gate)")
    else:
        st.error(f"❌ Fish_Mix.h5 tidak ditemukan")

    if ikan_model_loaded:
        st.success("✅ model_ikan.h5 aktif (classifier)")
    else:
        st.error(f"❌ model_ikan.h5 tidak ditemukan")

    if gate_model_loaded:
        st.success("✅ ImageNet Gate aktif")
    else:
        st.warning("⚠️ ImageNet Gate tidak aktif")

    st.divider()
    st.markdown("#### 📊 Statistik Sesi")

    total         = len(st.session_state.history)
    valid_history = [h for h in st.session_state.history if not h.get("unknown", False)]
    avg_conf      = (
        round(sum(h["confidence"] for h in valid_history) / len(valid_history), 1)
        if valid_history else 0.0
    )
    unique        = len({h["label"] for h in valid_history})
    unknown_count = sum(1 for h in st.session_state.history if h.get("unknown", False))

    col_a, col_b = st.columns(2)
    col_a.metric("Total", total)
    col_b.metric("Spesies", unique)
    st.metric("Rata-rata Conf.", f"{avg_conf}%")
    if unknown_count > 0:
        st.metric("❌ Tidak Dikenali", unknown_count)

    st.divider()
    st.markdown("#### 🧬 Spesies Didukung")
    for name, info in SPECIES_DB.items():
        if name != "ikan_lain":
            st.markdown(f"{info['emoji']} **{info['nama_lokal']}**  \n*{info['scientific']}*")
    st.divider()

    if st.session_state.history:
        if st.button("🗑 Hapus Riwayat"):
            st.session_state.history = []
            st.rerun()

    st.caption("© 2025 FishClassifier · Universitas Muria Kudus")
    st.caption("NIM: 202253092 — Rosalva Denisia Yulia Yahya")


# ══════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════
st.markdown("# 🐟 FishClassifier")
st.caption("Upload foto ikan — pipeline 2 model CNN MobileNetV2 mengidentifikasi spesies secara otomatis.")
st.divider()


# ══════════════════════════════════════════════════════════════════
# LAYOUT UTAMA
# ══════════════════════════════════════════════════════════════════
col_upload, col_result = st.columns([1, 1], gap="large")

# ── Kolom Kiri: Upload ──────────────────────────────────────────
with col_upload:
    st.markdown("### 📷 Input Gambar")
    uploaded_file = st.file_uploader(
        label="Upload foto ikan",
        type=["jpg", "jpeg", "png", "webp"],
        help="Format: JPG, PNG, WEBP — maks. 10MB",
    )
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption=f"📁 {uploaded_file.name}", use_container_width=True)
        st.caption(f"Ukuran: {image.size[0]} × {image.size[1]} px  ·  {uploaded_file.size // 1024} KB")
        predict_btn = st.button("🔍 Analisis Gambar", use_container_width=True)
    else:
        st.info("📂 Belum ada gambar. Upload foto ikan untuk memulai.")
        predict_btn = False


# ── Kolom Kanan: Hasil Prediksi ─────────────────────────────────
with col_result:
    st.markdown("### 🎯 Hasil Prediksi")

    if not uploaded_file:
        st.markdown("""
        > 🌊 **Belum ada prediksi.**  
        > Upload gambar ikan di sebelah kiri untuk memulai analisis.
        """)

    elif predict_btn:
        with st.spinner("⏳ Menjalankan pipeline 4 lapis..."):
            label, confidence, all_probs, unknown, reasons, features, rejection_layer, top5, mix_probs = classify_fish(image)

        if label is None:
            st.error("Model belum dimuat. Pastikan kedua file model tersedia.")

        elif unknown:
            st.session_state.history.insert(0, {
                "label": UNKNOWN_LABEL, "confidence": confidence,
                "filename": uploaded_file.name, "unknown": True,
                "rejection_layer": rejection_layer,
            })
            if len(st.session_state.history) > 10:
                st.session_state.history = st.session_state.history[:10]

            if rejection_layer == "imagenet":
                st.error("🚫 **Gambar Tidak Valid — Bukan Foto Ikan**")
                st.markdown("<span class='unknown-badge'>OBJEK NON-IKAN TERDETEKSI</span>", unsafe_allow_html=True)
                st.markdown("> Model ImageNet mengenali gambar ini sebagai **objek non-ikan**.")
                if top5:
                    with st.expander("🔍 Detail Validasi ImageNet"):
                        top5_df = pd.DataFrame(
                            [(lbl, f"{conf*100:.2f}%") for _, lbl, conf in top5],
                            columns=["Label ImageNet", "Confidence"]
                        )
                        st.dataframe(top5_df, hide_index=True, use_container_width=True)

            elif rejection_layer == "visual":
                st.error("🚫 **Gambar Tidak Valid — Karakteristik Visual Tidak Sesuai**")
                st.markdown("<span class='unknown-badge'>GAMBAR TIDAK VALID</span>", unsafe_allow_html=True)
                st.markdown("> Gambar tidak memiliki karakteristik visual foto ikan.")

            elif rejection_layer == "mix_gate":
                st.warning("⚠️ **Bukan Spesies yang Didukung**")
                st.markdown("<span class='unknown-badge'>SPESIES TIDAK DIDUKUNG</span>", unsafe_allow_html=True)
                st.markdown("""
                > **Fish_Mix.h5** mendeteksi gambar ini sebagai ikan jenis lain,  
                > bukan Kakap Merah, Kakap Putih, atau Layang.
                """)
                if mix_probs:
                    with st.expander("📊 Output Fish_Mix.h5 (Gate Model)"):
                        mix_df = pd.DataFrame(mix_probs, columns=["Kelas", "Probabilitas (%)"])
                        st.dataframe(mix_df, use_container_width=True, hide_index=True)
                        st.caption("Fish_Mix.h5 memprediksi gambar ini bukan salah satu dari 3 spesies target.")

            else:
                st.error("❓ **Spesies Tidak Dikenali / Confidence Terlalu Rendah**")
                st.markdown("<span class='unknown-badge'>CONFIDENCE RENDAH</span>", unsafe_allow_html=True)
                st.markdown("> Gambar mungkin berisi ikan target, namun model tidak cukup yakin.")
                if all_probs:
                    with st.expander("📊 Output model_ikan.h5 (Classifier)"):
                        prob_df = pd.DataFrame(all_probs, columns=["Spesies", "Probabilitas (%)"])
                        st.dataframe(prob_df, use_container_width=True, hide_index=True)

            st.divider()
            if reasons:
                st.markdown("**🔎 Alasan Penolakan:**")
                for r in reasons:
                    st.markdown(f"- {r}")

            st.markdown("**✅ Spesies yang didukung sistem:**")
            for sname, sinfo in SPECIES_DB.items():
                if sname != "ikan_lain":
                    st.markdown(f"- {sinfo['emoji']} {sinfo['nama_lokal']} (*{sinfo['scientific']}*)")

            st.info("📸 **Saran:** Pastikan foto ikan jelas, terang, dan objek ikan terlihat penuh dalam frame.")

            if rejection_layer not in ("imagenet", "mix_gate"):
                with st.expander("🔬 Detail Analisis Visual"):
                    v = VISUAL_CHECKS
                    feat_rows = [
                        ("Brightness",      f"{features['brightness']:.1f}",          f"{v['brightness_min']}–{v['brightness_max']}",    "✅" if v['brightness_min'] <= features['brightness'] <= v['brightness_max'] else "❌"),
                        ("Std Warna",       f"{features['std']:.1f}",                  f"> {v['std_min']}",                               "✅" if features['std'] >= v['std_min'] else "❌"),
                        ("Saturasi",        f"{features['saturation']:.1f}",           f"> {v['saturation_min']}",                        "✅" if features['saturation'] >= v['saturation_min'] else "❌"),
                        ("Aspect Ratio",    f"{features['aspect_ratio']:.2f}",         f"{v['aspect_ratio_min']}–{v['aspect_ratio_max']}", "✅" if v['aspect_ratio_min'] <= features['aspect_ratio'] <= v['aspect_ratio_max'] else "❌"),
                        ("Edge Density",    f"{features['edge_density']:.3f}",         f"{v['edge_density_min']}–{v['edge_density_max']}", "✅" if v['edge_density_min'] <= features['edge_density'] <= v['edge_density_max'] else "❌"),
                        ("Color Dominance", f"{features['color_dominance']*100:.1f}%", f"< {v['color_dominance_max']*100:.0f}%",          "✅" if features['color_dominance'] < v['color_dominance_max'] else "❌"),
                    ]
                    feat_df = pd.DataFrame(feat_rows, columns=["Fitur", "Nilai", "Rentang Valid", "Status"])
                    st.dataframe(feat_df, use_container_width=True, hide_index=True)

        else:
            st.session_state.history.insert(0, {
                "label": label, "confidence": confidence,
                "filename": uploaded_file.name, "unknown": False,
            })
            if len(st.session_state.history) > 10:
                st.session_state.history = st.session_state.history[:10]

            info = SPECIES_DB.get(label, {})
            if info:
                st.success(f"**Spesies Terdeteksi:** {info['emoji']} {info['nama_lokal']}")
                st.markdown(f"<span class='species-badge'>{label}</span>", unsafe_allow_html=True)
                st.markdown(f"*{info['desc']}*")
            else:
                st.success(f"**Terdeteksi:** {label}")

            st.divider()
            st.markdown("**Tingkat Keyakinan**")
            st.metric(label="Confidence (model_ikan.h5)", value=f"{confidence}%")
            st.progress(int(confidence))

            if confidence >= 85:
                st.success("✓ Keyakinan Tinggi — prediksi sangat andal")
            elif confidence >= 70:
                st.warning("△ Keyakinan Sedang — kemungkinan benar")
            else:
                st.info("△ Keyakinan Sedang — terverifikasi via ImageNet gate")

            with st.expander("📊 Probabilitas Semua Kelas (model_ikan.h5)"):
                prob_df = pd.DataFrame(all_probs, columns=["Spesies", "Probabilitas (%)"])
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

            if mix_probs:
                with st.expander("🔍 Verifikasi Fish_Mix.h5 (Gate Model)"):
                    mix_df = pd.DataFrame(mix_probs, columns=["Kelas", "Probabilitas (%)"])
                    st.dataframe(mix_df, use_container_width=True, hide_index=True)
                    st.caption("Fish_Mix.h5 mengkonfirmasi gambar ini adalah ikan target.")

    elif st.session_state.history:
        last = st.session_state.history[0]
        if last.get("unknown", False):
            st.warning(f"**Prediksi Terakhir:** ❌ Tidak dikenali  \nFile: `{last['filename']}`")
        else:
            info = SPECIES_DB.get(last["label"], {})
            st.info(
                f"**Prediksi Terakhir:** {info.get('emoji','🐟')} {info.get('nama_lokal', last['label'])}  \n"
                f"Confidence: **{last['confidence']}%**"
            )
    else:
        st.markdown("""
        > 🌊 **Belum ada prediksi.**  
        > Upload gambar ikan dan klik **Analisis Gambar**.
        """)


# ══════════════════════════════════════════════════════════════════
# INFORMASI SPESIES
# ══════════════════════════════════════════════════════════════════
if st.session_state.history:
    last_entry = st.session_state.history[0]
    if not last_entry.get("unknown", False):
        last_info = SPECIES_DB.get(last_entry["label"], {})
        if last_info:
            st.divider()
            st.markdown("### 🧬 Informasi Spesies")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Nama Lokal**  \n{last_info['nama_lokal']}")
                st.markdown(f"**Nama Inggris**  \n{last_info['nama_inggris']}")
                st.markdown(f"**Nama Ilmiah**  \n`{last_info['scientific']}`")
            with col2:
                st.markdown(f"**Habitat**  \n{last_info['habitat']}")
                st.markdown(f"**Kandungan Gizi**  \n{last_info['nutrition']}")
                st.markdown(f"**Nilai Ekonomi**  \n{last_info['economic']}")
            st.markdown(f"**Status Konservasi:** `{last_info['conservation']}`")


# ══════════════════════════════════════════════════════════════════
# RIWAYAT DETEKSI
# ══════════════════════════════════════════════════════════════════
st.divider()
st.markdown("### 🕐 Riwayat Deteksi")

if not st.session_state.history:
    st.caption("Riwayat kosong. Belum ada deteksi.")
else:
    df = pd.DataFrame([
        {
            "#":           i + 1,
            "Spesies":     "❌ Tidak Dikenali" if h.get("unknown") else SPECIES_DB.get(h["label"], {}).get("nama_lokal", h["label"]),
            "Nama Ilmiah": "—" if h.get("unknown") else SPECIES_DB.get(h["label"], {}).get("scientific", "-"),
            "Confidence":  f"{h['confidence']}%" if not h.get("unknown") else "—",
            "Status":      "⚠️ Ditolak" if h.get("unknown") else "✅ Valid",
            "Ditolak di":  h.get("rejection_layer", "—").capitalize() if h.get("unknown") else "—",
            "File":        h["filename"],
        }
        for i, h in enumerate(st.session_state.history)
    ])
    st.dataframe(df, use_container_width=True, hide_index=True)

import altair as alt

with st.expander("📊 Grafik Riwayat Keyakinan", expanded=False):
    chart_data = pd.DataFrame({
        "Prediksi":   [f"#{i+1}" for i in range(len(st.session_state.history))],
        "Confidence": [h["confidence"] if not h.get("unknown") else 0 for h in st.session_state.history],
        "Status":     ["Tidak Dikenali" if h.get("unknown") else "Valid" for h in st.session_state.history],
    })
    chart = alt.Chart(chart_data).mark_bar().encode(
        x="Prediksi",
        y=alt.Y("Confidence", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color(
            "Status:N",
            scale=alt.Scale(domain=["Valid", "Tidak Dikenali"], range=["#3182ce", "#e53e3e"]),
            legend=alt.Legend(title="Status Prediksi"),
        ),
        tooltip=["Prediksi", "Confidence", "Status"],
    )
    threshold_line = alt.Chart(
        pd.DataFrame({"threshold": [CONFIDENCE_THRESHOLD_RELAXED]})
    ).mark_rule(color="#38a169", strokeDash=[6, 4], strokeWidth=2).encode(y="threshold:Q")
    threshold_strict = alt.Chart(
        pd.DataFrame({"threshold": [CONFIDENCE_THRESHOLD]})
    ).mark_rule(color="#f6ad55", strokeDash=[6, 4], strokeWidth=2).encode(y="threshold:Q")
    st.altair_chart(chart + threshold_line + threshold_strict, use_container_width=True)
    st.caption(
        f"🟡 Garis kuning = threshold ketat ({CONFIDENCE_THRESHOLD:.0f}% — tanpa ImageNet)  |  "
        f"🟢 Garis hijau = threshold longgar ({CONFIDENCE_THRESHOLD_RELAXED:.0f}% — ImageNet aktif)"
    )


# ══════════════════════════════════════════════════════════════════
# INFO SISTEM
# ══════════════════════════════════════════════════════════════════
st.divider()
st.markdown("### ℹ️ Tentang Sistem")

tab1, tab2, tab3 = st.tabs(["📖 Cara Penggunaan", "🐠 Spesies Didukung", "⚙️ Teknologi"])

with tab1:
    st.markdown(f"""
    1. **Upload** foto ikan yang jelas dan terang
    2. **Pastikan** ikan terlihat penuh dalam frame
    3. **Klik** tombol *Analisis Gambar*
    4. **Lihat** hasil prediksi, confidence, dan informasi spesies
    5. **Riwayat** deteksi tersimpan otomatis selama sesi berlangsung

    > ⚠️ **Sistem hanya mendukung 3 spesies.**  
    > Gambar divalidasi melalui **pipeline 4 lapis** sebelum hasil final ditampilkan.
    """)

with tab2:
    for name, info in SPECIES_DB.items():
        if name == "ikan_lain":
            continue
        col_a, col_b = st.columns([1, 5])
        with col_a:
            st.markdown(f"## {info['emoji']}")
        with col_b:
            st.markdown(f"**{info['nama_lokal']}** — *{info['scientific']}*")
            st.markdown(info['desc'])
        st.divider()

with tab3:
    st.markdown(f"""
    | Komponen | Detail |
    |---|---|
    | 🧠 Model Gate | **Fish_Mix.h5** — CNN MobileNetV2, 4 kelas (3 spesies + ikan_lain) |
    | 🧠 Model Classifier | **model_ikan.h5** — CNN MobileNetV2, 3 kelas spesies |
    | 🛡️ Lapis 1 — ImageNet Gate | MobileNetV2 ImageNet — verifikasi semantik, **selalu jalan pertama** |
    | 🛡️ Lapis 2 — Visual Check | Brightness · Saturasi · Edge Density · Color Dominance *(dilewati jika ImageNet conf ≥ {GATE_BYPASS_THRESHOLD})* |
    | 🛡️ Lapis 3 — Fish_Mix Gate | **Fish_Mix.h5**: konfirmasi ikan target vs ikan_lain |
    | 🛡️ Lapis 4 — Classifier | **model_ikan.h5**: spesies final + threshold adaptif (longgar/ketat) |
    | 🎯 Threshold Ketat | Confidence ≥ **{CONFIDENCE_THRESHOLD:.0f}%** · Entropy ≤ **{ENTROPY_RATIO_THRESHOLD}** *(tanpa ImageNet)* |
    | 🎯 Threshold Longgar | Confidence ≥ **{CONFIDENCE_THRESHOLD_RELAXED:.0f}%** · Entropy ≤ **{ENTROPY_RATIO_THRESHOLD_RELAXED}** *(ImageNet aktif)* |
    | 📐 Input Size | 224 × 224 piksel |
    | 🏷️ Jumlah Kelas | 3 Spesies Ikan + 1 Kelas Lain |
    | 🔄 Preprocessing | `preprocess_input` MobileNetV2 |
    | 🐍 Backend | Python · TensorFlow · Streamlit |
    | 📁 File Model | `{MODEL_PATH_MIX}` + `{MODEL_PATH_IKAN}` |
    """)