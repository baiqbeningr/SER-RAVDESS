import os
import tempfile
import html
import joblib
import librosa
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from scipy.spatial.distance import cdist

# ----------------------------------------------------------
# KONFIGURASI HALAMAN
# ----------------------------------------------------------
st.set_page_config(
    page_title="Speech Emotion Recognition — RAVDESS",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------
# KONSTANTA EMOSI & ANIMASI
# ----------------------------------------------------------
EMOTION_META = {
    "neutral": {
        "emoji": "😐",
        "label_id": "Netral",
        "anim": "emo-float",
        "color": "#64748b",
        "desc": "Nada bicara stabil, datar, dan tanpa lonjakan energi yang mencolok.",
    },
    "calm": {
        "emoji": "😌",
        "label_id": "Tenang",
        "anim": "emo-breathe",
        "color": "#0d9488",
        "desc": "Tempo pelan, lembut, dan ritme suara terasa rileks serta terkendali.",
    },
    "happy": {
        "emoji": "😄",
        "label_id": "Bahagia",
        "anim": "emo-bounce",
        "color": "#f59e0b",
        "desc": "Intonasi ceria, berenergi cukup tinggi, dan artikulasi terasa lebih terang.",
    },
    "sad": {
        "emoji": "😢",
        "label_id": "Sedih",
        "anim": "emo-sway",
        "color": "#3b82f6",
        "desc": "Energi suara melemah, tempo melambat, dan nada cenderung menurun.",
    },
    "angry": {
        "emoji": "😠",
        "label_id": "Marah",
        "anim": "emo-shake",
        "color": "#ef4444",
        "desc": "Volume dan energi akustik tinggi dengan tempo bicara yang lebih cepat dan tegas.",
    },
    "fearful": {
        "emoji": "😨",
        "label_id": "Takut",
        "anim": "emo-tremble",
        "color": "#8b5cf6",
        "desc": "Suara cenderung bergetar dengan intonasi tinggi dan ritme agak terburu-buru.",
    },
    "disgusted": {
        "emoji": "🤢",
        "label_id": "Jijik",
        "anim": "emo-wobble",
        "color": "#10b981",
        "desc": "Penekanan vokal yang khas dengan warna spektral tajam di beberapa suku kata.",
    },
    "surprised": {
        "emoji": "😲",
        "label_id": "Terkejut",
        "anim": "emo-pop",
        "color": "#ec4899",
        "desc": "Lonjakan nada mendadak di awal/tengah ucapan dengan dinamika yang kontras.",
    },
}

# Penjelasan tiap koefisien MFCC (1 - 13) & statistik agregasinya
MFCC_COEF_INFO = {
    1: (
        "Energi Spektral & Kenyaringan Dasar",
        "Mewakili energi total dan kekuatan sinyal suara secara keseluruhan. Sangat sensitif untuk membedakan emosi berenergi tinggi (seperti marah/bahagia) melawan emosi berenergi rendah (sedih/tenang).",
    ),
    2: (
        "Keseimbangan Frekuensi Rendah vs Tinggi (Spectral Slope)",
        "Menggambarkan perbandingan energi nada rendah dan tinggi (kecerahan/kehangatan suara). Suara tegang atau marah cenderung punya energi frekuensi tinggi lebih besar dibanding suara tenang.",
    ),
    3: (
        "Kontur Spektral & Bentuk Saluran Vokal",
        "Menangkap lengkungan spektrum utama yang dipengaruhi posisi lidah dan bukaan mulut saat berbicara dengan ekspresi tertentu.",
    ),
    4: (
        "Struktur Formant Menengah",
        "Merekam resonansi vokal tingkat menengah yang berubah ketika intonasi ditekan, dinaikkan, atau ditarik lebih panjang.",
    ),
    5: (
        "Warna Suara (Timbre) Inti",
        "Membantu membedakan kekhasan warna vokal saat penutur mengekspresikan ketegangan, kehangatan, atau ketidaksukaan.",
    ),
    6: (
        "Detail Resonansi & Ketajaman Artikulasi",
        "Menangkap perubahan halus pada kejelasan pengucapan konsonan dan transisi antar suku kata.",
    ),
    7: (
        "Tekstur Harmonik Menengah-Tinggi",
        "Mencerminkan variasi harmonik pita suara, berguna mendeteksi perubahan karakter suara pada emosi tajam seperti jijik atau terkejut.",
    ),
    8: (
        "Fluktuasi Kualitas Vokal",
        "Sensitif terhadap kekasaran atau kelembutan aliran udara saat pita suara bergetar.",
    ),
    9: (
        "Nuansa Spektral Halus (High-Order Cepstrum)",
        "Menangkap pola spektrum yang lebih rapat, membantu membedakan emosi dengan energi mirip (misalnya bahagia vs terkejut).",
    ),
    10: (
        "Karakter Getaran & Ketegangan Pita Suara",
        "Berkaitan dengan perubahan mikro pada ketegangan laring, sering muncul pada emosi takut atau marah.",
    ),
    11: (
        "Detail Mikro Tekstur Akustik",
        "Menangkap variasi halus spektrum frekuensi tinggi yang memperkaya pemisahan antar kelas di Random Forest.",
    ),
    12: (
        "Harmonik Halus Tingkat Lanjut",
        "Merekam ciri detail resonansi kecil yang melengkapi profil timbre tiap emosi.",
    ),
    13: (
        "Variasi Spektral Paling Halus",
        "Koefisien tertinggi dari 13 MFCC yang menangkap fluktuasi detail terakhir pada karakter bunyi ucapan.",
    ),
}

MFCC_STAT_INFO = {
    "mean": (
        "Rata-rata (Mean)",
        "#6366f1",
        "Menunjukkan level umum koefisien ini sepanjang kalimat. Cocok menangkap 'suasana dasar' suara dari awal hingga akhir.",
    ),
    "std": (
        "Simpangan Baku (Std)",
        "#14b8a6",
        "Mengukur seberapa naik-turun atau dinamis perubahan suara. Nilai tinggi menandakan intonasi ekspresif, sedangkan rendah cenderung datar.",
    ),
    "min": (
        "Nilai Minimum (Min)",
        "#f59e0b",
        "Menangkap titik terendah/paling lembut sepanjang ucapan, berguna melihat jeda pelan atau penurunan nada.",
    ),
    "max": (
        "Nilai Maksimum (Max)",
        "#ec4899",
        "Menangkap puncak intensitas tertinggi dalam rekaman, misalnya teriakan atau penekanan kata yang kuat.",
    ),
}

ARTIFACT_FILE = "ser_artifacts.joblib"
KAGGLE_URL = "https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio"


# ----------------------------------------------------------
# CUSTOM CSS (ADAPTIF LIGHT & DARK MODE + ANIMASI)
# ----------------------------------------------------------
CUSTOM_CSS = """
<style>
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes gradientShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes eqBounce {
    0%, 100% { transform: scaleY(0.25); opacity: 0.65; }
    50%      { transform: scaleY(1.0);  opacity: 1; }
}
@keyframes emo-bounce {
    0%, 100% { transform: translateY(0) scale(1); }
    40%      { transform: translateY(-12px) scale(1.12); }
    60%      { transform: translateY(-6px) scale(1.06); }
}
@keyframes emo-shake {
    0%, 100% { transform: translateX(0) rotate(0deg); }
    20%      { transform: translateX(-6px) rotate(-6deg); }
    40%      { transform: translateX(6px) rotate(6deg); }
    60%      { transform: translateX(-5px) rotate(-4deg); }
    80%      { transform: translateX(5px) rotate(4deg); }
}
@keyframes emo-sway {
    0%, 100% { transform: rotate(-6deg) translateY(0); }
    50%      { transform: rotate(6deg) translateY(4px); }
}
@keyframes emo-breathe {
    0%, 100% { transform: scale(1); opacity: 0.92; }
    50%      { transform: scale(1.1); opacity: 1; }
}
@keyframes emo-tremble {
    0%, 100% { transform: translate(0, 0); }
    25%      { transform: translate(-3px, 2px); }
    50%      { transform: translate(3px, -2px); }
    75%      { transform: translate(-2px, -2px); }
}
@keyframes emo-wobble {
    0%, 100% { transform: rotate(0deg) scale(1); }
    30%      { transform: rotate(-12deg) scale(1.08); }
    70%      { transform: rotate(10deg) scale(0.96); }
}
@keyframes emo-pop {
    0%, 100% { transform: scale(1); }
    35%      { transform: scale(1.22); }
    65%      { transform: scale(0.95); }
}
@keyframes emo-float {
    0%, 100% { transform: translateY(0px); }
    50%      { transform: translateY(-7px); }
}

/* Latar halus yang selaras dengan header untuk Light & Dark Mode */
.stApp {
    background-image:
        radial-gradient(circle at 12% 8%, rgba(99, 102, 241, 0.10), transparent 36%),
        radial-gradient(circle at 88% 14%, rgba(20, 184, 166, 0.10), transparent 38%),
        radial-gradient(circle at 50% 92%, rgba(139, 92, 246, 0.07), transparent 40%);
    background-attachment: fixed;
}

/* Animasi masuk halus untuk chart dan blok utama */
.stPlotlyChart, .ser-fade {
    animation: fadeSlideUp 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
}

/* Hero Banner Gradient (selalu kontras di Light & Dark Mode) */
.hero-banner {
    background: linear-gradient(135deg, #1e1b4b 0%, #3730a3 38%, #0f766e 82%, #115e59 100%);
    background-size: 200% 200%;
    animation: gradientShift 12s ease infinite, fadeSlideUp 0.6s ease both;
    border-radius: 22px;
    padding: 26px 32px;
    margin-bottom: 20px;
    color: #ffffff;
    box-shadow: 0 16px 36px rgba(30, 27, 75, 0.25);
    border: 1px solid rgba(255, 255, 255, 0.16);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 24px;
    flex-wrap: wrap;
}
.hero-left {
    flex: 1 1 380px;
}
.hero-pill {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.24);
    color: #e0f2fe;
    font-size: 0.80rem;
    font-weight: 600;
    padding: 5px 14px;
    border-radius: 999px;
    margin-bottom: 10px;
    letter-spacing: 0.3px;
}
.hero-title {
    margin: 0;
    font-size: clamp(1.75rem, 3.2vw, 2.55rem);
    font-weight: 800;
    line-height: 1.15;
    color: #ffffff !important;
}
.hero-sub {
    margin: 10px 0 0 0;
    font-size: 0.98rem;
    line-height: 1.55;
    color: rgba(241, 245, 249, 0.92);
    max-width: 640px;
}
.hero-art {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: center;
}

/* Kartu Kaca Adaptif (Cocok Light & Dark Mode) */
.glass-card {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.08), rgba(20, 184, 166, 0.07));
    border: 1px solid rgba(99, 102, 241, 0.24);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    animation: fadeSlideUp 0.55s ease both;
}
.glass-card-teal {
    background: linear-gradient(135deg, rgba(20, 184, 166, 0.10), rgba(59, 130, 246, 0.06));
    border: 1px solid rgba(20, 184, 166, 0.30);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    animation: fadeSlideUp 0.55s ease both;
}
.glass-card-indigo {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.11), rgba(139, 92, 246, 0.06));
    border: 1px solid rgba(99, 102, 241, 0.30);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    animation: fadeSlideUp 0.55s ease both;
}

/* Kartu Hasil Emosi Beranimasi */
.emotion-result-card {
    border-radius: 18px;
    padding: 20px 22px;
    margin: 10px 0 14px 0;
    display: flex;
    align-items: center;
    gap: 18px;
    border: 1.5px solid rgba(255, 255, 255, 0.18);
    animation: fadeSlideUp 0.5s ease both;
}
.emotion-emoji-wrap {
    font-size: 3.3rem;
    line-height: 1;
    display: inline-block;
    filter: drop-shadow(0 6px 12px rgba(0, 0, 0, 0.18));
}
.emo-bounce  { animation: emo-bounce 1.2s ease-in-out infinite; }
.emo-shake   { animation: emo-shake 0.7s ease-in-out infinite; }
.emo-sway    { animation: emo-sway 2.2s ease-in-out infinite; }
.emo-breathe { animation: emo-breathe 2.6s ease-in-out infinite; }
.emo-tremble { animation: emo-tremble 0.35s linear infinite; }
.emo-wobble  { animation: emo-wobble 1.6s ease-in-out infinite; }
.emo-pop     { animation: emo-pop 1.1s ease-in-out infinite; }
.emo-float   { animation: emo-float 2.4s ease-in-out infinite; }

/* Animasi Loading Equalizer */
.loader-box {
    background: linear-gradient(135deg, rgba(55, 48, 163, 0.14), rgba(15, 118, 110, 0.14));
    border: 1px solid rgba(99, 102, 241, 0.30);
    border-radius: 16px;
    padding: 20px 24px;
    display: flex;
    align-items: center;
    gap: 18px;
    margin: 12px 0;
}
.eq-bars {
    display: flex;
    align-items: flex-end;
    gap: 5px;
    height: 34px;
}
.eq-bar {
    width: 6px;
    height: 32px;
    border-radius: 6px;
    background: linear-gradient(180deg, #14b8a6, #6366f1);
    transform-origin: bottom;
    animation: eqBounce 0.9s ease-in-out infinite;
}
.eq-bar:nth-child(2) { animation-delay: 0.15s; }
.eq-bar:nth-child(3) { animation-delay: 0.30s; }
.eq-bar:nth-child(4) { animation-delay: 0.45s; }
.eq-bar:nth-child(5) { animation-delay: 0.60s; }

/* Heading Besar + Subjudul Kecil di Tab Evaluasi */
.eval-big-title {
    font-size: clamp(1.7rem, 2.8vw, 2.3rem);
    font-weight: 800;
    margin: 4px 0 2px 0;
    background: linear-gradient(90deg, #6366f1, #14b8a6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.2;
}
.eval-small-sub {
    font-size: 0.88rem;
    opacity: 0.72;
    margin: 0 0 18px 0;
    font-weight: 500;
    letter-spacing: 0.3px;
}

/* Styling Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 8px 16px;
    font-weight: 600;
}

/* Tombol Link Kaggle */
.kaggle-btn {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: linear-gradient(135deg, #20beff, #3730a3);
    color: #ffffff !important;
    text-decoration: none !important;
    font-weight: 700;
    font-size: 0.92rem;
    padding: 10px 18px;
    border-radius: 12px;
    box-shadow: 0 6px 18px rgba(32, 190, 255, 0.28);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.kaggle-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(55, 48, 163, 0.38);
}

/* Sidebar Gradient Accent */
section[data-testid="stSidebar"] {
    background-image: linear-gradient(180deg, rgba(55, 48, 163, 0.08) 0%, rgba(15, 118, 110, 0.06) 100%);
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ----------------------------------------------------------
# ILUSTRASI SVG (1. ANIMASI HEADER, 2. ILUSTRASI POLOS TAB 3)
# ----------------------------------------------------------
HERO_RECORDING_SVG = """
<svg width="205" height="145" viewBox="0 0 220 155" fill="none" xmlns="http://www.w3.org/2000/svg">
  <style>
    .wave-1 { animation: wPulse 1.4s ease-in-out infinite; transform-origin: 145px 62px; }
    .wave-2 { animation: wPulse 1.4s ease-in-out 0.25s infinite; transform-origin: 145px 62px; }
    .wave-3 { animation: wPulse 1.4s ease-in-out 0.50s infinite; transform-origin: 145px 62px; }
    .rec-dot { animation: dotBlink 1.1s ease-in-out infinite; }
    .head-bob { animation: headBob 2.6s ease-in-out infinite; transform-origin: 76px 56px; }
    .eq-b1 { animation: barMove 0.8s ease-in-out infinite; transform-origin: 170px 128px; }
    .eq-b2 { animation: barMove 0.8s ease-in-out 0.15s infinite; transform-origin: 180px 128px; }
    .eq-b3 { animation: barMove 0.8s ease-in-out 0.30s infinite; transform-origin: 190px 128px; }
    .eq-b4 { animation: barMove 0.8s ease-in-out 0.45s infinite; transform-origin: 200px 128px; }
    @keyframes wPulse { 0%, 100% { opacity: 0.25; transform: scale(0.92); } 50% { opacity: 1; transform: scale(1.06); } }
    @keyframes dotBlink { 0%, 100% { opacity: 1; } 50% { opacity: 0.2; } }
    @keyframes headBob { 0%, 100% { transform: rotate(0deg); } 50% { transform: rotate(2.5deg); } }
    @keyframes barMove { 0%, 100% { transform: scaleY(0.35); } 50% { transform: scaleY(1); } }
  </style>
  <!-- Background Glow -->
  <circle cx="82" cy="76" r="58" fill="rgba(255,255,255,0.10)"/>
  <circle cx="155" cy="64" r="38" fill="rgba(45,212,191,0.14)"/>

  <!-- Badge REC -->
  <rect x="138" y="14" width="60" height="22" rx="11" fill="rgba(15,23,42,0.55)" stroke="rgba(255,255,255,0.28)"/>
  <circle class="rec-dot" cx="152" cy="25" r="4.5" fill="#fb7185"/>
  <text x="162" y="29" fill="#ffffff" font-size="10.5" font-weight="700" font-family="sans-serif">REC</text>

  <!-- Karakter Orang Berbicara -->
  <g class="head-bob">
    <!-- Rambut & Kepala -->
    <circle cx="76" cy="52" r="21" fill="#fde68a"/>
    <path d="M55 49C55 34 65 26 78 26C91 26 98 34 97 46C91 40 81 38 71 40C63 42 58 46 55 49Z" fill="#1e1b4b"/>
    <!-- Headphone -->
    <path d="M54 52C54 36 64 24 76 24C88 24 98 36 98 52" stroke="#5eead4" stroke-width="4.5" stroke-linecap="round"/>
    <rect x="49" y="46" width="9" height="17" rx="4.5" fill="#2dd4bf"/>
    <rect x="93" y="46" width="9" height="17" rx="4.5" fill="#2dd4bf"/>
    <!-- Wajah -->
    <circle cx="84" cy="51" r="2.2" fill="#1e1b4b"/>
    <path d="M84 59C87 59 90 61 90 63C88 65 84 65 82 63" stroke="#1e1b4b" stroke-width="2" stroke-linecap="round"/>
  </g>

  <!-- Tubuh / Hoodie -->
  <path d="M42 135C44 102 58 84 76 84C94 84 108 102 110 135H42Z" fill="#6366f1"/>
  <path d="M65 86L76 99L87 86" stroke="#c7d2fe" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- Meja -->
  <rect x="24" y="133" width="176" height="8" rx="4" fill="rgba(255,255,255,0.28)"/>

  <!-- Mikrofon Studio -->
  <rect x="129" y="55" width="17" height="31" rx="8.5" fill="#f8fafc" stroke="#2dd4bf" stroke-width="2.5"/>
  <line x1="133" y1="65" x2="142" y2="65" stroke="#6366f1" stroke-width="2" stroke-linecap="round"/>
  <line x1="133" y1="71" x2="142" y2="71" stroke="#6366f1" stroke-width="2" stroke-linecap="round"/>
  <line x1="133" y1="77" x2="142" y2="77" stroke="#6366f1" stroke-width="2" stroke-linecap="round"/>
  <path d="M123 76C123 86 129 93 137.5 93C146 93 152 86 152 76" stroke="#e2e8f0" stroke-width="2.8" stroke-linecap="round"/>
  <line x1="137.5" y1="93" x2="137.5" y2="133" stroke="#e2e8f0" stroke-width="3.2"/>
  <rect x="123" y="128" width="29" height="6" rx="3" fill="#e2e8f0"/>

  <!-- Gelombang Suara Beranimasi -->
  <path class="wave-1" d="M107 56C112 60 112 68 107 72" stroke="#5eead4" stroke-width="2.6" stroke-linecap="round"/>
  <path class="wave-2" d="M114 50C122 57 122 71 114 78" stroke="#a5b4fc" stroke-width="2.6" stroke-linecap="round"/>
  <path class="wave-3" d="M156 54C165 60 165 74 156 80" stroke="#5eead4" stroke-width="2.6" stroke-linecap="round"/>

  <!-- Equalizer Kecil -->
  <rect class="eq-b1" x="167" y="102" width="5.5" height="26" rx="2.75" fill="#5eead4"/>
  <rect class="eq-b2" x="177" y="94"  width="5.5" height="34" rx="2.75" fill="#a5b4fc"/>
  <rect class="eq-b3" x="187" y="106" width="5.5" height="22" rx="2.75" fill="#38bdf8"/>
  <rect class="eq-b4" x="197" y="98"  width="5.5" height="30" rx="2.75" fill="#5eead4"/>
</svg>
"""

CLEAN_FLAT_RECORDING_SVG = """
<div style="display:flex; justify-content:center; align-items:center; padding:10px;">
<svg width="240" height="175" viewBox="0 0 240 175" fill="none" xmlns="http://www.w3.org/2000/svg">
  <!-- Lingkaran Latar Polos -->
  <circle cx="120" cy="88" r="74" fill="rgba(99,102,241,0.10)"/>
  <!-- Orang Minimalis Polos -->
  <circle cx="88" cy="60" r="20" fill="#a5b4fc"/>
  <path d="M54 140C56 108 69 90 88 90C107 90 120 108 122 140H54Z" fill="#6366f1"/>
  <!-- Headphone Polos -->
  <path d="M67 60C67 45 76 34 88 34C100 34 109 45 109 60" stroke="#14b8a6" stroke-width="4" stroke-linecap="round"/>
  <rect x="63" y="54" width="7" height="15" rx="3.5" fill="#14b8a6"/>
  <rect x="106" y="54" width="7" height="15" rx="3.5" fill="#14b8a6"/>
  <!-- Gelombang Polos -->
  <path d="M119 62C124 66 124 74 119 78" stroke="#14b8a6" stroke-width="3" stroke-linecap="round"/>
  <path d="M128 55C136 63 136 77 128 85" stroke="#6366f1" stroke-width="3" stroke-linecap="round"/>
  <!-- Mikrofon Polos -->
  <rect x="148" y="52" width="18" height="34" rx="9" fill="#14b8a6"/>
  <path d="M141 75C141 86 148 94 157 94C166 94 173 86 173 75" stroke="#64748b" stroke-width="3" stroke-linecap="round"/>
  <line x1="157" y1="94" x2="157" y2="140" stroke="#64748b" stroke-width="3.5"/>
  <rect x="142" y="136" width="30" height="6" rx="3" fill="#64748b"/>
  <!-- Garis Meja Polos -->
  <rect x="38" y="140" width="164" height="6" rx="3" fill="rgba(100,116,139,0.45)"/>
</svg>
</div>
"""


# ----------------------------------------------------------
# KOMPONEN ANGKA ROLLING (COUNT-UP ANIMATION)
# ----------------------------------------------------------
def render_rolling_cards(cards_data: list, height: int = 145):
    """
    Menampilkan deretan kartu metrik dengan animasi angka yang bergulir naik (count-up).
    cards_data: list of dict {title, value, suffix, decimals, subtext, badge, gradient}
    """
    cards_html = []
    for idx, c in enumerate(cards_data):
        val = float(c["value"])
        dec = int(c.get("decimals", 2))
        suffix = html.escape(str(c.get("suffix", "")))
        title = html.escape(str(c["title"]))
        subtext = html.escape(str(c.get("subtext", "")))
        badge = html.escape(str(c.get("badge", "")))
        grad = c.get(
            "gradient",
            "linear-gradient(135deg, #1e1b4b 0%, #3730a3 55%, #0f766e 100%)",
        )
        badge_html = (
            f'<span class="rc-badge">{badge}</span>' if badge else ""
        )
        cards_html.append(
            f"""
            <div class="rc-card" style="background:{grad}; animation-delay:{idx * 0.10}s;">
                <div class="rc-top">
                    <span class="rc-title">{title}</span>
                    {badge_html}
                </div>
                <div class="rc-val" data-target="{val}" data-decimals="{dec}" data-suffix="{suffix}">0{suffix}</div>
                <div class="rc-sub">{subtext}</div>
            </div>
            """
        )

    n_cols = max(1, len(cards_data))
    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * {{ box-sizing: border-box; font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }}
      body {{ margin: 0; padding: 2px; background: transparent; overflow: hidden; }}
      .rc-grid {{
          display: grid;
          grid-template-columns: repeat({n_cols}, minmax(0, 1fr));
          gap: 14px;
          width: 100%;
      }}
      @media (max-width: 680px) {{
          .rc-grid {{ grid-template-columns: 1fr; }}
      }}
      .rc-card {{
          border-radius: 16px;
          padding: 16px 18px;
          color: #ffffff;
          border: 1px solid rgba(255,255,255,0.18);
          box-shadow: 0 10px 24px rgba(15, 23, 42, 0.20);
          opacity: 0;
          transform: translateY(10px);
          animation: rcEnter 0.55s cubic-bezier(0.22, 1, 0.36, 1) forwards;
      }}
      @keyframes rcEnter {{
          to {{ opacity: 1; transform: translateY(0); }}
      }}
      .rc-top {{
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
          margin-bottom: 8px;
      }}
      .rc-title {{
          font-size: 0.84rem;
          font-weight: 600;
          color: rgba(241, 245, 249, 0.90);
      }}
      .rc-badge {{
          font-size: 0.70rem;
          font-weight: 700;
          padding: 3px 9px;
          border-radius: 999px;
          background: rgba(255,255,255,0.20);
          color: #ffffff;
          white-space: nowrap;
      }}
      .rc-val {{
          font-size: 1.95rem;
          font-weight: 800;
          letter-spacing: -0.5px;
          line-height: 1.15;
          margin-bottom: 6px;
      }}
      .rc-sub {{
          font-size: 0.80rem;
          color: rgba(226, 232, 240, 0.88);
      }}
    </style>
    </head>
    <body>
      <div class="rc-grid">
        {''.join(cards_html)}
      </div>
      <script>
        function animateValue(el, duration) {{
            const target = parseFloat(el.dataset.target);
            const decimals = parseInt(el.dataset.decimals, 10);
            const suffix = el.dataset.suffix || "";
            const start = performance.now();
            function tick(now) {{
                const progress = Math.min((now - start) / duration, 1);
                const eased = 1 - Math.pow(1 - progress, 3);
                const current = target * eased;
                el.textContent = current.toFixed(decimals) + suffix;
                if (progress < 1) {{
                    requestAnimationFrame(tick);
                }} else {{
                    el.textContent = target.toFixed(decimals) + suffix;
                }}
            }}
            requestAnimationFrame(tick);
        }}
        document.querySelectorAll('.rc-val').forEach((el, idx) => {{
            setTimeout(() => animateValue(el, 1150), idx * 120);
        }});
      </script>
    </body>
    </html>
    """
    components.html(full_html, height=height)


def render_loader(placeholder, title: str, subtitle: str):
    placeholder.markdown(
        f"""
        <div class="loader-box">
            <div class="eq-bars">
                <div class="eq-bar"></div>
                <div class="eq-bar"></div>
                <div class="eq-bar"></div>
                <div class="eq-bar"></div>
                <div class="eq-bar"></div>
            </div>
            <div>
                <div style="font-weight:700; font-size:0.98rem;">{title}</div>
                <div style="font-size:0.86rem; opacity:0.82;">{subtitle}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_emotion_banner(model_title: str, emotion_key: str, extra_text: str):
    meta = EMOTION_META.get(
        emotion_key,
        {"emoji": "🎙️", "label_id": emotion_key, "anim": "emo-float", "color": "#6366f1", "desc": ""},
    )
    bg_rgba = meta["color"]
    st.markdown(
        f"""
        <div class="emotion-result-card" style="background: linear-gradient(135deg, {bg_rgba}26, rgba(30,27,75,0.14)); border-color: {bg_rgba}66;">
            <span class="emotion-emoji-wrap {meta['anim']}">{meta['emoji']}</span>
            <div>
                <div style="font-size:0.80rem; font-weight:700; text-transform:uppercase; letter-spacing:0.6px; opacity:0.82;">
                    {model_title}
                </div>
                <div style="font-size:1.55rem; font-weight:800; line-height:1.2; margin:2px 0;">
                    {emotion_key.upper()} · {meta['label_id']}
                </div>
                <div style="font-size:0.88rem; opacity:0.90; margin-bottom:4px;">{extra_text}</div>
                <div style="font-size:0.82rem; opacity:0.76;">{meta['desc']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def explain_mfcc_feature(feat_name: str, importance_val: float, rank_num: int):
    """Mengurai nama fitur seperti 'mfcc1_mean' menjadi penjelasan informatif."""
    parts = feat_name.split("_")
    coef_num = int(parts[0].replace("mfcc", "")) if parts[0].startswith("mfcc") else 1
    stat_key = parts[1] if len(parts) > 1 else "mean"

    coef_title, coef_desc = MFCC_COEF_INFO.get(
        coef_num,
        (f"Koefisien MFCC-{coef_num}", "Mewakili karakteristik spektral suara pada rentang frekuensi terkait."),
    )
    stat_title, stat_color, stat_desc = MFCC_STAT_INFO.get(
        stat_key,
        (stat_key.upper(), "#6366f1", "Ringkasan statistik dari nilai koefisien MFCC."),
    )
    return {
        "feat_name": feat_name,
        "rank": rank_num,
        "importance": importance_val,
        "coef_num": coef_num,
        "coef_title": coef_title,
        "coef_desc": coef_desc,
        "stat_key": stat_key,
        "stat_title": stat_title,
        "stat_color": stat_color,
        "stat_desc": stat_desc,
    }


# ----------------------------------------------------------
# FUNGSI LOAD ARTEFAK & ALGORITMA (SESUAI NOTEBOOK)
# ----------------------------------------------------------
@st.cache_resource
def load_artifacts(path: str):
    return joblib.load(path)


def extract_audio_and_mfcc(audio_bytes: bytes, suffix: str, target_sr: int, n_mfcc: int):
    """Membaca audio, memotong bagian hening (trim), dan mengekstrak MFCC (frame x 13)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        y_audio, sr = librosa.load(tmp_path, sr=target_sr)
        y_trimmed, _ = librosa.effects.trim(y_audio, top_db=30)
        if len(y_trimmed) == 0:
            y_trimmed = y_audio
        mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=n_mfcc).T.astype(np.float32)
        return y_audio, y_trimmed, sr, mfcc
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def ringkas_fitur_single(mfcc: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standarisasi & agregasi 4 statistik (mean, std, min, max) -> 52 fitur untuk Random Forest."""
    s = (mfcc - mean) / std
    feat = np.concatenate([s.mean(axis=0), s.std(axis=0), s.min(axis=0), s.max(axis=0)])
    return feat.astype(np.float32).reshape(1, -1)


def dtw_distance(x: np.ndarray, y: np.ndarray, band: int = 25, return_path: bool = False):
    """Menghitung jarak DTW ternormalisasi (n + m) dengan jendela Sakoe-Chiba."""
    C = cdist(x, y, metric="euclidean")
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    D[0, 0] = 0.0

    for i in range(1, n + 1):
        lo, hi = 1, m
        if band is not None:
            c = int(round(i * m / n))
            lo, hi = max(1, c - band), min(m, c + band)
        for j in range(lo, hi + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])

    norm_dist = D[n, m] / (n + m)
    if not return_path:
        return float(norm_dist)

    i, j, path = n, m, [(n - 1, m - 1)]
    while (i, j) != (1, 1):
        langkah = [(i - 1, j - 1), (i - 1, j), (i, j - 1)]
        i, j = langkah[int(np.argmin([D[a, b] for a, b in langkah]))]
        path.append((i - 1, j - 1))

    return float(norm_dist), C, np.array(path[::-1])


def predict_dtw_knn(mfcc_raw: np.ndarray, X_refs: list, y_refs: np.ndarray, le, k: int = 9, band: int = 25):
    """Menerapkan CMN lalu memprediksi emosi dengan KNN berbasis jarak DTW."""
    q_cmn = mfcc_raw - mfcc_raw.mean(axis=0)
    dists = np.array(
        [dtw_distance(q_cmn, r.astype(np.float32), band=band) for r in X_refs],
        dtype=np.float32,
    )
    top_idx = np.argsort(dists)[:k]
    top_labels = y_refs[top_idx]
    top_dists = dists[top_idx]

    nilai_unik, hitungan = np.unique(top_labels, return_counts=True)
    pemenang_idx = nilai_unik[np.argmax(hitungan)]
    pred_label = le.inverse_transform([pemenang_idx])[0]

    nearest_ref = X_refs[top_idx[0]].astype(np.float32)
    nearest_dist, C_mat, path_mat = dtw_distance(q_cmn, nearest_ref, band=band, return_path=True)
    nearest_label = le.inverse_transform([y_refs[top_idx[0]]])[0]

    df_neighbors = pd.DataFrame({
        "Peringkat": range(1, k + 1),
        "Emosi Referensi": le.inverse_transform(top_labels),
        "Jarak DTW": np.round(top_dists, 4),
    })

    return pred_label, df_neighbors, (nearest_label, nearest_dist, C_mat, path_mat, len(q_cmn), len(nearest_ref))


def style_plotly(fig, height=340):
    """Tema Plotly bersih & transparan agar cocok di Light maupun Dark Mode."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=16, r=16, t=44, b=16),
        font=dict(family="Inter, sans-serif", size=12),
    )
    return fig


# ----------------------------------------------------------
# SESSION STATE UNTUK RIWAYAT FEEDBACK USER
# ----------------------------------------------------------
if "user_eval_log" not in st.session_state:
    st.session_state["user_eval_log"] = []
if "last_pred_upload" not in st.session_state:
    st.session_state["last_pred_upload"] = None
if "last_pred_record" not in st.session_state:
    st.session_state["last_pred_record"] = None


# ----------------------------------------------------------
# HEADER HERO BANNER
# ----------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-left">
            <div class="hero-pill">Analisis Data Statistik K · Dataset RAVDESS · MFCC · DTW+KNN & Random Forest</div>
            <h1 class="hero-title">🎙️ Speech Emotion Recognition</h1>
            <p class="hero-sub">
                Penasaran nada bicaramu kebaca marah, tenang, atau malah lagi sedih?
                Yuk unggah atau rekam suaramu langsung di sini, lalu bandingkan gimana
                <strong>DTW + KNN</strong> dan <strong>Random Forest</strong> menebak emosinya!
            </p>
        </div>
        <div class="hero-art">
            {HERO_RECORDING_SVG}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Cek ketersediaan artefak model
if not os.path.exists(ARTIFACT_FILE):
    st.error(
        f"Ups! File artefak model **`{ARTIFACT_FILE}`** belum ada di folder aplikasi ini.\n\n"
        "**Langkah cepat buat nyiapinnya:**\n"
        "1. Jalankan notebook `W11_ADS_SER_RAVDESS_Final.ipynb` sampai **Bagian 5**.\n"
        "2. Taruh file `ser_artifacts.joblib` di folder yang sama bareng `app.py`.\n"
        "3. Refresh halaman ini, dan aplikasi langsung siap dipakai!"
    )
    st.stop()

art = load_artifacts(ARTIFACT_FILE)
rf_model = art["rf_model"]
le = art["le"]
mean_train = art["mean"]
std_train = art["std"]
target_sr = art["target_sr"]
n_mfcc = art["n_mfcc"]
default_k = int(art.get("best_k", 9))
default_band = int(art.get("dtw_band", 25))
X_train_ts = art["X_train_ts"]
y_train_ts = art["y_train_ts"]
eval_summary = art.get("eval_summary", {})
nama_fitur = art.get(
    "nama_fitur",
    [f"mfcc{i+1}_{st_name}" for st_name in ["mean", "std", "min", "max"] for i in range(n_mfcc)],
)

# ----------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Pengaturan Model")
    mode_model = st.radio(
        "Mau pakai model yang mana?",
        ["Bandingkan Keduanya (RF & DTW+KNN)", "Random Forest (Cepat)", "DTW + KNN (Time-Series)"],
        index=0,
    )

    k_val = st.slider(
        "Jumlah Tetangga (k) untuk KNN-DTW",
        min_value=1,
        max_value=15,
        value=default_k,
        step=2,
        help="Jumlah rekaman referensi paling mirip yang ikut voting emosi.",
    )
    band_val = st.slider(
        "Jendela Sakoe-Chiba (band)",
        min_value=10,
        max_value=50,
        value=default_band,
        step=5,
        help="Membatasi kelonggaran geseran waktu di DTW supaya lebih cepat & nggak over-warping.",
    )

    st.divider()
    st.markdown("### 👥 Tim Penyusun")
    st.caption("Analisis Data Statistik K")
    st.markdown(
        """
        - **Fitriana Puji Setyowati** (`5003241072`)
        - **Baiq Bening Rahmawati** (`5003241094`)
        - **Zahwa Erinda Putri** (`5003241177`)
        """
    )

    if st.session_state["user_eval_log"]:
        st.divider()
        st.markdown(f"📝 **Uji Coba User Tersimpan:** `{len(st.session_state['user_eval_log'])} sampel`")


# ----------------------------------------------------------
# FUNGSI ANALISIS & PREDIKSI AUDIO (TAB 1)
# ----------------------------------------------------------
def render_audio_analysis(audio_bytes: bytes, audio_suffix: str, source_label: str, state_key: str):
    st.audio(audio_bytes)

    loader_slot = st.empty()
    render_loader(
        loader_slot,
        "Lagi ngebaca sinyal suaramu...",
        "Memotong bagian hening (silence trim) dan mengekstrak 13 koefisien MFCC.",
    )
    try:
        y_raw, y_trim, sr, mfcc_feat = extract_audio_and_mfcc(audio_bytes, audio_suffix, target_sr, n_mfcc)
    except Exception as e:
        loader_slot.empty()
        st.error(
            f"Waduh, file audionya belum bisa diproses: `{e}`\n\n"
            "Pastikan format audionya valid (`.wav` paling aman) dan `ffmpeg` sudah terpasang kalau pakai `.mp3`/`.ogg`."
        )
        return
    loader_slot.empty()

    # Rolling Cards Metrik Sinyal Audio
    render_rolling_cards(
        [
            {
                "title": "Durasi Awal",
                "value": len(y_raw) / sr,
                "decimals": 2,
                "suffix": " dtk",
                "subtext": "Total panjang audio masuk",
                "gradient": "linear-gradient(135deg, #1e1b4b, #3730a3)",
            },
            {
                "title": "Durasi Bersih (Trim)",
                "value": len(y_trim) / sr,
                "decimals": 2,
                "suffix": " dtk",
                "subtext": "Setelah jeda hening dipotong",
                "gradient": "linear-gradient(135deg, #312e81, #0f766e)",
            },
            {
                "title": "Jumlah Frame MFCC",
                "value": mfcc_feat.shape[0],
                "decimals": 0,
                "suffix": " frame",
                "subtext": f"{mfcc_feat.shape[1]} koefisien per frame",
                "gradient": "linear-gradient(135deg, #0f766e, #0d9488)",
            },
            {
                "title": "Sampling Rate",
                "value": sr / 1000.0,
                "decimals": 2,
                "suffix": " kHz",
                "subtext": f"{sr:,} sampel/detik",
                "gradient": "linear-gradient(135deg, #4338ca, #6366f1)",
            },
        ],
        height=138,
    )

    # Visualisasi Interaktif Waveform & MFCC (Plotly)
    c1, c2 = st.columns(2)
    with c1:
        step = max(1, len(y_trim) // 1800)
        t_axis = np.arange(0, len(y_trim), step) / sr
        y_plot = y_trim[::step]
        fig_w = go.Figure()
        fig_w.add_trace(
            go.Scatter(
                x=t_axis,
                y=y_plot,
                mode="lines",
                line=dict(color="#6366f1", width=1.4),
                fill="tozeroy",
                fillcolor="rgba(99, 102, 241, 0.14)",
                name="Amplitudo",
            )
        )
        fig_w.update_layout(
            title="Gelombang Suara Setelah Trim",
            xaxis_title="Waktu (detik)",
            yaxis_title="Amplitudo",
        )
        st.plotly_chart(style_plotly(fig_w, height=290), use_container_width=True)

    with c2:
        fig_m = px.imshow(
            mfcc_feat.T,
            origin="lower",
            aspect="auto",
            color_continuous_scale="Tealgrn",
            labels=dict(x="Frame Waktu", y="Koefisien MFCC", color="Nilai"),
            title=f"Pola MFCC ({mfcc_feat.shape[0]} frame × {mfcc_feat.shape[1]} koefisien)",
        )
        st.plotly_chart(style_plotly(fig_m, height=290), use_container_width=True)

    # Tombol Prediksi
    run_btn = st.button(
        "🔍 Tebak Emosi Sekarang!",
        type="primary",
        use_container_width=True,
        key=f"btn_predict_{state_key}",
    )

    if run_btn:
        show_rf = mode_model in ["Bandingkan Keduanya (RF & DTW+KNN)", "Random Forest (Cepat)"]
        show_dtw = mode_model in ["Bandingkan Keduanya (RF & DTW+KNN)", "DTW + KNN (Time-Series)"]

        res_payload = {
            "source": source_label,
            "audio_len_sec": round(len(y_trim) / sr, 2),
            "k_val": k_val,
            "band_val": band_val,
            "pred_rf": None,
            "probs_rf": None,
            "pred_dtw": None,
            "df_nb": None,
            "warp_info": None,
            "logged": False,
        }

        if show_rf:
            rf_loader = st.empty()
            render_loader(
                rf_loader,
                "Random Forest lagi ngitung 52 fitur statistik...",
                "Meringkas mean, std, min, dan max dari tiap koefisien MFCC.",
            )
            X_rf_input = ringkas_fitur_single(mfcc_feat, mean_train, std_train)
            probs = rf_model.predict_proba(X_rf_input)[0]
            pred_idx = int(np.argmax(probs))
            res_payload["pred_rf"] = le.inverse_transform([pred_idx])[0]
            res_payload["probs_rf"] = probs
            rf_loader.empty()

        if show_dtw:
            dtw_loader = st.empty()
            render_loader(
                dtw_loader,
                f"DTW + {k_val}-NN lagi nyocokin alur suaramu ke 960 template...",
                f"Menghitung jarak penyelarasan waktu dengan Sakoe-Chiba band={band_val}. Tunggu sebentar ya!",
            )
            pred_dtw, df_nb, warp_info = predict_dtw_knn(
                mfcc_feat, X_train_ts, y_train_ts, le, k=k_val, band=band_val
            )
            res_payload["pred_dtw"] = pred_dtw
            res_payload["df_nb"] = df_nb
            res_payload["warp_info"] = warp_info
            dtw_loader.empty()

        st.session_state[state_key] = res_payload

    # Tampilkan Hasil Prediksi Tersimpan (agar tidak hilang saat user input label asli)
    res = st.session_state.get(state_key)
    if res is not None:
        st.divider()
        show_rf = res["pred_rf"] is not None
        show_dtw = res["pred_dtw"] is not None
        cols_res = st.columns(2 if (show_rf and show_dtw) else 1)
        col_idx = 0

        if show_rf:
            with cols_res[col_idx]:
                pred_rf = res["pred_rf"]
                probs = res["probs_rf"]
                top_prob = float(np.max(probs)) * 100
                render_emotion_banner(
                    "🌲 Prediksi Random Forest (52 Fitur Agregat)",
                    pred_rf,
                    f"Tingkat keyakinan model: <strong>{top_prob:.1f}%</strong>",
                )

                df_prob = pd.DataFrame({
                    "Emosi": [f"{EMOTION_META[e]['emoji']} {e}" for e in le.classes_],
                    "raw_label": le.classes_,
                    "Probabilitas (%)": np.round(probs * 100, 2),
                }).sort_values("Probabilitas (%)", ascending=True)

                bar_colors = [EMOTION_META[e]["color"] for e in df_prob["raw_label"]]
                fig_p = go.Figure(
                    go.Bar(
                        x=df_prob["Probabilitas (%)"],
                        y=df_prob["Emosi"],
                        orientation="h",
                        marker_color=bar_colors,
                        text=[f"{v:.1f}%" for v in df_prob["Probabilitas (%)"]],
                        textposition="outside",
                    )
                )
                fig_p.update_layout(
                    title="Distribusi Probabilitas 8 Emosi (Random Forest)",
                    xaxis=dict(title="Probabilitas (%)", range=[0, 108]),
                    yaxis_title="",
                )
                st.plotly_chart(style_plotly(fig_p, height=340), use_container_width=True)
            col_idx += 1

        if show_dtw:
            with cols_res[col_idx]:
                pred_dtw = res["pred_dtw"]
                nearest_label, nearest_dist, C_mat, path_mat, len_q, len_r = res["warp_info"]
                render_emotion_banner(
                    f"📈 Prediksi {res['k_val']}-NN + DTW (Sakoe-Chiba={res['band_val']})",
                    pred_dtw,
                    f"Tetangga terdekat (1-NN): <strong>{nearest_label.upper()}</strong> · Jarak DTW: <strong>{nearest_dist:.2f}</strong>",
                )

                fig_dtw = go.Figure()
                fig_dtw.add_trace(
                    go.Heatmap(
                        z=C_mat,
                        colorscale="Blues_r",
                        showscale=True,
                        colorbar=dict(title="Biaya"),
                    )
                )
                fig_dtw.add_trace(
                    go.Scatter(
                        x=path_mat[:, 1],
                        y=path_mat[:, 0],
                        mode="lines",
                        line=dict(color="#f59e0b", width=3),
                        name=f"Jalur Warping ({nearest_dist:.2f})",
                    )
                )
                fig_dtw.update_layout(
                    title=f"Penyelarasan DTW vs Referensi Terdekat '{nearest_label}'",
                    xaxis_title=f"Frame Referensi ({len_r} frame)",
                    yaxis_title=f"Frame Audio Input ({len_q} frame)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                st.plotly_chart(style_plotly(fig_dtw, height=340), use_container_width=True)

                with st.expander(f"🔎 Intip {res['k_val']} Tetangga Terdekat versi DTW"):
                    st.dataframe(res["df_nb"], use_container_width=True, hide_index=True)

        # Status kesepakatan kedua model
        if show_rf and show_dtw:
            if res["pred_rf"] == res["pred_dtw"]:
                st.success(
                    f"✅ **Kompak!** Random Forest dan {res['k_val']}-NN DTW sama-sama menebak "
                    f"**{res['pred_rf'].upper()}** ({EMOTION_META[res['pred_rf']]['label_id']})."
                )
            else:
                st.warning(
                    f"⚖️ **Beda pendapat nih!** Random Forest menebak **{res['pred_rf'].upper()}** "
                    f"({EMOTION_META[res['pred_rf']]['label_id']}), sedangkan {res['k_val']}-NN DTW menebak "
                    f"**{res['pred_dtw'].upper()}** ({EMOTION_META[res['pred_dtw']]['label_id']})."
                )

        # Notes kenapa hasil bisa berbeda
        with st.expander("💡 Kenapa hasil tebakan kedua model (atau dengan suara aslimu) bisa berbeda?", expanded=False):
            st.markdown(
                """
                Wajar banget kalau hasil **Random Forest** dan **DTW + KNN** nggak selalu sama — atau kadang beda dari emosi yang kamu maksud. Ini beberapa penyebab utamanya:
                1. **Cara baca sinyal yang berbeda:** Random Forest cuma melihat **ringkasan statistik global** (*rata-rata, std, min, max*) sehingga tidak tahu urutan emosi di awal vs akhir kalimat. Sebaliknya, **DTW + KNN** menyelaraskan **alur waktu frame-per-frame**, jadi lebih peka terhadap perubahan tempo bicara.
                2. **Karakter energi emosi yang mirip:** Secara akustik, emosi berenergi rendah (*sad, calm, neutral*) dan emosi berenergi tinggi (*angry, happy, surprised*) sering punya pola frekuensi yang beririsan.
                3. **Perbedaan kondisi rekaman (*domain shift*):** Model dilatih pakai dataset **RAVDESS** (aktor profesional, bahasa Inggris, ruangan studio kedap suara). Kalau kamu merekam pakai mikrofon laptop/HP di ruangan yang ada *noise* atau berbahasa Indonesia, karakteristik spektralnya ikut bergeser.
                """
            )

        # --------------------------------------------------
        # INPUT LABEL SEBENARNYA DARI USER (LIVE ACCURACY TRACKER)
        # --------------------------------------------------
        st.markdown(
            """
            <div class="glass-card-teal">
                <div style="font-weight:700; font-size:1.05rem; margin-bottom:4px;">
                    🎯 Cek Akurasi dari Uji Cobamu Sendiri!
                </div>
                <div style="font-size:0.88rem; opacity:0.85;">
                    Kasih tahu emosi aslinya apa, supaya kita bisa hitung otomatis seberapa jitu kedua model ini dari kumpulan suara yang kamu coba.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fcol1, fcol2 = st.columns([3, 1.4])
        emotion_options = list(le.classes_)
        with fcol1:
            true_emo = st.selectbox(
                "Sebenarnya emosi asli dari audio tadi apa?",
                options=emotion_options,
                format_func=lambda e: f"{EMOTION_META[e]['emoji']} {e.capitalize()} ({EMOTION_META[e]['label_id']})",
                key=f"true_emo_{state_key}",
            )
        with fcol2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            save_fb = st.button(
                "💾 Catat & Hitung Akurasi",
                use_container_width=True,
                key=f"save_fb_{state_key}",
            )

        if save_fb:
            rf_ok = (res["pred_rf"] == true_emo) if res["pred_rf"] is not None else None
            dtw_ok = (res["pred_dtw"] == true_emo) if res["pred_dtw"] is not None else None
            st.session_state["user_eval_log"].append({
                "No": len(st.session_state["user_eval_log"]) + 1,
                "Sumber": res["source"],
                "Emosi Asli": true_emo,
                "Prediksi RF": res["pred_rf"] if res["pred_rf"] else "—",
                "RF Benar?": "✅" if rf_ok is True else ("❌" if rf_ok is False else "—"),
                "Prediksi DTW+KNN": res["pred_dtw"] if res["pred_dtw"] else "—",
                "DTW Benar?": "✅" if dtw_ok is True else ("❌" if dtw_ok is False else "—"),
                "_rf_ok": rf_ok,
                "_dtw_ok": dtw_ok,
            })
            st.toast("Sip! Jawabanmu sudah dicatat ke rekap akurasi.", icon="✅")


def render_user_accuracy_board():
    """Menampilkan kalkulasi akurasi live dari seluruh input feedback user."""
    logs = st.session_state["user_eval_log"]
    if not logs:
        return

    st.divider()
    st.markdown("### 🧮 Rekap Akurasi Live dari Uji Coba User")

    df_log = pd.DataFrame(logs)
    rf_valid = [r["_rf_ok"] for r in logs if r["_rf_ok"] is not None]
    dtw_valid = [r["_dtw_ok"] for r in logs if r["_dtw_ok"] is not None]

    acc_rf_u = (sum(rf_valid) / len(rf_valid) * 100) if rf_valid else 0.0
    acc_dtw_u = (sum(dtw_valid) / len(dtw_valid) * 100) if dtw_valid else 0.0

    cards = [
        {
            "title": "Total Audio Diuji User",
            "value": len(logs),
            "decimals": 0,
            "suffix": " audio",
            "subtext": "Akumulasi sesi ini",
            "gradient": "linear-gradient(135deg, #1e1b4b, #4338ca)",
        },
        {
            "title": "Akurasi Random Forest",
            "value": acc_rf_u,
            "decimals": 1,
            "suffix": "%",
            "subtext": f"{sum(rf_valid)}/{len(rf_valid)} tebakan benar" if rf_valid else "Belum diuji",
            "badge": "Live RF",
            "gradient": "linear-gradient(135deg, #0f766e, #14b8a6)",
        },
        {
            "title": "Akurasi DTW + KNN",
            "value": acc_dtw_u,
            "decimals": 1,
            "suffix": "%",
            "subtext": f"{sum(dtw_valid)}/{len(dtw_valid)} tebakan benar" if dtw_valid else "Belum diuji",
            "badge": "Live DTW",
            "gradient": "linear-gradient(135deg, #4338ca, #7c3aed)",
        },
    ]
    render_rolling_cards(cards, height=140)

    c_tbl, c_bar = st.columns([1.45, 1])
    with c_tbl:
        display_cols = ["No", "Sumber", "Emosi Asli", "Prediksi RF", "RF Benar?", "Prediksi DTW+KNN", "DTW Benar?"]
        st.dataframe(df_log[display_cols], use_container_width=True, hide_index=True)

    with c_bar:
        fig_u = go.Figure(
            go.Bar(
                x=["Random Forest", "DTW + KNN"],
                y=[round(acc_rf_u, 1), round(acc_dtw_u, 1)],
                marker_color=["#14b8a6", "#6366f1"],
                text=[f"{acc_rf_u:.1f}%", f"{acc_dtw_u:.1f}%"],
                textposition="outside",
            )
        )
        fig_u.update_layout(
            title="Akurasi Uji Coba User (%)",
            yaxis=dict(range=[0, 112], title="Akurasi (%)"),
        )
        st.plotly_chart(style_plotly(fig_u, height=270), use_container_width=True)

    if st.button("🗑️ Reset Riwayat Uji Coba", key="reset_user_log"):
        st.session_state["user_eval_log"] = []
        st.rerun()


# ----------------------------------------------------------
# TABS UTAMA
# ----------------------------------------------------------
tab_pred, tab_eval, tab_info = st.tabs([
    "🎧 Prediksi Emosi Audio",
    "📊 Evaluasi & Perbandingan Model",
    "ℹ️ Tentang Dataset & Metodologi",
])


# ==========================================================
# TAB 1: PREDIKSI EMOSI AUDIO
# ==========================================================
with tab_pred:
    sub_upload, sub_record = st.tabs(["📂 Unggah File Audio", "🎤 Rekam Suara Langsung"])

    with sub_upload:
        st.markdown("Punya file rekaman `.wav`, `.mp3`, atau `.ogg`? Unggah aja di bawah buat langsung kita analisis emosinya.")
        uploaded = st.file_uploader(
            "Pilih file audio",
            type=["wav", "mp3", "ogg"],
            key="uploader_audio",
        )
        if uploaded is not None:
            audio_bytes_up = uploaded.read()
            suffix_up = os.path.splitext(uploaded.name)[1] or ".wav"
            render_audio_analysis(audio_bytes_up, suffix_up, f"Upload ({uploaded.name})", "last_pred_upload")

    with sub_record:
        st.markdown(
            "Mau tes langsung pakai suaramu sendiri? Klik tombol mikrofon di bawah ya! "
            "**Tips biar makin oke:** rekam kalimat singkat 2–4 detik di tempat tenang dengan ekspresi nada yang jelas."
        )
        if hasattr(st, "audio_input"):
            recorded = st.audio_input("Klik ikon mikrofon buat mulai rekam", key="mic_audio")
            if recorded is not None:
                audio_bytes_rec = recorded.read()
                render_audio_analysis(audio_bytes_rec, ".wav", "Rekam Mikrofon", "last_pred_record")
        else:
            st.warning(
                "Fitur rekam langsung butuh **Streamlit >= 1.40.0**. "
                "Update dulu versi Streamlit-nya atau pakai tab **Unggah File Audio** di sebelah."
            )

    render_user_accuracy_board()


# ==========================================================
# TAB 2: EVALUASI & PERBANDINGAN MODEL
# ==========================================================
with tab_eval:
    st.markdown(
        """
        <div class="eval-big-title">Perbandingan Performa pada Data Uji</div>
        <div class="eval-small-sub">(240 Sampel · 4 Aktor Baru yang Belum Pernah Dilihat Model)</div>
        """,
        unsafe_allow_html=True,
    )

    if eval_summary:
        acc_1nn = float(eval_summary.get("acc_1nn", 0.0)) * 100
        f1_1nn = float(eval_summary.get("f1_1nn", 0.0)) * 100
        acc_dtw = float(eval_summary.get("acc_dtw", 0.0)) * 100
        f1_dtw = float(eval_summary.get("f1_dtw", 0.0)) * 100
        acc_rf = float(eval_summary.get("acc_rf", 0.0)) * 100
        f1_rf = float(eval_summary.get("f1_rf", 0.0)) * 100

        best_acc_label = "Random Forest" if acc_rf >= acc_dtw else f"{default_k}-NN + DTW"
        gain_dtw = acc_dtw - acc_1nn

        # 1. Rolling Metric Cards (Akurasi & Macro-F1)
        render_rolling_cards(
            [
                {
                    "title": "1-NN + DTW (Baseline)",
                    "value": acc_1nn,
                    "decimals": 2,
                    "suffix": "%",
                    "subtext": f"Macro-F1: {f1_1nn/100:.4f}" if f1_1nn > 0 else "Acuan awal template matching",
                    "badge": "Baseline",
                    "gradient": "linear-gradient(135deg, #334155, #475569)",
                },
                {
                    "title": f"{default_k}-NN + DTW (Tuned)",
                    "value": acc_dtw,
                    "decimals": 2,
                    "suffix": "%",
                    "subtext": f"Macro-F1: {f1_dtw/100:.4f} · Naik +{gain_dtw:.2f} pp vs 1-NN",
                    "badge": "Time-Series",
                    "gradient": "linear-gradient(135deg, #3730a3, #6366f1)",
                },
                {
                    "title": "Random Forest (Tuned)",
                    "value": acc_rf,
                    "decimals": 2,
                    "suffix": "%",
                    "subtext": f"Macro-F1: {f1_rf/100:.4f} · 52 fitur agregat MFCC",
                    "badge": "Tercepat" if best_acc_label != "Random Forest" else "🏆 Terbaik",
                    "gradient": "linear-gradient(135deg, #0f766e, #14b8a6)",
                },
            ],
            height=142,
        )

        # 2. Perbandingan Akurasi & Macro-F1 Lebih Menarik (Grouped Bar + Lollipop/Delta)
        st.markdown("#### 🎯 Duel Akurasi & Macro-F1 Antar Model")
        ev_c1, ev_c2 = st.columns([1.35, 1])

        model_names = ["1-NN + DTW", f"{default_k}-NN + DTW", "Random Forest"]
        with ev_c1:
            fig_duel = go.Figure()
            fig_duel.add_trace(
                go.Bar(
                    name="Akurasi Uji (%)",
                    x=model_names,
                    y=[round(acc_1nn, 2), round(acc_dtw, 2), round(acc_rf, 2)],
                    marker_color="#6366f1",
                    text=[f"{acc_1nn:.2f}%", f"{acc_dtw:.2f}%", f"{acc_rf:.2f}%"],
                    textposition="outside",
                )
            )
            fig_duel.add_trace(
                go.Bar(
                    name="Macro-F1 (×100)",
                    x=model_names,
                    y=[round(f1_1nn, 2), round(f1_dtw, 2), round(f1_rf, 2)],
                    marker_color="#14b8a6",
                    text=[f"{f1_1nn:.2f}" if f1_1nn > 0 else "N/A", f"{f1_dtw:.2f}", f"{f1_rf:.2f}"],
                    textposition="outside",
                )
            )
            fig_duel.add_hline(
                y=12.5,
                line_dash="dot",
                line_color="#f59e0b",
                annotation_text="Tebakan Acak 8 Kelas (12.5%)",
                annotation_position="top right",
            )
            fig_duel.update_layout(
                barmode="group",
                title="Perbandingan Akurasi & Macro-F1 terhadap Acuan Acak",
                yaxis=dict(title="Skor (%)", range=[0, max(acc_rf, acc_dtw, 60) + 18]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(style_plotly(fig_duel, height=360), use_container_width=True)

        with ev_c2:
            # Radar Chart Profil Karakteristik Model
            radar_cats = [
                "Akurasi Uji",
                "Macro-F1",
                "Kecepatan Inferensi",
                "Penyelarasan Tempo",
                "Interpretabilitas Fitur",
            ]
            fig_radar = go.Figure()
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=[acc_dtw, f1_dtw, 28, 95, 55, acc_dtw],
                    theta=radar_cats + [radar_cats[0]],
                    fill="toself",
                    name=f"{default_k}-NN + DTW",
                    line_color="#6366f1",
                    fillcolor="rgba(99, 102, 241, 0.25)",
                )
            )
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=[acc_rf, f1_rf, 96, 35, 92, acc_rf],
                    theta=radar_cats + [radar_cats[0]],
                    fill="toself",
                    name="Random Forest",
                    line_color="#14b8a6",
                    fillcolor="rgba(20, 184, 166, 0.25)",
                )
            )
            fig_radar.update_layout(
                title="Radar Karakteristik: DTW+KNN vs Random Forest",
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=True, range=[0, 100], showticklabels=False),
                ),
                legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
            )
            st.plotly_chart(style_plotly(fig_radar, height=360), use_container_width=True)

        # 3. Grafik Tambahan Evaluasi: Variasi Panjang Frame per Emosi & Kontribusi Jenis Statistik MFCC
        st.markdown("#### 🔎 Analisis Mendalam Fitur & Karakteristik Audio")
        ex_c1, ex_c2 = st.columns([1.25, 1])

        with ex_c1:
            # Boxplot panjang frame MFCC per emosi dari data latih
            df_dur = pd.DataFrame({
                "Emosi": le.inverse_transform(y_train_ts),
                "Jumlah Frame": [len(seq) for seq in X_train_ts],
            })
            fig_box = px.box(
                df_dur,
                x="Emosi",
                y="Jumlah Frame",
                color="Emosi",
                color_discrete_map={k: v["color"] for k, v in EMOTION_META.items()},
                title="Sebaran Durasi (Frame MFCC) Tiap Emosi — Alasan Pentingnya DTW",
            )
            fig_box.update_layout(showlegend=False, xaxis_title="", yaxis_title="Panjang Frame MFCC")
            st.plotly_chart(style_plotly(fig_box, height=350), use_container_width=True)

        with ex_c2:
            # Donut Chart Kontribusi Total Importance per Jenis Statistik (mean, std, min, max)
            imp_all = rf_model.feature_importances_
            stat_totals = {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
            for fname, val_imp in zip(nama_fitur, imp_all):
                sk = fname.split("_")[1] if "_" in fname else "mean"
                if sk in stat_totals:
                    stat_totals[sk] += float(val_imp)

            df_donut = pd.DataFrame({
                "Statistik": [MFCC_STAT_INFO[k][0] for k in stat_totals.keys()],
                "Total Importance (%)": [round(v * 100, 2) for v in stat_totals.values()],
                "Warna": [MFCC_STAT_INFO[k][1] for k in stat_totals.keys()],
            })
            fig_dn = go.Figure(
                go.Pie(
                    labels=df_donut["Statistik"],
                    values=df_donut["Total Importance (%)"],
                    hole=0.52,
                    marker=dict(colors=df_donut["Warna"]),
                    textinfo="label+percent",
                )
            )
            fig_dn.update_layout(
                title="Kontribusi Grup Statistik pada Random Forest",
                showlegend=False,
            )
            st.plotly_chart(style_plotly(fig_dn, height=350), use_container_width=True)

        # 4. 15 FITUR MFCC TERPENTING — BERWARNA & BISA DIKLIK!
        st.divider()
        st.markdown("#### 🌈 15 Fitur MFCC Terpenting (Random Forest) — Klik Batangnya untuk Detail!")
        st.caption(
            "Warna batang membedakan jenis statistiknya (**Mean**, **Std**, **Min**, **Max**). "
            "Klik langsung salah satu batang di grafik (atau pilih lewat menu di samping) biar penjelasan lengkap MFCC-nya muncul!"
        )

        imp = rf_model.feature_importances_
        top15_idx = np.argsort(imp)[::-1][:15]
        top15_names = [nama_fitur[i] for i in top15_idx]
        top15_vals = [float(imp[i]) for i in top15_idx]
        top15_stats = [n.split("_")[1] if "_" in n else "mean" for n in top15_names]
        top15_colors = [MFCC_STAT_INFO.get(s, ("", "#6366f1", ""))[1] for s in top15_stats]

        # Balik urutan agar peringkat #1 ada di paling atas grafik horizontal
        plot_names = top15_names[::-1]
        plot_vals = top15_vals[::-1]
        plot_colors = top15_colors[::-1]
        plot_stats = [MFCC_STAT_INFO.get(s, (s, "", ""))[0] for s in top15_stats[::-1]]

        fi_c1, fi_c2 = st.columns([1.45, 1])

        with fi_c1:
            fig_fi = go.Figure(
                go.Bar(
                    x=plot_vals,
                    y=plot_names,
                    orientation="h",
                    marker=dict(
                        color=plot_colors,
                        line=dict(color="rgba(255,255,255,0.35)", width=1),
                    ),
                    customdata=plot_stats,
                    text=[f"{v*100:.2f}%" for v in plot_vals],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Jenis: %{customdata}<br>Importance: %{x:.4f}<extra>Klik batang untuk penjelasan</extra>",
                )
            )
            fig_fi.update_layout(
                title="Top 15 Fitur MFCC Paling Berpengaruh",
                xaxis=dict(title="Skor Feature Importance", range=[0, max(plot_vals) * 1.22]),
                yaxis_title="",
                clickmode="event+select",
            )
            style_plotly(fig_fi, height=460)

            clicked_feat = None
            try:
                chart_event = st.plotly_chart(
                    fig_fi,
                    use_container_width=True,
                    on_select="rerun",
                    selection_mode="points",
                    key="mfcc_clickable_chart",
                )
                sel = getattr(chart_event, "selection", None)
                if sel is None and isinstance(chart_event, dict):
                    sel = chart_event.get("selection")
                points = sel.get("points", []) if isinstance(sel, dict) else getattr(sel, "points", [])
                if points:
                    clicked_feat = points[0].get("y")
            except TypeError:
                st.plotly_chart(fig_fi, use_container_width=True)

        with fi_c2:
            default_idx = top15_names.index(clicked_feat) if clicked_feat in top15_names else 0
            selected_feat = st.selectbox(
                "Atau pilih fitur di sini buat baca artinya:",
                options=top15_names,
                index=default_idx,
                format_func=lambda f: f"#{top15_names.index(f)+1} · {f} ({top15_vals[top15_names.index(f)]*100:.2f}%)",
                key="mfcc_detail_selector",
            )
            if clicked_feat in top15_names:
                selected_feat = clicked_feat

            rank_pos = top15_names.index(selected_feat) + 1
            feat_info = explain_mfcc_feature(selected_feat, top15_vals[rank_pos - 1], rank_pos)

            st.markdown(
                f"""
                <div class="glass-card" style="border-left: 5px solid {feat_info['stat_color']}; margin-top: 8px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                        <span style="font-size:0.78rem; font-weight:700; padding:3px 10px; border-radius:999px; background:{feat_info['stat_color']}28; color:{feat_info['stat_color']};">
                            Peringkat #{feat_info['rank']} · {feat_info['stat_title']}
                        </span>
                        <span style="font-weight:800; font-size:0.95rem;">{feat_info['importance']*100:.2f}%</span>
                    </div>
                    <div style="font-size:1.3rem; font-weight:800; margin-bottom:6px;">
                        {feat_info['feat_name']}
                    </div>
                    <div style="font-weight:700; font-size:0.94rem; margin-bottom:4px;">
                        🎵 MFCC-{feat_info['coef_num']}: {feat_info['coef_title']}
                    </div>
                    <p style="font-size:0.88rem; line-height:1.55; opacity:0.88; margin-bottom:12px;">
                        {feat_info['coef_desc']}
                    </p>
                    <div style="font-weight:700; font-size:0.94rem; margin-bottom:4px;">
                        📐 Peran Statistik {feat_info['stat_title']}
                    </div>
                    <p style="font-size:0.88rem; line-height:1.55; opacity:0.88; margin-bottom:0;">
                        {feat_info['stat_desc']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                <div class="glass-card-teal" style="padding:12px 15px; font-size:0.83rem;">
                    <strong>Legenda Warna Statistik:</strong><br/>
                    🟣 <strong>Mean</strong> (rata-rata) &nbsp;·&nbsp;
                    🟢 <strong>Std</strong> (dinamika)<br/>
                    🟠 <strong>Min</strong> (titik terendah) &nbsp;·&nbsp;
                    🩷 <strong>Max</strong> (puncak energi)
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Tabel Ringkasan Evaluasi
        with st.expander("📋 Lihat Tabel Ringkas & Parameter Terbaik Random Forest"):
            df_comp = pd.DataFrame({
                "Model": ["1-NN + DTW (Baseline)", f"{default_k}-NN + DTW (Tuned)", "Random Forest (Tuned)"],
                "Akurasi Uji (%)": [round(acc_1nn, 2), round(acc_dtw, 2), round(acc_rf, 2)],
                "Macro-F1 Uji": [
                    round(f1_1nn / 100, 4) if f1_1nn > 0 else None,
                    round(f1_dtw / 100, 4),
                    round(f1_rf / 100, 4),
                ],
            })
            st.dataframe(df_comp, use_container_width=True, hide_index=True)
            if eval_summary.get("best_rf_params"):
                st.json(eval_summary["best_rf_params"])
    else:
        st.info("Ringkasan metrik evaluasi belum tersimpan di artefak model.")


# ==========================================================
# TAB 3: TENTANG DATASET & METODOLOGI
# ==========================================================
with tab_info:
    st.markdown("### 🗂️ Dataset: RAVDESS (*Ryerson Audio-Visual Database of Emotional Speech and Song*)")

    # Display Dataset + Link Kaggle
    ds_c1, ds_c2 = st.columns([1.45, 1])
    with ds_c1:
        st.markdown(
            f"""
            <div class="glass-card-indigo">
                <div style="font-size:1.05rem; font-weight:700; margin-bottom:8px;">
                    Tentang Sumber Audio yang Dipakai
                </div>
                <p style="font-size:0.93rem; line-height:1.65; margin-bottom:14px;">
                    <strong>RAVDESS</strong> berisi <strong>1.440 file audio unik</strong> dari
                    <strong>24 aktor profesional</strong> (12 laki-laki & 12 perempuan) yang mengucapkan dua kalimat
                    bahasa Inggris yang sama persis dengan <strong>8 ekspresi emosi</strong> berbeda.
                    Versi Kaggle memuat 2.880 file (termasuk salinan duplikat), sehingga kami bersihkan dulu hingga tersisa
                    1.440 rekaman bersih.
                </p>
                <a class="kaggle-btn" href="{KAGGLE_URL}" target="_blank">
                    🔗 Buka Dataset RAVDESS di Kaggle
                </a>
                <div style="font-size:0.78rem; opacity:0.72; margin-top:8px; word-break:break-all;">
                    {KAGGLE_URL}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with ds_c2:
        # Display Preview 8 Kelas Emosi dalam RAVDESS
        emo_badges = " ".join(
            [
                f'<span style="display:inline-block; margin:4px; padding:5px 11px; border-radius:999px; '
                f'background:{v["color"]}22; border:1px solid {v["color"]}55; font-size:0.84rem; font-weight:600;">'
                f'{v["emoji"]} {k.capitalize()} ({v["label_id"]})</span>'
                for k, v in EMOTION_META.items()
            ]
        )
        st.markdown(
            f"""
            <div class="glass-card">
                <div style="font-size:0.96rem; font-weight:700; margin-bottom:8px;">
                    🎭 8 Kelas Emosi dalam RAVDESS
                </div>
                <div>{emo_badges}</div>
                <div style="font-size:0.82rem; opacity:0.78; margin-top:10px;">
                    Contoh format nama file: <code>03-01-05-01-02-01-12.wav</code><br/>
                    (kode ke-3 = <code>05</code> artinya <strong>Angry</strong>, kode ke-7 = <code>12</code> artinya <strong>Aktor 12</strong>)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Rolling Counters Statistik Dataset
    render_rolling_cards(
        [
            {
                "title": "Total Audio Unik",
                "value": 1440,
                "decimals": 0,
                "suffix": " file",
                "subtext": "Bersih dari duplikat Kaggle",
                "gradient": "linear-gradient(135deg, #1e1b4b, #3730a3)",
            },
            {
                "title": "Aktor Profesional",
                "value": 24,
                "decimals": 0,
                "suffix": " aktor",
                "subtext": "12 laki-laki · 12 perempuan",
                "gradient": "linear-gradient(135deg, #312e81, #0f766e)",
            },
            {
                "title": "Kelas Emosi",
                "value": 8,
                "decimals": 0,
                "suffix": " emosi",
                "subtext": "Kalimat leksikal sama persis",
                "gradient": "linear-gradient(135deg, #0f766e, #14b8a6)",
            },
            {
                "title": "Fitur Dasar MFCC",
                "value": 13,
                "decimals": 0,
                "suffix": " koef.",
                "subtext": "Sampling rate 22.050 Hz",
                "gradient": "linear-gradient(135deg, #4338ca, #6366f1)",
            },
        ],
        height=138,
    )

    st.divider()

    # Pembagian Data (Actor-Based Split) + Gambar Ilustrasi Polos Orang Rekam Suara
    sp_c1, sp_c2 = st.columns([1.45, 1])
    with sp_c1:
        st.markdown("### ✂️ Pembagian Data (*Actor-Based Split*)")
        st.markdown(
            """
            <div class="glass-card-teal">
                <p style="font-size:0.94rem; line-height:1.65; margin-bottom:10px;">
                    Supaya hasil ujinya jujur dan bebas <strong>data leakage</strong>, data dibagi
                    <strong>berdasarkan aktor</strong> — bukan diacak per file audio. Jadi suara aktor yang sama
                    nggak bakal muncul di data latih sekaligus data uji!
                </p>
                <ul style="font-size:0.92rem; line-height:1.7; margin-bottom:0;">
                    <li><strong>Data Latih (67%):</strong> 16 aktor (8 laki-laki + 8 perempuan) → <strong>960 sampel</strong></li>
                    <li><strong>Data Validasi (17%):</strong> 4 aktor (2 laki-laki + 2 perempuan) → <strong>240 sampel</strong></li>
                    <li><strong>Data Uji (17%):</strong> 4 aktor (2 laki-laki + 2 perempuan) → <strong>240 sampel</strong></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with sp_c2:
        st.markdown(CLEAN_FLAT_RECORDING_SVG, unsafe_allow_html=True)

    st.divider()

    # Layout Sesuai Request:
    # Heading 2: Ekstraksi Fitur...
    # Metode 1 | Metode 2
    st.markdown(
        "## 🎛️ Ekstraksi Fitur: Pemotongan bagian hening (`top_db=30`) dilanjutkan ekstraksi 13 koefisien MFCC pada sampling rate 22.050 Hz."
    )
    st.caption(
        "Setelah tiap audio diubah menjadi deret 13 koefisien MFCC per frame, analisis bercabang ke dua pendekatan pemodelan paralel:"
    )

    m_col1, m_col2 = st.columns(2)

    with m_col1:
        st.markdown(
            """
            <div class="glass-card-indigo" style="min-height: 235px;">
                <div style="font-size:1.15rem; font-weight:800; margin-bottom:10px;">
                    📈 Metode 1 — DTW + KNN (Time-Series)
                </div>
                <p style="font-size:0.93rem; line-height:1.65; margin-bottom:10px;">
                    Menerapkan <strong>Cepstral Mean Normalization (CMN)</strong> per rekaman untuk menetralkan ciri suara bawaan aktor,
                    lalu menghitung jarak <strong>Dynamic Time Warping (DTW)</strong> ternormalisasi dengan batasan jendela
                    <strong>Sakoe-Chiba</strong> agar penyelarasan waktu lebih efisien dan tidak <em>over-warping</em>.
                </p>
                <p style="font-size:0.90rem; line-height:1.6; opacity:0.88; margin-bottom:0;">
                    Terakhir, emosi diklasifikasikan memakai <strong>K-Nearest Neighbors (KNN)</strong> berdasarkan voting
                    tetangga dengan jarak DTW terdekat (dioptimasi pada data validasi hingga terpilih <strong>k terbaik</strong>).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m_col2:
        st.markdown(
            """
            <div class="glass-card-teal" style="min-height: 235px;">
                <div style="font-size:1.15rem; font-weight:800; margin-bottom:10px;">
                    🌲 Metode 2 — Random Forest (Tabular Agregat)
                </div>
                <p style="font-size:0.93rem; line-height:1.65; margin-bottom:10px;">
                    Meringkas deret MFCC terstandarisasi (tanpa <em>padding</em> agar nilai nol tidak mengotori statistik)
                    menjadi <strong>52 fitur statistik</strong> (<code>mean</code>, <code>std</code>, <code>min</code>,
                    dan <code>max</code> dari 13 koefisien MFCC).
                </p>
                <p style="font-size:0.90rem; line-height:1.6; opacity:0.88; margin-bottom:0;">
                    Model kemudian dioptimasi lewat <strong>Grid Search</strong> berbasis <strong>Macro-F1</strong> di data validasi,
                    dilatih ulang pada gabungan 20 aktor (latih + validasi), dan diinterpretasi memakai <strong>Feature Importance</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
