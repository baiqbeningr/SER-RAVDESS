import os
import tempfile
import joblib
import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.spatial.distance import cdist

# ----------------------------------------------------------
# KONFIGURASI HALAMAN
# ----------------------------------------------------------
st.set_page_config(
    page_title="Speech Emotion Recognition (RAVDESS)",
    page_icon="🎙️",
    layout="wide",
)

EMOTION_EMOJI = {
    "neutral": "😐",
    "calm": "😌",
    "happy": "😄",
    "sad": "😢",
    "angry": "😠",
    "fearful": "😨",
    "disgusted": "🤢",
    "surprised": "😲",
}

EMOTION_ID = {
    "neutral": "Netral",
    "calm": "Tenang",
    "happy": "Bahagia",
    "sad": "Sedih",
    "angry": "Marah",
    "fearful": "Takut",
    "disgusted": "Jijik",
    "surprised": "Terkejut",
}

ARTIFACT_FILE = "ser_artifacts.joblib"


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

    # Hitung warping path ke tetangga paling dekat (1-NN) untuk visualisasi
    nearest_ref = X_refs[top_idx[0]].astype(np.float32)
    nearest_dist, C_mat, path_mat = dtw_distance(q_cmn, nearest_ref, band=band, return_path=True)
    nearest_label = le.inverse_transform([y_refs[top_idx[0]]])[0]

    df_neighbors = pd.DataFrame({
        "Peringkat": range(1, k + 1),
        "Emosi Referensi": le.inverse_transform(top_labels),
        "Jarak DTW": np.round(top_dists, 4),
    })

    return pred_label, df_neighbors, (nearest_label, nearest_dist, C_mat, path_mat, len(q_cmn), len(nearest_ref))


def render_audio_analysis(
    audio_bytes: bytes,
    audio_suffix: str,
    key_prefix: str,
    mode_model: str,
    k_val: int,
    band_val: int,
    rf_model,
    le,
    mean_train: np.ndarray,
    std_train: np.ndarray,
    target_sr: int,
    n_mfcc: int,
    X_train_ts: list,
    y_train_ts: np.ndarray,
):
    """Menampilkan pemutar audio, visualisasi Waveform & MFCC, serta hasil prediksi emosi."""
    st.audio(audio_bytes)

    try:
        with st.spinner("Mengekstrak sinyal audio & fitur MFCC..."):
            y_raw, y_trim, sr, mfcc_feat = extract_audio_and_mfcc(
                audio_bytes, audio_suffix, target_sr, n_mfcc
            )
    except Exception as e:
        st.error(
            f"Gagal memproses audio: `{e}`\n\n"
            "Pastikan file audio valid (format `.wav` direkomendasikan) dan `ffmpeg` tersedia untuk format `.mp3`/`.ogg`."
        )
        return

    # Ringkasan singkat sinyal audio
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Durasi Awal", f"{len(y_raw) / sr:.2f} dtk")
    m2.metric("Durasi Setelah Trim", f"{len(y_trim) / sr:.2f} dtk")
    m3.metric("Jumlah Frame MFCC", f"{mfcc_feat.shape[0]} frame")
    m4.metric("Sampling Rate", f"{sr:,} Hz")

    # Visualisasi Waveform & MFCC
    c1, c2 = st.columns(2)
    with c1:
        fig_w, ax_w = plt.subplots(figsize=(6, 2.8))
        t_axis = np.arange(len(y_trim)) / sr
        ax_w.plot(t_axis, y_trim, color="#004998", lw=0.7)
        ax_w.set_title(f"Gelombang Suara Setelah Trim ({len(y_trim)/sr:.2f} dtk)")
        ax_w.set_xlabel("Waktu (detik)")
        ax_w.set_ylabel("Amplitudo")
        plt.tight_layout()
        st.pyplot(fig_w)
        plt.close(fig_w)

    with c2:
        fig_m, ax_m = plt.subplots(figsize=(6, 2.8))
        im = ax_m.imshow(mfcc_feat.T, origin="lower", aspect="auto", cmap="cividis")
        ax_m.set_title(f"MFCC ({mfcc_feat.shape[0]} frame × {mfcc_feat.shape[1]} koefisien)")
        ax_m.set_xlabel("Frame")
        ax_m.set_ylabel("Koefisien MFCC")
        plt.colorbar(im, ax=ax_m, fraction=0.046, pad=0.04)
        plt.tight_layout()
        st.pyplot(fig_m)
        plt.close(fig_m)

    st.divider()
    run_btn = st.button(
        "🔍 Jalankan Prediksi Emosi",
        type="primary",
        use_container_width=True,
        key=f"btn_predict_{key_prefix}",
    )

    if run_btn:
        show_rf = mode_model in ["Bandingkan Keduanya (RF & DTW+KNN)", "Random Forest (Cepat)"]
        show_dtw = mode_model in ["Bandingkan Keduanya (RF & DTW+KNN)", "DTW + KNN (Time-Series)"]

        pred_rf = None
        pred_dtw = None

        cols_res = st.columns(2 if (show_rf and show_dtw) else 1)
        col_idx = 0

        # --- PREDIKSI RANDOM FOREST ---
        if show_rf:
            with cols_res[col_idx]:
                st.markdown("### 🌲 Hasil Random Forest (52 Fitur Agregat)")
                X_rf_input = ringkas_fitur_single(mfcc_feat, mean_train, std_train)
                probs = rf_model.predict_proba(X_rf_input)[0]
                pred_idx = int(np.argmax(probs))
                pred_rf = le.inverse_transform([pred_idx])[0]

                st.success(
                    f"**Prediksi Emosi:** {EMOTION_EMOJI.get(pred_rf, '')} "
                    f"**{pred_rf.upper()}** ({EMOTION_ID.get(pred_rf, pred_rf)}) — "
                    f"Keyakinan: **{probs[pred_idx]*100:.1f}%**"
                )

                df_prob = pd.DataFrame({
                    "Emosi": le.classes_,
                    "Probabilitas (%)": np.round(probs * 100, 2),
                }).sort_values("Probabilitas (%)", ascending=True)

                fig_p, ax_p = plt.subplots(figsize=(6, 3.5))
                ax_p.barh(df_prob["Emosi"], df_prob["Probabilitas (%)"], color="#004998")
                ax_p.set_xlabel("Probabilitas (%)")
                ax_p.set_xlim(0, 100)
                ax_p.set_title("Distribusi Probabilitas Prediksi (Random Forest)")
                plt.tight_layout()
                st.pyplot(fig_p)
                plt.close(fig_p)
            col_idx += 1

        # --- PREDIKSI DTW + KNN ---
        if show_dtw:
            with cols_res[col_idx]:
                st.markdown(f"### 📈 Hasil {k_val}-NN dengan DTW (Sakoe-Chiba={band_val})")
                with st.spinner("Menghitung jarak DTW terhadap 960 template data latih..."):
                    pred_dtw, df_nb, warp_info = predict_dtw_knn(
                        mfcc_feat, X_train_ts, y_train_ts, le, k=k_val, band=band_val
                    )

                st.info(
                    f"**Prediksi Emosi:** {EMOTION_EMOJI.get(pred_dtw, '')} "
                    f"**{pred_dtw.upper()}** ({EMOTION_ID.get(pred_dtw, pred_dtw)})"
                )

                nearest_label, nearest_dist, C_mat, path_mat, len_q, len_r = warp_info
                fig_dtw, ax_dtw = plt.subplots(figsize=(6, 3.5))
                ax_dtw.imshow(C_mat, origin="lower", aspect="auto", cmap="Blues_r")
                ax_dtw.plot(
                    path_mat[:, 1],
                    path_mat[:, 0],
                    color="#F5AA2D",
                    lw=2.2,
                    label=f"Warping Path (Jarak={nearest_dist:.2f})",
                )
                ax_dtw.set_xlabel(f"Frame Referensi Terdekat '{nearest_label}' ({len_r} frame)")
                ax_dtw.set_ylabel(f"Frame Audio Input ({len_q} frame)")
                ax_dtw.set_title("Penyelarasan DTW dengan Tetangga Terdekat (1-NN)")
                ax_dtw.legend(loc="upper left")
                plt.tight_layout()
                st.pyplot(fig_dtw)
                plt.close(fig_dtw)

                with st.expander(f"Lihat Daftar {k_val} Tetangga Terdekat (DTW)"):
                    st.dataframe(df_nb, use_container_width=True, hide_index=True)

        # Ringkasan perbandingan jika kedua model aktif
        if pred_rf is not None and pred_dtw is not None:
            st.divider()
            if pred_rf == pred_dtw:
                st.success(
                    f"✅ **Kedua model sepakat:** Random Forest dan {k_val}-NN DTW sama-sama memprediksi emosi "
                    f"**{pred_rf.upper()}** ({EMOTION_ID.get(pred_rf, pred_rf)})."
                )
            else:
                st.warning(
                    f"⚖️ **Hasil kedua model berbeda:** Random Forest memprediksi **{pred_rf.upper()}** "
                    f"({EMOTION_ID.get(pred_rf, pred_rf)}), sedangkan {k_val}-NN DTW memprediksi "
                    f"**{pred_dtw.upper()}** ({EMOTION_ID.get(pred_dtw, pred_dtw)})."
                )


# ----------------------------------------------------------
# HEADER & SIDEBAR
# ----------------------------------------------------------
st.title("🎙️ Pengenalan Emosi dari Ucapan (Speech Emotion Recognition)")
st.caption("Analisis Data Statistik D · Dataset RAVDESS · Perbandingan Metode DTW + KNN & Random Forest")

if not os.path.exists(ARTIFACT_FILE):
    st.error(
        f"File artefak model **`{ARTIFACT_FILE}`** belum ditemukan di direktori aplikasi.\n\n"
        "**Cara menyiapkan:**\n"
        "1. Jalankan seluruh sel pada notebook `W11_ADS_SER_RAVDESS_Final.ipynb` hingga **Bagian 5**.\n"
        "2. Letakkan file `ser_artifacts.joblib` yang dihasilkan di folder yang sama dengan `app.py`.\n"
        "3. Muat ulang halaman ini."
    )
    st.stop()

art = load_artifacts(ARTIFACT_FILE)
rf_model = art["rf_model"]
le = art["le"]
mean_train = art["mean"]
std_train = art["std"]
target_sr = art["target_sr"]
n_mfcc = art["n_mfcc"]
default_k = art.get("best_k", 9)
default_band = art.get("dtw_band", 25)
X_train_ts = art["X_train_ts"]
y_train_ts = art["y_train_ts"]
eval_summary = art.get("eval_summary", {})

with st.sidebar:
    st.header("⚙️ Pengaturan Model")
    mode_model = st.radio(
        "Pilih Metode Klasifikasi:",
        ["Bandingkan Keduanya (RF & DTW+KNN)", "Random Forest (Cepat)", "DTW + KNN (Time-Series)"],
        index=0,
    )

    k_val = st.slider("Jumlah Tetangga (k) untuk KNN-DTW", min_value=1, max_value=15, value=int(default_k), step=2)
    band_val = st.slider("Lebar Jendela Sakoe-Chiba (band)", min_value=10, max_value=50, value=int(default_band), step=5)

    st.divider()
    st.markdown("**Anggota Kelompok:**")
    st.markdown(
        "- Fitriana Puji Setiyowati (5003241072)\n"
        "- Baiq Bening Rahmawati (5003241094)\n"
        "- Zahwa Erinda Putri (5003241177)"
    )

# ----------------------------------------------------------
# TABS UTAMA
# ----------------------------------------------------------
tab_pred, tab_eval, tab_info = st.tabs([
    "🎧 Prediksi Emosi Audio",
    "📊 Evaluasi & Perbandingan Model",
    "ℹ️ Tentang Dataset & Metode",
])

# === TAB 1: PREDIKSI (DENGAN SUB-TAB TERPISAH UPLOAD VS REKAM) ===
with tab_pred:
    sub_upload, sub_record = st.tabs(["📂 Unggah File Audio", "🎤 Rekam Suara Langsung"])

    with sub_upload:
        st.markdown("Unggah rekaman suara berformat `.wav`, `.mp3`, atau `.ogg` untuk dianalisis emosinya.")
        uploaded = st.file_uploader(
            "Pilih file audio",
            type=["wav", "mp3", "ogg"],
            key="uploader_audio",
        )
        if uploaded is not None:
            audio_bytes_up = uploaded.read()
            suffix_up = os.path.splitext(uploaded.name)[1] or ".wav"
            render_audio_analysis(
                audio_bytes_up,
                suffix_up,
                "upload",
                mode_model,
                k_val,
                band_val,
                rf_model,
                le,
                mean_train,
                std_train,
                target_sr,
                n_mfcc,
                X_train_ts,
                y_train_ts,
            )

    with sub_record:
        st.markdown(
            "Rekam langsung suara melalui mikrofon. "
            "**Tips demo:** rekam kalimat singkat berdurasi 2–4 detik di ruangan tenang dengan intonasi emosi yang jelas."
        )
        if hasattr(st, "audio_input"):
            recorded = st.audio_input("Klik ikon mikrofon untuk mulai merekam", key="mic_audio")
            if recorded is not None:
                audio_bytes_rec = recorded.read()
                render_audio_analysis(
                    audio_bytes_rec,
                    ".wav",
                    "record",
                    mode_model,
                    k_val,
                    band_val,
                    rf_model,
                    le,
                    mean_train,
                    std_train,
                    target_sr,
                    n_mfcc,
                    X_train_ts,
                    y_train_ts,
                )
        else:
            st.warning(
                "Fitur rekam mikrofon membutuhkan **Streamlit >= 1.40.0**. "
                "Perbarui versi Streamlit atau gunakan tab **Unggah File Audio**."
            )

# === TAB 2: EVALUASI ===
with tab_eval:
    st.subheader("Perbandingan Performa pada Data Uji (240 Sampel · 4 Aktor Baru)")

    if eval_summary:
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "1-NN + DTW (Baseline)",
            f"{eval_summary['acc_1nn']*100:.2f}%",
            f"Macro-F1: {eval_summary['f1_1nn']:.4f}",
        )
        m2.metric(
            f"{default_k}-NN + DTW (Tuned)",
            f"{eval_summary['acc_dtw']*100:.2f}%",
            f"Macro-F1: {eval_summary['f1_dtw']:.4f}",
        )
        m3.metric(
            "Random Forest (Tuned)",
            f"{eval_summary['acc_rf']*100:.2f}%",
            f"Macro-F1: {eval_summary['f1_rf']:.4f}",
        )

        df_comp = pd.DataFrame({
            "Model": ["1-NN + DTW", f"{default_k}-NN + DTW", "Random Forest (Tuned)"],
            "Akurasi Uji (%)": [
                round(eval_summary["acc_1nn"] * 100, 2),
                round(eval_summary["acc_dtw"] * 100, 2),
                round(eval_summary["acc_rf"] * 100, 2),
            ],
            "Macro-F1 Uji": [
                round(eval_summary["f1_1nn"], 4),
                round(eval_summary["f1_dtw"], 4),
                round(eval_summary["f1_rf"], 4),
            ],
        })
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

        if "nama_fitur" in art:
            st.markdown("#### 15 Fitur MFCC Terpenting (Random Forest)")
            imp = rf_model.feature_importances_
            idx = np.argsort(imp)[::-1][:15]
            nama_fitur = art["nama_fitur"]
            fig_fi, ax_fi = plt.subplots(figsize=(8, 4.5))
            ax_fi.barh([nama_fitur[i] for i in idx][::-1], imp[idx][::-1], color="steelblue")
            ax_fi.set_xlabel("Importance")
            plt.tight_layout()
            st.pyplot(fig_fi)
            plt.close(fig_fi)
    else:
        st.info("Ringkasan metrik evaluasi belum tersimpan pada artefak.")

# === TAB 3: INFO DATASET & METODE ===
with tab_info:
    st.subheader("Tentang Dataset & Metodologi")
    st.markdown(
        """
        * **Dataset:** RAVDESS (*Ryerson Audio-Visual Database of Emotional Speech and Song*) — 1.440 file audio unik dari 24 aktor profesional (12 laki-laki, 12 perempuan).
        * **Pembagian Data (*Actor-Based Split*):** 16 aktor latih (960 sampel), 4 aktor validasi (240 sampel), dan 4 aktor uji (240 sampel) secara seimbang gender untuk mencegah *data leakage*.
        * **Ekstraksi Fitur:** Pemotongan bagian hening (`top_db=30`) dilanjutkan ekstraksi **13 koefisien MFCC** pada sampling rate `22.050 Hz`.
        * **Metode 1 — DTW + KNN:** Menerapkan *Cepstral Mean Normalization* (CMN) per rekaman, menghitung jarak *Dynamic Time Warping* ternormalisasi dengan jendela *Sakoe-Chiba*, dan mengklasifikasikan menggunakan *K-Nearest Neighbors*.
        * **Metode 2 — Random Forest:** Meringkas deret MFCC terstandarisasi (tanpa padding) menjadi **52 fitur statistik** (`mean`, `std`, `min`, `max`), lalu dioptimasi menggunakan *Grid Search* berbasis Macro-F1 pada data validasi.
        """
    )
