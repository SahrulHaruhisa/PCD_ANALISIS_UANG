"""RupiahVision — Deteksi nominal uang Rupiah berbasis Streamlit.

Aplikasi ini merupakan migrasi dari stack Node.js/Express + frontend statis
menjadi satu aplikasi Python Streamlit. Fitur yang dipertahankan:
- Unggah / seret gambar uang (JPG, PNG, WebP; maks. 10 MB) tanpa fitur kamera
- Klasifikasi nominal dengan model MobileNetV2 (`model_v2.keras`)
- Tingkat keyakinan, badge interpretasi, dan probabilitas tiap kelas
- Perkiraan konversi ke Dolar AS (USD) dengan kurs live + fallback
- Riwayat 5 pemindaian terakhir (disimpan di session state)
"""

import json
import threading
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_v2.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

IMG_SIZE = (224, 224)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
CONFIDENCE_THRESHOLD = 80.0
FALLBACK_IDR_PER_USD = 18400.0
RATE_URL = "https://open.er-api.com/v6/latest/USD"
RATE_CACHE_TTL_SECONDS = 60 * 60
RATE_RETRY_SECONDS = 5 * 60
WIB = timezone(timedelta(hours=7))
UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp"]

_RATE_CACHE = {"idrPerUsd": None, "source": None, "fetchedAt": 0.0}
_RATE_LOCK = threading.Lock()

NOMINAL_VALUES = {
    "1k": 1000,
    "2k": 2000,
    "5k": 5000,
    "10k": 10000,
    "20k": 20000,
    "50k": 50000,
    "100k": 100000,
}

STYLE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

:root {
    --navy: #08294a;
    --blue: #0873c9;
    --blue-dark: #075a9e;
    --gold: #f1b52b;
    --text: #13263a;
    --muted: #6f8091;
    --line: #dce5ee;
}

html, body, [class*="css"] {
    font-family: Inter, "Segoe UI", Arial, sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f7fafc 0%, #e9f0f6 100%);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    display: none;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.6rem;
    padding-bottom: 3rem;
}

.rv-topbar {
    height: 76px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 28px;
    margin-bottom: 24px;
    border-radius: 16px;
    color: #ffffff;
    background: linear-gradient(110deg, var(--navy), #0a3f73);
    box-shadow: 0 4px 18px rgba(8, 41, 74, .16);
}

.rv-brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.rv-brand-mark {
    width: 44px;
    height: 44px;
    display: grid;
    place-items: center;
    border: 2px solid rgba(255, 255, 255, .75);
    border-radius: 50%;
    font-family: Georgia, serif;
    font-size: 26px;
    color: var(--gold);
}

.rv-brand strong, .rv-brand span {
    display: block;
}

.rv-brand strong {
    font-size: 18px;
    letter-spacing: .2px;
}

.rv-brand span {
    margin-top: 3px;
    font-size: 12px;
    color: #bad0e5;
}

.rv-status {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
}

.rv-status span {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #49cf91;
    box-shadow: 0 0 0 4px rgba(73, 207, 145, .12);
}

.st-key-scanner_panel, .st-key-result_panel {
    background: rgba(255, 255, 255, .96);
    border: 1px solid rgba(201, 216, 229, .85);
    border-radius: 18px;
    box-shadow: 0 14px 38px rgba(31, 67, 101, .09);
    padding: 24px;
}

.rv-eyebrow {
    margin: 0 0 5px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.8px;
    color: var(--blue);
    text-transform: uppercase;
}

.rv-heading h1 {
    margin: 0 0 16px;
    font-size: 25px;
    color: var(--text);
    font-weight: 800;
}

.rv-placeholder {
    min-height: 300px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 6px;
    border: 1px solid #c9d8e6;
    border-radius: 12px;
    background: radial-gradient(circle at center, #f7fafc 0, #edf2f6 70%);
    color: var(--muted);
    text-align: center;
}

.rv-placeholder-icon {
    width: 74px;
    height: 74px;
    margin-bottom: 8px;
    display: grid;
    place-items: center;
    border: 2px dashed #9bb1c5;
    border-radius: 50%;
    font-size: 38px;
    line-height: 1;
    color: #91a9bf;
}

.rv-placeholder strong {
    color: var(--text);
    font-size: 17px;
}

.rv-placeholder span {
    font-size: 13px;
}

[data-testid="stFileUploaderDropzone"] {
    border: 1px dashed #9bb1c5;
    border-radius: 10px;
    background: #f7fafc;
    padding: 10px 16px;
}

[data-testid="stFileUploaderDropzone"] button {
    border-color: var(--line);
    color: var(--text);
}

.st-key-scanner_panel [data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid #c9d8e6;
    background: #111111;
}

.stButton > button {
    border-radius: 10px;
    min-height: 50px;
    font-weight: 700;
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    border: 0;
    background: linear-gradient(100deg, var(--blue), var(--blue-dark));
    color: #ffffff;
    font-weight: 800;
    letter-spacing: .5px;
    box-shadow: 0 8px 18px rgba(8, 115, 201, .22);
}

.stButton > button[kind="primary"]:disabled,
.stButton > button[data-testid="stBaseButton-primary"]:disabled {
    opacity: .45;
    box-shadow: none;
}

.rv-hint {
    margin: 10px 0 0;
    text-align: center;
    color: var(--muted);
    font-size: 12px;
}

.rv-empty-result {
    min-height: 260px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    color: var(--muted);
}

.rv-emblem {
    width: 92px;
    height: 92px;
    margin-bottom: 14px;
    display: grid;
    place-items: center;
    border: 2px solid #bfd0df;
    border-radius: 50%;
    background: #f4f8fb;
    color: #89a0b5;
    font-family: Georgia, serif;
    font-size: 30px;
}

.rv-empty-result h2 {
    margin: 0 0 8px;
    color: var(--text);
    font-size: 18px;
}

.rv-empty-result p {
    margin: 0;
    max-width: 260px;
    line-height: 1.55;
    font-size: 13px;
}

.rv-result {
    text-align: center;
    padding: 6px 0 4px;
}

.rv-label {
    margin: 0 0 6px;
    color: var(--muted);
    font-size: 12px;
}

.rv-nominal {
    margin: 0;
    color: var(--navy);
    font-size: 42px;
    line-height: 1.1;
    font-weight: 800;
}

.rv-dollar {
    margin: 8px 0 0;
    color: var(--blue);
    font-size: 22px;
    font-weight: 800;
}

.rv-rate {
    margin: 4px 0 0;
    color: var(--muted);
    font-size: 11px;
}

.rv-badge {
    display: inline-block;
    margin-top: 14px;
    padding: 7px 12px;
    border-radius: 999px;
    background: #eaf6ef;
    color: #278455;
    font-size: 12px;
    font-weight: 800;
}

.rv-badge.warning {
    background: #fff4dc;
    color: #9a6811;
}

.rv-confidence-head {
    display: flex;
    justify-content: space-between;
    margin-top: 18px;
    padding-top: 14px;
    border-top: 1px solid var(--line);
    font-size: 12px;
}

.rv-confidence-head strong {
    color: var(--blue);
}

.rv-confidence-track {
    height: 7px;
    margin-top: 10px;
    overflow: hidden;
    border-radius: 99px;
    background: #e7edf3;
}

.rv-confidence-track div {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #f2b51f, var(--blue));
}

.rv-prob-row {
    display: grid;
    grid-template-columns: 82px 1fr 60px;
    align-items: center;
    gap: 10px;
    margin: 7px 0;
    font-size: 12px;
}

.rv-prob-row b {
    text-align: right;
    color: var(--navy);
}

.rv-prob-track {
    height: 6px;
    overflow: hidden;
    border-radius: 99px;
    background: #e7edf3;
}

.rv-prob-track div {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #f2b51f, var(--blue));
}

.rv-history-divider {
    margin-top: 22px;
    border-top: 1px solid var(--line);
}

.rv-history-title {
    padding-top: 14px;
}

.rv-history-title h3 {
    margin: 0;
    font-size: 13px;
    color: var(--text);
}

.rv-history-empty {
    margin: 8px 0 0;
    color: var(--muted);
    font-size: 12px;
}

.rv-history-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 9px 0;
    border-bottom: 1px solid #edf1f5;
    font-size: 12px;
}

.rv-history-item strong {
    color: var(--navy);
}

.rv-history-item span {
    color: var(--muted);
}

.st-key-result_panel .stButton > button {
    min-height: 34px;
    padding: 2px 10px;
    font-size: 12px;
    font-weight: 600;
    color: #7a8da0;
    background: transparent;
    border: 1px solid transparent;
}

.st-key-result_panel .stButton > button:hover {
    color: var(--blue);
    border-color: var(--line);
    background: #f7fafc;
}

@media (max-width: 700px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; }
    .rv-topbar { height: 68px; padding: 0 18px; }
    .rv-status { display: none; }
    .rv-nominal { font-size: 36px; }
}
</style>
"""


# ---------------------------------------------------------------------------
# Logika inti (murni, mudah diuji tanpa UI)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    """Memuat model Keras sekali per proses server."""
    import tensorflow as tf

    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_class_names():
    return json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))


def _fetch_usd_rate():
    request = urllib.request.Request(
        RATE_URL, headers={"User-Agent": "RupiahVision/1.0"}
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        payload = json.loads(response.read().decode("utf-8"))
    rate = payload.get("rates", {}).get("IDR")
    if isinstance(rate, (int, float)) and rate > 0:
        return float(rate)
    raise ValueError("Kurs IDR tidak tersedia")


def get_usd_rate():
    """Mengambil kurs IDR per 1 USD dengan cache 1 jam dan fallback.

    Kurs live disimpan 1 jam. Bila pengambilan gagal, kurs terakhir yang
    berhasil dipakai kembali dan dicoba ulang setiap 5 menit; bila belum ada
    kurs sama sekali, gunakan konstanta fallback.
    """
    now = time.monotonic()
    with _RATE_LOCK:
        cached_rate = _RATE_CACHE["idrPerUsd"]
        if cached_rate is not None:
            ttl = (
                RATE_CACHE_TTL_SECONDS
                if _RATE_CACHE["source"] == "live"
                else RATE_RETRY_SECONDS
            )
            if now - _RATE_CACHE["fetchedAt"] < ttl:
                return cached_rate, _RATE_CACHE["source"]

        try:
            rate = _fetch_usd_rate()
            source = "live"
        except Exception:
            if cached_rate is not None:
                rate, source = cached_rate, "cached"
            else:
                rate, source = FALLBACK_IDR_PER_USD, "fallback"

        _RATE_CACHE.update(idrPerUsd=rate, source=source, fetchedAt=now)
        return rate, source


def load_image_from_upload(uploaded_file):
    """Membaca file unggahan menjadi PIL Image RGB dengan orientasi benar."""
    uploaded_file.seek(0)
    with Image.open(uploaded_file) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        image.load()
    return image


def predict_image(image, model, class_names):
    """Menjalankan inferensi pada satu citra (224x224, preprocessing di model)."""
    prepared = image.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    image_array = np.asarray(prepared, dtype=np.float32)
    probabilities = model(image_array[None, ...], training=False).numpy()[0]
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])

    return {
        "nominal": class_names[index],
        "confidence": confidence,
        "confidencePercent": round(confidence * 100, 2),
        "probabilities": {
            name: round(float(probabilities[i]) * 100, 2)
            for i, name in enumerate(class_names)
        },
    }


def format_nominal(code):
    value = NOMINAL_VALUES.get(code)
    if not value:
        return f"Rp {code}"
    return "Rp " + f"{value:,.0f}".replace(",", ".")


def format_rupiah(amount):
    return "Rp " + f"{amount:,.0f}".replace(",", ".")


def format_usd(rupiah_amount, idr_per_usd):
    return f"${rupiah_amount / idr_per_usd:,.2f}"


# ---------------------------------------------------------------------------
# Komponen UI
# ---------------------------------------------------------------------------
def inject_style():
    st.markdown(STYLE_CSS, unsafe_allow_html=True)


def render_topbar():
    st.markdown(
        """
        <div class="rv-topbar">
            <div class="rv-brand">
                <div class="rv-brand-mark">R</div>
                <div>
                    <strong>RupiahVision</strong>
                    <span>Deteksi uang rupiah</span>
                </div>
            </div>
            <div class="rv-status"><span></span> Sistem siap</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_state():
    if "history" not in st.session_state:
        st.session_state.history = []
    if "result" not in st.session_state:
        st.session_state.result = None
    if "scan_error" not in st.session_state:
        st.session_state.scan_error = None
    if "upload_id" not in st.session_state:
        st.session_state.upload_id = None


def run_scan(image, file_name):
    """Menjalankan prediksi dan menyimpan hasil + riwayat ke session state."""
    try:
        with st.spinner("Sedang menganalisis citra..."):
            model = load_model()
            class_names = load_class_names()
            prediction = predict_image(image, model, class_names)
            idr_per_usd, rate_source = get_usd_rate()

        time_label = datetime.now(WIB).strftime("%H:%M")
        st.session_state.result = {
            **prediction,
            "idrPerUsd": idr_per_usd,
            "rateSource": rate_source,
            "fileName": file_name,
            "time": time_label,
        }
        st.session_state.scan_error = None
        st.session_state.history.insert(
            0,
            {
                "nominal": prediction["nominal"],
                "confidence": prediction["confidencePercent"],
                "time": time_label,
            },
        )
        st.session_state.history = st.session_state.history[:5]
    except Exception as error:  # noqa: BLE001 - tampilkan pesan ke pengguna
        st.session_state.result = None
        st.session_state.scan_error = f"Gagal memproses gambar: {error}"


def render_result(result):
    if result is None:
        st.markdown(
            """
            <div class="rv-empty-result">
                <div class="rv-emblem">Rp</div>
                <h2>Belum ada hasil</h2>
                <p>Unggah gambar uang untuk memulai pemeriksaan.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    percent = float(result["confidencePercent"])
    uncertain = percent < CONFIDENCE_THRESHOLD
    badge = "Perlu pemeriksaan ulang" if uncertain else "Hasil cukup yakin"
    badge_class = "rv-badge warning" if uncertain else "rv-badge"
    rupiah_amount = NOMINAL_VALUES.get(result["nominal"], 0)
    usd_text = (
        format_usd(rupiah_amount, result["idrPerUsd"])
        if rupiah_amount and result.get("idrPerUsd")
        else "—"
    )
    rate_note = (
        f"Perkiraan kurs: {format_rupiah(result['idrPerUsd'])} = $1"
        if result.get("idrPerUsd")
        else ""
    )

    st.markdown(
        f"""
        <div class="rv-result">
            <p class="rv-label">Nominal terdeteksi</p>
            <h2 class="rv-nominal">{format_nominal(result["nominal"])}</h2>
            <p class="rv-dollar">≈ {usd_text}</p>
            <p class="rv-rate">{rate_note}</p>
            <span class="{badge_class}">{badge}</span>
        </div>
        <div class="rv-confidence-head">
            <span>Tingkat keyakinan</span>
            <strong>{percent:.2f}%</strong>
        </div>
        <div class="rv-confidence-track">
            <div style="width: {max(0.0, min(percent, 100.0))}%"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sorted_probs = sorted(
        result["probabilities"].items(), key=lambda item: item[1], reverse=True
    )
    rows = "".join(
        f'<div class="rv-prob-row"><span>{format_nominal(name)}</span>'
        f'<div class="rv-prob-track"><div style="width: {max(0.0, min(value, 100.0))}%"></div></div>'
        f"<b>{value:.2f}%</b></div>"
        for name, value in sorted_probs
    )
    with st.expander("Lihat probabilitas tiap kelas"):
        st.markdown(f'<div class="rv-prob-list">{rows}</div>', unsafe_allow_html=True)


def render_history():
    history = st.session_state.history

    st.markdown('<div class="rv-history-divider"></div>', unsafe_allow_html=True)
    head_left, head_right = st.columns([2, 1], vertical_alignment="center")
    with head_left:
        st.markdown(
            '<div class="rv-history-title"><h3>Riwayat terakhir</h3></div>',
            unsafe_allow_html=True,
        )
    with head_right:
        clear_clicked = st.button(
            "Hapus",
            key="clear_history",
            disabled=not history,
            width="stretch",
        )

    if clear_clicked:
        st.session_state.history = []
        st.rerun()

    if not history:
        st.markdown(
            '<p class="rv-history-empty">Belum ada pemindaian.</p>',
            unsafe_allow_html=True,
        )
        return

    items = "".join(
        f'<div class="rv-history-item"><strong>{format_nominal(item["nominal"])}</strong>'
        f'<span>{item["confidence"]:.1f}% · {item["time"]}</span></div>'
        for item in history
    )
    st.markdown(items, unsafe_allow_html=True)


def main():
    st.set_page_config(
        page_title="RupiahVision — Deteksi Nominal Rupiah",
        page_icon="💵",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_style()
    init_state()

    render_topbar()

    left, right = st.columns([1.5, 0.85], gap="large")

    preview_image = None
    uploaded_file = None

    with left:
        with st.container(key="scanner_panel"):
            st.markdown(
                """
                <div class="rv-heading">
                    <p class="rv-eyebrow">Scanner Uang</p>
                    <h1>Deteksi nominal uang</h1>
                </div>
                """,
                unsafe_allow_html=True,
            )

            uploaded_file = st.file_uploader(
                "Unggah gambar uang (JPG, PNG, WebP — maks. 10 MB)",
                type=UPLOAD_TYPES,
                key="image_upload",
                label_visibility="collapsed",
            )

            upload_id = None
            if uploaded_file is not None:
                upload_id = getattr(uploaded_file, "file_id", uploaded_file.name)

            if upload_id != st.session_state.upload_id:
                st.session_state.upload_id = upload_id
                st.session_state.scan_error = None

            if uploaded_file is not None:
                if getattr(uploaded_file, "size", 0) > MAX_UPLOAD_BYTES:
                    st.error("Ukuran gambar maksimal 10 MB.")
                else:
                    try:
                        preview_image = load_image_from_upload(uploaded_file)
                        st.image(
                            preview_image,
                            caption=uploaded_file.name,
                            width="stretch",
                        )
                    except Exception:
                        st.error(
                            "Gambar tidak dapat dibaca. Pastikan file adalah gambar JPG, PNG, atau WebP yang valid."
                        )
            else:
                st.markdown(
                    """
                    <div class="rv-placeholder">
                        <div class="rv-placeholder-icon">↑</div>
                        <strong>Pratinjau gambar</strong>
                        <span>Gambar yang dipilih akan tampil di sini</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            scan_clicked = st.button(
                "SCAN SEKARANG  →",
                key="scan_button",
                type="primary",
                width="stretch",
                disabled=preview_image is None,
            )
            st.markdown(
                '<p class="rv-hint">Gunakan pencahayaan cukup dan posisi uang terlihat jelas dalam gambar.</p>',
                unsafe_allow_html=True,
            )

            if scan_clicked and preview_image is not None and uploaded_file is not None:
                run_scan(preview_image, uploaded_file.name)

            if st.session_state.scan_error:
                st.error(st.session_state.scan_error)

    with right:
        with st.container(key="result_panel"):
            st.markdown(
                '<p class="rv-eyebrow">Hasil Pemeriksaan</p>',
                unsafe_allow_html=True,
            )
            render_result(st.session_state.result)
            render_history()


if __name__ == "__main__":
    main()
