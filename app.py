import csv
import io
import re
from datetime import datetime
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

# ---------------------------------------------------------------------------
# 1. Konfigurasi Halaman & Tema Visual
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DiabeCheck — Prediksi Risiko Diabetes",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model_terbaik.joblib"

COLOR_PRIMARY = "#0F766E"
COLOR_PRIMARY_DARK = "#115E59"
COLOR_SAFE = "#059669"
COLOR_SAFE_BG = "#ECFDF5"
COLOR_SAFE_BORDER = "#A7F3D0"
COLOR_WARN = "#D97706"
COLOR_WARN_BG = "#FFFBEB"
COLOR_WARN_BORDER = "#FDE68A"
COLOR_RISK = "#E11D48"
COLOR_RISK_BG = "#FFF1F2"
COLOR_RISK_BORDER = "#FECDD3"
COLOR_SLATE = "#64748B"

# Metadata fitur medis untuk label ramah pengguna, deskripsi, dan konversi skala
FEATURE_META = {
    "Pregnancies": {
        "label": "Jumlah Kehamilan",
        "short": "Kehamilan",
        "group": "Profil Fisik & Riwayat",
        "unit": "kali",
        "help": "Total jumlah kehamilan yang pernah dialami (isi 0 jika tidak berlaku).",
        "is_int": True,
        "default_min": 0.0,
        "default_max": 20.0,
        "step_raw": 1.0,
        "step_std": 1.0,
        "scale_factor": 1.0,
    },
    "Glucose": {
        "label": "Glukosa Plasma",
        "short": "Glukosa",
        "group": "Metabolik & Gula Darah",
        "unit": "mg/dL",
        "help": "Konsentrasi glukosa plasma 2 jam setelah tes toleransi glukosa oral.",
        "is_int": False,
        "default_min": 0.0,
        "default_max": 300.0,
        "step_raw": 1.0,
        "step_std": 1.0,
        "scale_factor": 1.0,
    },
    "BloodPressure": {
        "label": "Tekanan Darah Diastolik",
        "short": "Tekanan Darah",
        "group": "Profil Fisik & Riwayat",
        "unit": "mmHg",
        "help": "Tekanan darah diastolik (angka bawah) dalam satuan mmHg.",
        "is_int": False,
        "default_min": 0.0,
        "default_max": 200.0,
        "step_raw": 1.0,
        "step_std": 1.0,
        "scale_factor": 1.0,
    },
    "SkinThickness": {
        "label": "Ketebalan Lipatan Kulit",
        "short": "Lipatan Kulit",
        "group": "Profil Fisik & Riwayat",
        "unit": "mm",
        "help": "Ketebalan lipatan kulit trisep dalam milimeter (mm).",
        "is_int": False,
        "default_min": 0.0,
        "default_max": 100.0,
        "step_raw": 1.0,
        "step_std": 1.0,
        "scale_factor": 1.0,
    },
    "Insulin": {
        "label": "Insulin Serum",
        "short": "Insulin",
        "group": "Metabolik & Gula Darah",
        "unit": "µU/mL",
        "help": "Kadar insulin serum 2 jam dalam satuan µU/mL.",
        "is_int": False,
        "default_min": 0.0,
        "default_max": 1000.0,
        "step_raw": 1.0,
        "step_std": 1.0,
        "scale_factor": 1.0,
    },
    "BMI": {
        "label": "Indeks Massa Tubuh (BMI)",
        "short": "BMI",
        "group": "Profil Fisik & Riwayat",
        "unit": "kg/m²",
        "help": "Pada skala model asli disimpan ×10 (contoh: 326 mewakili 32.6 kg/m²).",
        "is_int": False,
        "default_min": 10.0,
        "default_max": 80.0,
        "step_raw": 1.0,
        "step_std": 0.1,
        "scale_factor": 10.0,
    },
    "DiabetesPedigreeFunction": {
        "label": "Riwayat Diabetes Keluarga (DPF)",
        "short": "DPF",
        "group": "Metabolik & Gula Darah",
        "unit": "skor",
        "help": "Pada skala model asli disimpan ×1000 (contoh: 347 mewakili 0.347).",
        "is_int": False,
        "default_min": 0.0,
        "default_max": 3.0,
        "step_raw": 1.0,
        "step_std": 0.01,
        "scale_factor": 1000.0,
    },
    "Age": {
        "label": "Usia",
        "short": "Usia",
        "group": "Profil Fisik & Riwayat",
        "unit": "tahun",
        "help": "Usia pasien dalam tahun.",
        "is_int": True,
        "default_min": 1.0,
        "default_max": 120.0,
        "step_raw": 1.0,
        "step_std": 1.0,
        "scale_factor": 1.0,
    },
}

COLUMN_ALIASES = {
    "Pregnancies": ["pregnancies", "pregnancy", "kehamilan", "jumlahkehamilan", "hamil"],
    "Glucose": ["glucose", "glukosa", "guladarah", "glukosaplasma", "glu"],
    "BloodPressure": ["bloodpressure", "bp", "tekanandarah", "tensi", "diastolik"],
    "SkinThickness": ["skinthickness", "skin", "ketebalankulit", "lipatankulit"],
    "Insulin": ["insulin", "ins"],
    "BMI": ["bmi", "imt", "bodymassindex", "indeksmassatubuh"],
    "DiabetesPedigreeFunction": [
        "diabetespedigreefunction",
        "dpf",
        "pedigree",
        "riwayatdiabetes",
        "riwayatkeluarga",
    ],
    "Age": ["age", "usia", "umur"],
}

TARGET_ALIASES = {"outcome", "kelas", "target", "label", "diabetes", "status", "hasil", "class"}

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 3rem;
    max-width: 1220px;
}

/* Hero Banner */
.hero-card {
    background: linear-gradient(135deg, #0F766E 0%, #0D9488 55%, #0E7490 100%);
    color: #FFFFFF;
    padding: 1.75rem 2rem;
    border-radius: 18px;
    box-shadow: 0 10px 28px rgba(15, 118, 110, 0.18);
    margin-bottom: 1.25rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.5rem;
    flex-wrap: wrap;
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.35rem 0;
    color: #FFFFFF;
    line-height: 1.2;
}
.hero-sub {
    font-size: 0.96rem;
    color: rgba(255, 255, 255, 0.9);
    margin: 0;
    max-width: 650px;
    line-height: 1.5;
}
.hero-badges {
    display: flex;
    gap: 0.55rem;
    flex-wrap: wrap;
    margin-top: 0.85rem;
}
.hero-badge {
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #FFFFFF;
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    backdrop-filter: blur(4px);
}

/* KPI / Stat Cards */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    height: 100%;
}
.kpi-card-safe {
    border-left: 4px solid #059669;
}
.kpi-card-risk {
    border-left: 4px solid #E11D48;
}
.kpi-card-primary {
    border-left: 4px solid #0F766E;
}
.kpi-card-warn {
    border-left: 4px solid #D97706;
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
    margin-bottom: 0.2rem;
}
.kpi-sub {
    font-size: 0.8rem;
    color: #64748B;
}

/* Verdict Banner */
.verdict-card {
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    border: 1px solid transparent;
}
.verdict-safe {
    background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 100%);
    border-color: #A7F3D0;
}
.verdict-risk {
    background: linear-gradient(135deg, #FFF1F2 0%, #FEF2F2 100%);
    border-color: #FECDD3;
}
.verdict-pill {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    margin-bottom: 0.45rem;
}
.pill-safe {
    background: #059669;
    color: #FFFFFF;
}
.pill-warn {
    background: #D97706;
    color: #FFFFFF;
}
.pill-risk {
    background: #E11D48;
    color: #FFFFFF;
}
.verdict-title {
    font-size: 1.5rem;
    font-weight: 800;
    margin: 0 0 0.25rem 0;
}
.verdict-desc {
    font-size: 0.9rem;
    color: #334155;
    margin: 0;
    line-height: 1.45;
}

/* Section Card Header */
.panel-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.15rem 1.3rem 0.8rem 1.3rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    margin-bottom: 1rem;
}
.section-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.2rem 0;
}
.section-caption {
    font-size: 0.83rem;
    color: #64748B;
    margin: 0 0 0.75rem 0;
}

/* Feature Pills in Sidebar */
.col-pill {
    display: inline-block;
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    color: #0F172A;
    padding: 0.2rem 0.55rem;
    border-radius: 8px;
    font-size: 0.76rem;
    font-family: monospace;
    margin: 0.16rem 0.16rem 0.16rem 0;
}

/* Tabs Polish */
div[data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: #FFFFFF;
    padding: 0.4rem;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
}
button[data-baseweb="tab"] {
    border-radius: 10px !important;
    padding: 0.55rem 1.05rem !important;
    font-weight: 600 !important;
    color: #475569 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: #0F766E !important;
    color: #FFFFFF !important;
}
div[data-baseweb="tab-highlight"] {
    display: none !important;
}

/* Sidebar Polish */
section[data-testid="stSidebar"] {
    border-right: 1px solid #E2E8F0;
}

/* Note Box */
.info-strip {
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    color: #115E59;
    border-radius: 12px;
    padding: 0.75rem 1rem;
    font-size: 0.85rem;
    line-height: 1.45;
    margin-bottom: 0.9rem;
}
.footer-note {
    text-align: center;
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 2.2rem;
    padding-top: 1rem;
    border-top: 1px solid #E2E8F0;
}

/* Inline helper for scale */
.scale-hint {
    font-size: 0.76rem;
    color: #0F766E;
    margin-top: -0.55rem;
    margin-bottom: 0.5rem;
    font-weight: 500;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. Helper Load Model & Preprocessing Pipeline
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model machine learning...")
def load_model_packet(path_str: str):
    return joblib.load(path_str)


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def parse_numeric_series(series: pd.Series) -> pd.Series:
    """Konversi seri ke numerik dengan dukungan format desimal koma (mis. '32,6')."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    def _clean(val):
        if pd.isna(val):
            return np.nan
        s = str(val).strip()
        if s == "" or s.lower() in {"nan", "none", "null", "-", "n/a", "na"}:
            return np.nan
        # Tangani format desimal koma Indonesia jika hanya ada satu koma tanpa titik
        if "," in s and "." not in s:
            s = s.replace(",", ".")
        elif "," in s and "." in s:
            # Tentukan mana pemisah desimal berdasarkan posisi terakhir
            if s.rfind(",") > s.rfind("."):
                s = s.replace(".", "").replace(",", ".")
            else:
                s = s.replace(",", "")
        return s

    return pd.to_numeric(series.map(_clean), errors="coerce")


def classify_risk_tier(prob_diabetes: float) -> str:
    if prob_diabetes >= 0.70:
        return "Risiko Tinggi"
    if prob_diabetes >= 0.40:
        return "Risiko Sedang"
    return "Risiko Rendah"


def detect_decimal_scale(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Deteksi apakah BMI atau DiabetesPedigreeFunction tampak dalam skala desimal standar."""
    reasons = []
    if "BMI" in df.columns:
        s_bmi = parse_numeric_series(df["BMI"]).dropna()
        if len(s_bmi) > 0 and 0 < s_bmi.median() < 80:
            reasons.append(f"BMI median = {s_bmi.median():.2f} (format model biasanya ~191–573)")
    if "DiabetesPedigreeFunction" in df.columns:
        s_dpf = parse_numeric_series(df["DiabetesPedigreeFunction"]).dropna()
        if len(s_dpf) > 0 and 0 < s_dpf.median() < 5:
            reasons.append(
                f"DiabetesPedigreeFunction median = {s_dpf.median():.3f} (format model biasanya ~1–2329)"
            )
    return (len(reasons) > 0), reasons


def preprocess_and_predict(df_input: pd.DataFrame, paket: dict, convert_decimal_scale: bool = False):
    """Jalankan pipeline preprocessing asli dari paket joblib dan lakukan prediksi."""
    model = paket["model"]
    kolom_masuk = paket["kolom_masuk"]
    kolom_angka = paket.get("kolom_angka", [])
    kolom_kategori = paket.get("kolom_kategori", [])
    isi_angka = paket.get("isi_angka", {})
    isi_kategori = paket.get("isi_kategori", {})
    kolom_encoding = paket["kolom_encoding"]
    kolom_skala = paket.get("kolom_skala", [])
    penskala = paket.get("penskala")
    kolom_akhir = paket["kolom_akhir"]
    nama_kelas = paket["nama_kelas"]

    df_work = pd.DataFrame(index=df_input.index)
    missing_report = {}

    for col in kolom_masuk:
        if col in df_input.columns:
            if col in kolom_angka:
                parsed = parse_numeric_series(df_input[col])
                missing_count = int(parsed.isna().sum())
                if missing_count > 0:
                    missing_report[col] = missing_count
                df_work[col] = parsed
            else:
                missing_count = int(df_input[col].isna().sum())
                if missing_count > 0:
                    missing_report[col] = missing_count
                df_work[col] = df_input[col].astype(object)
        else:
            missing_report[col] = len(df_input)
            df_work[col] = np.nan

    if convert_decimal_scale:
        if "BMI" in df_work.columns:
            df_work["BMI"] = df_work["BMI"] * 10.0
        if "DiabetesPedigreeFunction" in df_work.columns:
            df_work["DiabetesPedigreeFunction"] = df_work["DiabetesPedigreeFunction"] * 1000.0

    # Simpan salinan nilai setelah konversi & imputasi (untuk referensi tampilan)
    for col in kolom_angka:
        if col in df_work.columns:
            df_work[col] = df_work[col].fillna(float(isi_angka.get(col, 0.0)))
    for col in kolom_kategori:
        if col in df_work.columns:
            df_work[col] = df_work[col].fillna(isi_kategori.get(col, ""))

    # One-Hot Encoding
    df_encoded = pd.get_dummies(df_work, dtype=int)
    for col in kolom_encoding:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    df_encoded = df_encoded[kolom_encoding]

    # Scaling
    if penskala is not None and kolom_skala:
        df_encoded[kolom_skala] = penskala.transform(df_encoded[kolom_skala])

    # Urutan kolom akhir
    df_final = df_encoded[kolom_akhir]

    preds = model.predict(df_final).astype(int)
    probs = model.predict_proba(df_final) if hasattr(model, "predict_proba") else None

    labels = [nama_kelas[int(p)] for p in preds]
    if probs is not None:
        prob_tidak = probs[:, 0].astype(float)
        prob_ya = probs[:, 1].astype(float)
        confidence = probs[np.arange(len(preds)), preds].astype(float)
        risk_tiers = [classify_risk_tier(float(p)) for p in prob_ya]
    else:
        prob_tidak = np.where(preds == 0, 1.0, 0.0)
        prob_ya = np.where(preds == 1, 1.0, 0.0)
        confidence = np.ones(len(preds), dtype=float)
        risk_tiers = ["Risiko Tinggi" if p == 1 else "Risiko Rendah" for p in preds]

    return {
        "preds": preds,
        "labels": labels,
        "prob_tidak": prob_tidak,
        "prob_ya": prob_ya,
        "confidence": confidence,
        "risk_tiers": risk_tiers,
        "missing_report": missing_report,
        "processed_features": df_work,
    }


def compute_presets(paket: dict) -> dict:
    """Ambil contoh nilai risiko rendah, median, dan risiko tinggi dari data profil model."""
    kolom_masuk = paket["kolom_masuk"]
    isi_angka = paket.get("isi_angka", {})
    median_preset = {col: float(isi_angka.get(col, 0.0)) for col in kolom_masuk}

    presets = {
        "low": median_preset.copy(),
        "median": median_preset.copy(),
        "high": median_preset.copy(),
    }
    profil = paket.get("profil")
    if isinstance(profil, pd.DataFrame) and len(profil) > 0:
        res = preprocess_and_predict(profil, paket, convert_decimal_scale=False)
        idx_low = int(np.argmin(res["prob_ya"]))
        idx_high = int(np.argmax(res["prob_ya"]))
        row_low = profil.iloc[idx_low]
        row_high = profil.iloc[idx_high]
        presets["low"] = {col: float(row_low[col]) for col in kolom_masuk}
        presets["high"] = {col: float(row_high[col]) for col in kolom_masuk}
    return presets


def get_feature_bounds(col: str, paket: dict, std_mode: bool) -> tuple[float, float, float]:
    """Tentukan min, max, dan step widget input secara aman tanpa memotong nilai valid model."""
    meta = FEATURE_META.get(col, {})
    scale_factor = float(meta.get("scale_factor", 1.0)) if std_mode else 1.0

    profil = paket.get("profil")
    aturan = paket.get("aturan_wajar", {}).get(col)

    min_v = 0.0
    max_v = 1000.0
    if isinstance(profil, pd.DataFrame) and col in profil.columns:
        col_min = float(profil[col].min())
        col_max = float(profil[col].max())
        min_v = min(0.0, col_min)
        max_v = max(col_max * 1.25, col_max + 20.0)
        if col == "Age":
            min_v, max_v = 1.0, 120.0
        elif col == "Pregnancies":
            min_v, max_v = 0.0, 25.0
        elif col == "BMI":
            min_v, max_v = 100.0, 750.0
        elif col == "DiabetesPedigreeFunction":
            min_v, max_v = 0.0, 3000.0
        elif col == "Glucose":
            min_v, max_v = 0.0, 350.0
        elif col == "BloodPressure":
            min_v, max_v = 0.0, 220.0
        elif col == "SkinThickness":
            min_v, max_v = 0.0, 120.0
        elif col == "Insulin":
            min_v, max_v = 0.0, 1200.0
    elif aturan and len(aturan) == 2:
        min_v = float(aturan[0]) if aturan[0] is not None else 0.0
        max_v = float(aturan[1]) if aturan[1] is not None else 1000.0

    if std_mode and scale_factor > 1.0:
        min_v = round(min_v / scale_factor, 3)
        max_v = round(max_v / scale_factor, 3)
        step = float(meta.get("step_std", 0.01))
    else:
        step = float(meta.get("step_raw", 1.0))

    return min_v, max_v, step


def read_csv_smart(raw_bytes: bytes) -> tuple[pd.DataFrame, str]:
    """Baca CSV dengan deteksi otomatis encoding dan pemisah (',' / ';' / '\\t')."""
    text = None
    used_encoding = "utf-8-sig"
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            used_encoding = enc
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("Tidak dapat membaca encoding file CSV.")

    sample = text[:4096]
    delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        delimiter = dialect.delimiter
    except csv.Error:
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        counts = {d: first_line.count(d) for d in (",", ";", "\t")}
        delimiter = max(counts, key=counts.get) if max(counts.values()) > 0 else ","

    df = pd.read_csv(io.BytesIO(raw_bytes), sep=delimiter, encoding=used_encoding)
    sep_label = {"\t": "Tab", ";": "Titik koma (;)", ",": "Koma (,)"}.get(delimiter, delimiter)
    return df, f"Encoding: {used_encoding} | Pemisah: {sep_label}"


def auto_map_columns(uploaded_cols: list[str], required_cols: list[str]) -> dict[str, str | None]:
    """Petakan nama kolom file unggahan ke kolom fitur model secara otomatis."""
    norm_to_orig = {normalize_name(c): c for c in uploaded_cols}
    mapping: dict[str, str | None] = {}
    used = set()

    for req in required_cols:
        req_norm = normalize_name(req)
        match = None
        if req in uploaded_cols:
            match = req
        elif req_norm in norm_to_orig and norm_to_orig[req_norm] not in used:
            match = norm_to_orig[req_norm]
        else:
            for alias in COLUMN_ALIASES.get(req, []):
                if alias in norm_to_orig and norm_to_orig[alias] not in used:
                    match = norm_to_orig[alias]
                    break
        mapping[req] = match
        if match is not None:
            used.add(match)
    return mapping


def find_target_column(uploaded_cols: list[str], mapped_sources: set[str]) -> str | None:
    for col in uploaded_cols:
        if col in mapped_sources:
            continue
        if normalize_name(col) in TARGET_ALIASES:
            return col
    return None


def parse_ground_truth(series: pd.Series) -> pd.Series:
    """Normalisasi kolom label aktual ke integer 0 (Tidak Diabetes) / 1 (Diabetes)."""
    mapping_str = {
        "0": 0,
        "1": 1,
        "tidak diabetes": 0,
        "tidak": 0,
        "non-diabetes": 0,
        "nondiabetes": 0,
        "negatif": 0,
        "negative": 0,
        "no": 0,
        "false": 0,
        "normal": 0,
        "sehat": 0,
        "diabetes": 1,
        "positif": 1,
        "positive": 1,
        "ya": 1,
        "yes": 1,
        "true": 1,
    }

    def _conv(v):
        if pd.isna(v):
            return np.nan
        if isinstance(v, (int, np.integer)):
            return int(v) if int(v) in (0, 1) else np.nan
        if isinstance(v, (float, np.floating)):
            return int(v) if v in (0.0, 1.0) else np.nan
        s = str(v).strip().lower()
        return mapping_str.get(s, np.nan)

    return series.map(_conv)


def build_template_df(paket: dict, std_mode: bool = False) -> pd.DataFrame:
    """Buat contoh data template siap unduh & uji coba ulang."""
    kolom_masuk = paket["kolom_masuk"]
    profil = paket.get("profil")
    if isinstance(profil, pd.DataFrame) and len(profil) >= 8:
        sample_low = profil[profil["kelas"] == "Tidak Diabetes"].head(4)
        sample_high = profil[profil["kelas"] == "Diabetes"].head(4)
        df_s = pd.concat([sample_low, sample_high], ignore_index=True)[kolom_masuk].copy()
    else:
        isi = paket.get("isi_angka", {})
        df_s = pd.DataFrame([{c: isi.get(c, 0) for c in kolom_masuk} for _ in range(5)])

    if std_mode:
        if "BMI" in df_s.columns:
            df_s["BMI"] = (df_s["BMI"] / 10.0).round(1)
        if "DiabetesPedigreeFunction" in df_s.columns:
            df_s["DiabetesPedigreeFunction"] = (df_s["DiabetesPedigreeFunction"] / 1000.0).round(3)

    df_s.insert(0, "ID_Pasien", [f"PSN-{i + 1:03d}" for i in range(len(df_s))])
    df_s.insert(
        1,
        "Nama_Pasien",
        [
            "Rina Sari",
            "Budi Santoso",
            "Dewi Lestari",
            "Andi Wijaya",
            "Siti Aminah",
            "Hendra Pratama",
            "Maya Putri",
            "Agus Setiawan",
        ][: len(df_s)],
    )
    return df_s


def build_excel_bytes(df_data: pd.DataFrame, summary_rows: list[tuple[str, str]] | None = None) -> bytes:
    """Ekspor DataFrame ke file Excel (.xlsx) yang rapi dengan pewarnaan header & status."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        sheet_main = "Hasil Prediksi" if summary_rows else "Template Data"
        df_data.to_excel(writer, index=False, sheet_name=sheet_main)
        ws = writer.sheets[sheet_main]

        header_fill = PatternFill(start_color="0F766E", end_color="0F766E", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True, size=10)
        safe_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
        safe_font = Font(color="166534", bold=True)
        risk_fill = PatternFill(start_color="FFE4E6", end_color="FFE4E6", fill_type="solid")
        risk_font = Font(color="9F1239", bold=True)

        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

        for col_idx, col_name in enumerate(df_data.columns, start=1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
            max_len = max(
                len(str(col_name)),
                *(len(str(v)) for v in df_data[col_name].head(100).tolist()),
            ) if len(df_data) > 0 else len(str(col_name))
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 4, 34)

            if col_name == "Hasil_Prediksi":
                for r_idx in range(2, len(df_data) + 2):
                    c = ws.cell(row=r_idx, column=col_idx)
                    val = str(c.value)
                    c.alignment = Alignment(horizontal="center")
                    if val == "Diabetes":
                        c.fill = risk_fill
                        c.font = risk_font
                    elif val == "Tidak Diabetes":
                        c.fill = safe_fill
                        c.font = safe_font

        ws.row_dimensions[1].height = 24

        if summary_rows:
            df_sum = pd.DataFrame(summary_rows, columns=["Indikator", "Nilai"])
            df_sum.to_excel(writer, index=False, sheet_name="Ringkasan")
            ws_sum = writer.sheets["Ringkasan"]
            for col_idx in (1, 2):
                cell = ws_sum.cell(row=1, column=col_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            ws_sum.column_dimensions["A"].width = 36
            ws_sum.column_dimensions["B"].width = 28
            ws_sum.row_dimensions[1].height = 24

    return buf.getvalue()


def render_kpi(title: str, value: str, subtitle: str = "", tone: str = "primary") -> str:
    cls = {
        "primary": "kpi-card-primary",
        "safe": "kpi-card-safe",
        "risk": "kpi-card-risk",
        "warn": "kpi-card-warn",
    }.get(tone, "kpi-card-primary")
    return (
        f'<div class="kpi-card {cls}">'
        f'<div class="kpi-label">{title}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{subtitle}</div>'
        f"</div>"
    )


def format_number_id(val: float, is_int: bool = False) -> str:
    if is_int:
        return f"{int(round(val))}"
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val))}"
    return f"{val:.2f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# 3. Memuat Model & Validasi Awal
# ---------------------------------------------------------------------------
try:
    paket = load_model_packet(str(MODEL_PATH))
except FileNotFoundError:
    st.error(
        "File `model_terbaik.joblib` tidak ditemukan di folder project. "
        "Pastikan file model berada di direktori yang sama dengan `app.py`."
    )
    st.stop()
except Exception as exc:
    st.error(f"Gagal memuat `model_terbaik.joblib`: {exc}")
    st.stop()

kolom_masuk = paket["kolom_masuk"]
kolom_angka = paket.get("kolom_angka", [])
nama_model = paket.get("nama_model", type(paket["model"]).__name__)
nama_kelas = paket.get("nama_kelas", ["Tidak Diabetes", "Diabetes"])
profil_df = paket.get("profil")
isi_angka = paket.get("isi_angka", {})
n_profil = len(profil_df) if isinstance(profil_df, pd.DataFrame) else 0
presets = compute_presets(paket)

# ---------------------------------------------------------------------------
# 4. Sidebar Informasi & Panduan Cepat
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="display:flex;align-items:center;gap:0.65rem;margin-bottom:0.4rem;">'
        '<div style="background:#0F766E;color:#fff;width:40px;height:40px;border-radius:12px;'
        'display:flex;align-items:center;justify-content:center;font-size:1.3rem;">🩺</div>'
        '<div>'
        '<div style="font-weight:800;font-size:1.12rem;color:#0F172A;line-height:1.1;">DiabeCheck</div>'
        '<div style="font-size:0.76rem;color:#64748B;">Skrining Risiko Diabetes ML</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("**Status Model**")
    st.markdown(
        f'<div class="kpi-card kpi-card-primary" style="padding:0.8rem 0.95rem;margin-bottom:0.8rem;">'
        f'<div style="font-size:0.75rem;color:#0F766E;font-weight:700;">● MODEL AKTIF</div>'
        f'<div style="font-size:0.95rem;font-weight:700;color:#0F172A;margin-top:0.15rem;">{nama_model}</div>'
        f'<div style="font-size:0.78rem;color:#64748B;margin-top:0.2rem;">'
        f'{len(kolom_masuk)} fitur medis • {n_profil} sampel referensi</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown("**Panduan Cepat**")
    st.markdown(
        "1. **Prediksi Individu**: Masukkan 1 data pasien atau gunakan tombol contoh cepat.\n"
        "2. **Prediksi Batch**: Unggah file `.csv` atau `.xlsx` untuk memproses banyak pasien sekaligus.\n"
        "3. **Unduh Hasil**: Ekspor hasil prediksi lengkap dalam format CSV atau Excel terformat."
    )

    st.divider()
    st.markdown("**Kolom Wajib CSV / Excel**")
    pills_html = "".join(f'<span class="col-pill">{c}</span>' for c in kolom_masuk)
    st.markdown(pills_html, unsafe_allow_html=True)
    st.caption(
        "Kolom tambahan seperti `ID_Pasien` atau `Nama` tetap dipertahankan di hasil ekspor."
    )

    st.divider()
    st.caption(
        "Catatan Skala Data: Model dilatih dengan **BMI ×10** (mis. `326` = `32.6`) dan "
        "**DiabetesPedigreeFunction ×1000** (mis. `347` = `0.347`). Aplikasi menyediakan opsi "
        "konversi otomatis jika data Anda memakai desimal standar."
    )

# ---------------------------------------------------------------------------
# 5. Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    f'<div class="hero-card">'
    f'<div>'
    f'<div class="hero-title">🩺 DiabeCheck — Prediksi Risiko Diabetes</div>'
    f'<p class="hero-sub">Antarmuka analisis kesehatan berbasis Machine Learning untuk memprediksi '
    f'risiko diabetes secara individu maupun massal melalui unggahan file <b>CSV</b> dan <b>Excel</b>.</p>'
    f'<div class="hero-badges">'
    f'<span class="hero-badge">Model: {nama_model}</span>'
    f'<span class="hero-badge">{len(kolom_masuk)} Fitur Klinis</span>'
    f'<span class="hero-badge">Batch CSV &amp; Excel (.xlsx)</span>'
    f'<span class="hero-badge">Auto-Deteksi Skala Data</span>'
    f'</div></div>'
    f'<div style="text-align:right;min-width:150px;">'
    f'<div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em;'
    f'color:rgba(255,255,255,0.78);font-weight:600;">Data Referensi</div>'
    f'<div style="font-size:2.1rem;font-weight:800;line-height:1.1;margin:0.15rem 0;">{n_profil:,}</div>'
    f'<div style="font-size:0.8rem;color:rgba(255,255,255,0.85);">Sampel profil seimbang</div>'
    f'</div></div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 6. Navigasi Tab Utama
# ---------------------------------------------------------------------------
tab_single, tab_batch, tab_insights = st.tabs(
    ["🔍 Prediksi Individu", "📂 Prediksi Batch (CSV / Excel)", "📊 Wawasan Model"]
)

# ===========================================================================
# TAB 1: PREDIKSI INDIVIDU
# ===========================================================================
with tab_single:
    # Inisialisasi session state untuk input individu
    if "single_std_mode" not in st.session_state:
        st.session_state["single_std_mode"] = False
    for col in kolom_masuk:
        key = f"inp_{col}"
        if key not in st.session_state:
            st.session_state[key] = float(isi_angka.get(col, 0.0))

    def apply_preset(preset_key: str):
        std_on = st.session_state.get("single_std_mode", False)
        vals = presets[preset_key]
        for c in kolom_masuk:
            factor = float(FEATURE_META.get(c, {}).get("scale_factor", 1.0)) if std_on else 1.0
            st.session_state[f"inp_{c}"] = round(float(vals[c]) / factor, 3) if factor > 1.0 else float(vals[c])

    def on_toggle_std_mode():
        # Toggle baru sudah berada di st.session_state["single_std_mode"]
        new_std = st.session_state["single_std_mode"]
        for c in kolom_masuk:
            factor = float(FEATURE_META.get(c, {}).get("scale_factor", 1.0))
            if factor > 1.0:
                cur = float(st.session_state.get(f"inp_{c}", 0.0))
                if new_std:
                    st.session_state[f"inp_{c}"] = round(cur / factor, 3)
                else:
                    st.session_state[f"inp_{c}"] = round(cur * factor, 1)

    ctrl_col1, ctrl_col2 = st.columns([1.35, 1.0], vertical_alignment="center")
    with ctrl_col1:
        st.markdown("**Isi Cepat (Contoh dari Data Referensi):**")
        p1, p2, p3 = st.columns(3)
        p1.button(
            "Contoh Risiko Rendah",
            icon="🟢",
            width="stretch",
            on_click=apply_preset,
            args=("low",),
        )
        p2.button(
            "Nilai Median",
            icon="⚖️",
            width="stretch",
            on_click=apply_preset,
            args=("median",),
        )
        p3.button(
            "Contoh Risiko Tinggi",
            icon="🔴",
            width="stretch",
            on_click=apply_preset,
            args=("high",),
        )
    with ctrl_col2:
        std_mode = st.toggle(
            "Input BMI & DPF dalam desimal standar (mis. 32.6 & 0.347)",
            key="single_std_mode",
            on_change=on_toggle_std_mode,
            help="Nonaktif = format skala asli model (BMI 191–573, DPF 1–2329). "
            "Aktif = format desimal medis umum yang otomatis dikonversi ke skala model.",
        )

    metabolic_cols = [c for c in kolom_masuk if FEATURE_META.get(c, {}).get("group") == "Metabolik & Gula Darah"]
    physical_cols = [c for c in kolom_masuk if c not in metabolic_cols]

    with st.form("form_prediksi_individu"):
        left_box, right_box = st.columns(2, gap="large")

        with left_box:
            st.markdown(
                '<div class="section-title">Profil Fisik &amp; Riwayat</div>'
                '<div class="section-caption">Parameter antropometri, usia, dan tekanan darah pasien.</div>',
                unsafe_allow_html=True,
            )
            for col in physical_cols:
                meta = FEATURE_META.get(col, {})
                label = f"{meta.get('label', col)} ({meta.get('unit', '')})" if meta.get("unit") else col
                if col in kolom_angka:
                    min_v, max_v, step_v = get_feature_bounds(col, paket, std_mode)
                    cur_val = float(st.session_state.get(f"inp_{col}", isi_angka.get(col, min_v)))
                    cur_val = min(max(cur_val, min_v), max_v)
                    st.session_state[f"inp_{col}"] = cur_val
                    st.number_input(
                        label,
                        min_value=min_v,
                        max_value=max_v,
                        step=step_v,
                        key=f"inp_{col}",
                        help=meta.get("help"),
                    )
                    if meta.get("scale_factor", 1.0) > 1.0:
                        sf = float(meta["scale_factor"])
                        shown = st.session_state[f"inp_{col}"]
                        if std_mode:
                            st.markdown(
                                f'<div class="scale-hint">→ Nilai ke model: {shown * sf:.0f} (skala ×{int(sf)})</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f'<div class="scale-hint">≈ Setara {shown / sf:.1f} {meta.get("unit", "")} (skala asli model)</div>',
                                unsafe_allow_html=True,
                            )
                else:
                    opsi = paket.get("kategori_dikenal", {}).get(col, [])
                    st.selectbox(label, opsi, key=f"inp_{col}")

        with right_box:
            st.markdown(
                '<div class="section-title">Metabolik &amp; Gula Darah</div>'
                '<div class="section-caption">Indikator laboratorium utama yang paling memengaruhi prediksi.</div>',
                unsafe_allow_html=True,
            )
            for col in metabolic_cols:
                meta = FEATURE_META.get(col, {})
                label = f"{meta.get('label', col)} ({meta.get('unit', '')})" if meta.get("unit") else col
                if col in kolom_angka:
                    min_v, max_v, step_v = get_feature_bounds(col, paket, std_mode)
                    cur_val = float(st.session_state.get(f"inp_{col}", isi_angka.get(col, min_v)))
                    cur_val = min(max(cur_val, min_v), max_v)
                    st.session_state[f"inp_{col}"] = cur_val
                    st.number_input(
                        label,
                        min_value=min_v,
                        max_value=max_v,
                        step=step_v,
                        key=f"inp_{col}",
                        help=meta.get("help"),
                    )
                    if meta.get("scale_factor", 1.0) > 1.0:
                        sf = float(meta["scale_factor"])
                        shown = st.session_state[f"inp_{col}"]
                        if std_mode:
                            st.markdown(
                                f'<div class="scale-hint">→ Nilai ke model: {shown * sf:.0f} (skala ×{int(sf)})</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f'<div class="scale-hint">≈ Setara {shown / sf:.3f} (skala asli model)</div>',
                                unsafe_allow_html=True,
                            )
                else:
                    opsi = paket.get("kategori_dikenal", {}).get(col, [])
                    st.selectbox(label, opsi, key=f"inp_{col}")

            st.markdown(
                '<div class="info-strip" style="margin-top:0.85rem;">'
                '<b>Tips:</b> Fitur paling berpengaruh pada model ini adalah '
                '<b>Insulin</b>, <b>SkinThickness</b>, dan <b>Glucose</b>. '
                'Lihat detail lengkap di tab <i>Wawasan Model</i>.</div>',
                unsafe_allow_html=True,
            )

        submit_single = st.form_submit_button(
            "Jalankan Prediksi Risiko",
            type="primary",
            icon="🩺",
            width="stretch",
        )

    if submit_single:
        input_row = {col: st.session_state[f"inp_{col}"] for col in kolom_masuk}
        df_single = pd.DataFrame([input_row])
        result = preprocess_and_predict(df_single, paket, convert_decimal_scale=std_mode)
        st.session_state["last_single_result"] = {
            "result": result,
            "raw_input": input_row,
            "std_mode": std_mode,
        }

    if "last_single_result" in st.session_state:
        saved = st.session_state["last_single_result"]
        res = saved["result"]
        pred_cls = int(res["preds"][0])
        label_pred = res["labels"][0]
        p_ya = float(res["prob_ya"][0])
        p_tidak = float(res["prob_tidak"][0])
        conf = float(res["confidence"][0])
        tier = res["risk_tiers"][0]
        model_features = res["processed_features"].iloc[0]

        st.markdown("---")
        st.markdown("### Hasil Analisis Individu")

        if pred_cls == 1:
            pill_cls = "pill-risk" if p_ya >= 0.7 else "pill-warn"
            card_cls = "verdict-risk"
            title_color = "#9F1239"
            verdict_msg = (
                "Model mendeteksi pola indikator yang mengarah pada <b>risiko diabetes</b>. "
                "Disarankan untuk melakukan konsultasi dan pemeriksaan laboratorium lanjutan dengan tenaga medis."
            )
            icon_verdict = "⚠️"
        else:
            pill_cls = "pill-safe" if p_ya < 0.4 else "pill-warn"
            card_cls = "verdict-safe"
            title_color = "#065F46"
            verdict_msg = (
                "Model memprediksi pasien <b>tidak terindikasi diabetes</b> berdasarkan parameter yang dimasukkan. "
                "Tetap jaga pola makan seimbang, aktivitas fisik rutin, dan pemeriksaan kesehatan berkala."
            )
            icon_verdict = "✅"

        st.markdown(
            f'<div class="verdict-card {card_cls}">'
            f'<span class="verdict-pill {pill_cls}">{tier}</span>'
            f'<div class="verdict-title" style="color:{title_color};">{icon_verdict} Hasil Prediksi: {label_pred}</div>'
            f'<p class="verdict-desc">{verdict_msg}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )

        k1, k2, k3 = st.columns(3)
        k1.markdown(
            render_kpi(
                "Probabilitas Diabetes",
                f"{p_ya * 100:.1f}%",
                "Estimasi peluang kelas Diabetes",
                "risk" if p_ya >= 0.5 else "safe",
            ),
            unsafe_allow_html=True,
        )
        k2.markdown(
            render_kpi(
                "Probabilitas Tidak Diabetes",
                f"{p_tidak * 100:.1f}%",
                "Estimasi peluang kelas Tidak Diabetes",
                "safe" if p_tidak > 0.5 else "warn",
            ),
            unsafe_allow_html=True,
        )
        k3.markdown(
            render_kpi(
                "Tingkat Keyakinan Model",
                f"{conf * 100:.1f}%",
                f"Berdasarkan {nama_model}",
                "primary",
            ),
            unsafe_allow_html=True,
        )

        st.write("")
        ch_left, ch_right = st.columns([1.0, 1.45], gap="large")

        with ch_left:
            st.markdown("#### Distribusi Probabilitas")
            df_prob = pd.DataFrame(
                {
                    "Kelas": ["Tidak Diabetes", "Diabetes"],
                    "Probabilitas": [p_tidak * 100, p_ya * 100],
                }
            )
            donut = (
                alt.Chart(df_prob)
                .mark_arc(innerRadius=68, outerRadius=106, cornerRadius=6)
                .encode(
                    theta=alt.Theta("Probabilitas:Q", stack=True),
                    color=alt.Color(
                        "Kelas:N",
                        scale=alt.Scale(
                            domain=["Tidak Diabetes", "Diabetes"],
                            range=[COLOR_SAFE, COLOR_RISK],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("Kelas:N"),
                        alt.Tooltip("Probabilitas:Q", format=".1f", title="Probabilitas (%)"),
                    ],
                )
                .properties(height=270)
            )
            center_text = (
                alt.Chart(pd.DataFrame({"text": [f"{p_ya * 100:.1f}%"], "sub": ["Risiko"]}))
                .mark_text(fontSize=28, fontWeight="bold", color=COLOR_RISK if pred_cls == 1 else COLOR_SAFE, dy=-6)
                .encode(text="text:N")
            )
            center_sub = (
                alt.Chart(pd.DataFrame({"sub": ["Peluang Diabetes"]}))
                .mark_text(fontSize=12, color=COLOR_SLATE, dy=18)
                .encode(text="sub:N")
            )
            st.altair_chart(donut + center_text + center_sub, width="stretch")

        with ch_right:
            st.markdown("#### Perbandingan dengan Median Data Referensi")
            if isinstance(profil_df, pd.DataFrame) and len(profil_df) > 0:
                comp_rows = []
                for col in kolom_masuk:
                    val_pasien = float(model_features[col])
                    med_no = float(profil_df.loc[profil_df["kelas"] == "Tidak Diabetes", col].median())
                    med_yes = float(profil_df.loc[profil_df["kelas"] == "Diabetes", col].median())
                    col_min = float(profil_df[col].min())
                    col_max = float(profil_df[col].max())
                    rng = col_max - col_min if col_max > col_min else 1.0
                    short_name = FEATURE_META.get(col, {}).get("short", col)
                    comp_rows.append(
                        {
                            "Fitur": short_name,
                            "Pasien (Skala Model)": round(val_pasien, 2),
                            "Median Tidak Diabetes": round(med_no, 2),
                            "Median Diabetes": round(med_yes, 2),
                            "Posisi Persentil (%)": round(float((profil_df[col] <= val_pasien).mean() * 100), 1),
                            "Skor Norm": max(0.0, min(100.0, (val_pasien - col_min) / rng * 100)),
                            "Norm Tidak": (med_no - col_min) / rng * 100,
                            "Norm Ya": (med_yes - col_min) / rng * 100,
                        }
                    )
                df_comp = pd.DataFrame(comp_rows)

                base = alt.Chart(df_comp).encode(
                    y=alt.Y("Fitur:N", sort=None, title=None),
                )
                bar = base.mark_bar(height=18, cornerRadiusEnd=5, color="#0F766E", opacity=0.85).encode(
                    x=alt.X(
                        "Posisi Persentil (%):Q",
                        scale=alt.Scale(domain=[0, 100]),
                        title="Persentil Pasien terhadap Data Referensi (0–100%)",
                    ),
                    tooltip=[
                        "Fitur:N",
                        alt.Tooltip("Pasien (Skala Model):Q", title="Nilai Pasien"),
                        alt.Tooltip("Median Tidak Diabetes:Q", title="Median Sehat"),
                        alt.Tooltip("Median Diabetes:Q", title="Median Diabetes"),
                        alt.Tooltip("Posisi Persentil (%):Q", title="Persentil (%)"),
                    ],
                )
                st.altair_chart(bar.properties(height=270), width="stretch")

                with st.expander("Lihat tabel perbandingan angka lengkap"):
                    st.dataframe(
                        df_comp[
                            [
                                "Fitur",
                                "Pasien (Skala Model)",
                                "Median Tidak Diabetes",
                                "Median Diabetes",
                                "Posisi Persentil (%)",
                            ]
                        ],
                        hide_index=True,
                        width="stretch",
                    )


# ===========================================================================
# TAB 2: PREDIKSI BATCH (CSV / EXCEL)
# ===========================================================================
with tab_batch:
    st.markdown(
        '<div class="section-title">Prediksi Massal dari File CSV atau Excel</div>'
        '<div class="section-caption">Unggah banyak data pasien sekaligus untuk dianalisis, divisualisasikan, '
        'dan diunduh hasilnya dalam format CSV atau Excel (.xlsx).</div>',
        unsafe_allow_html=True,
    )

    # Panel Unduh Template
    with st.container(border=True):
        t_left, t_mid, t_right = st.columns([2.2, 1.0, 1.0], vertical_alignment="center")
        with t_left:
            st.markdown("**Belum punya file data? Unduh template siap pakai**")
            template_std = st.checkbox(
                "Gunakan skala desimal standar (BMI 32.6, DPF 0.347) pada template",
                value=False,
                key="template_std_chk",
            )
        tmpl_df = build_template_df(paket, std_mode=template_std)
        with t_mid:
            st.download_button(
                "Template CSV",
                data=tmpl_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="template_prediksi_diabetes.csv",
                mime="text/csv",
                icon="📄",
                width="stretch",
            )
        with t_right:
            st.download_button(
                "Template Excel",
                data=build_excel_bytes(tmpl_df),
                file_name="template_prediksi_diabetes.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon="📊",
                width="stretch",
            )

    st.write("")
    uploaded_file = st.file_uploader(
        "Unggah file data pasien (.csv atau .xlsx)",
        type=["csv", "xlsx", "xls"],
        help="Pastikan file memiliki baris header di baris pertama dan kolom fitur kesehatan yang dibutuhkan model.",
    )

    if uploaded_file is None:
        st.session_state.pop("batch_result_payload", None)
        st.info(
            "Silakan unggah file **CSV** atau **Excel (.xlsx)** di atas. "
            "Anda juga bisa mengunduh **Template Excel / CSV** terlebih dahulu lalu mengunggahnya kembali untuk uji coba cepat."
        )
    else:
        file_name = uploaded_file.name
        ext = Path(file_name).suffix.lower()
        raw_bytes = uploaded_file.getvalue()

        df_uploaded = None
        read_info = ""
        selected_sheet = None

        try:
            if ext == ".csv":
                df_uploaded, read_info = read_csv_smart(raw_bytes)
            elif ext == ".xlsx":
                xls = pd.ExcelFile(io.BytesIO(raw_bytes), engine="openpyxl")
                sheets = xls.sheet_names
                if len(sheets) > 1:
                    selected_sheet = st.selectbox(
                        "File Excel memiliki beberapa sheet. Pilih sheet yang akan diprediksi:",
                        sheets,
                    )
                else:
                    selected_sheet = sheets[0]
                df_uploaded = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=selected_sheet, engine="openpyxl")
                read_info = f"Sheet: {selected_sheet}"
            elif ext == ".xls":
                st.error(
                    "Format `.xls` (Excel lama) tidak didukung secara langsung. "
                    "Silakan simpan ulang file sebagai **`.xlsx`** atau **`.csv`**, lalu unggah kembali."
                )
            else:
                st.error(f"Ekstensi file `{ext}` tidak didukung. Gunakan `.csv` atau `.xlsx`.")
        except Exception as exc:
            st.error(f"Gagal membaca file `{file_name}`: {exc}")

        if df_uploaded is not None:
            if len(df_uploaded) == 0:
                st.warning("File yang diunggah tidak memiliki baris data (kosong).")
            else:
                # Bersihkan whitespace pada nama kolom
                df_uploaded.columns = [str(c).strip() for c in df_uploaded.columns]

                # Reset cache hasil lama jika file atau sheet berubah
                file_sig = f"{file_name}|{selected_sheet}|{len(raw_bytes)}"
                if st.session_state.get("batch_file_sig") != file_sig:
                    st.session_state["batch_file_sig"] = file_sig
                    st.session_state.pop("batch_result_payload", None)

                m1, m2, m3 = st.columns(3)
                m1.markdown(
                    render_kpi("Baris Data", f"{len(df_uploaded):,}", file_name, "primary"),
                    unsafe_allow_html=True,
                )
                m2.markdown(
                    render_kpi("Total Kolom", f"{len(df_uploaded.columns)}", read_info, "primary"),
                    unsafe_allow_html=True,
                )
                # Auto-mapping kolom
                auto_map = auto_map_columns(list(df_uploaded.columns), kolom_masuk)
                matched_count = sum(1 for v in auto_map.values() if v is not None)
                m3.markdown(
                    render_kpi(
                        "Kolom Fitur Cocok",
                        f"{matched_count} / {len(kolom_masuk)}",
                        "Semua siap" if matched_count == len(kolom_masuk) else "Perlu penyesuaian/imputasi",
                        "safe" if matched_count == len(kolom_masuk) else "warn",
                    ),
                    unsafe_allow_html=True,
                )

                st.write("")

                # Panel Pemetaan Kolom (terbuka otomatis jika ada kolom yang belum cocok)
                final_map = dict(auto_map)
                missing_cols = [c for c, src in auto_map.items() if src is None]
                with st.expander(
                    "Pemetaan Kolom Fitur Model"
                    + (f" — {len(missing_cols)} kolom belum cocok!" if missing_cols else " (Otomatis Cocok ✓)"),
                    expanded=len(missing_cols) > 0,
                ):
                    st.caption(
                        "Pastikan setiap fitur model terhubung ke kolom yang tepat pada file Anda. "
                        "Kolom yang tidak dipilih akan diisi otomatis dengan nilai median model."
                    )
                    map_cols_ui = st.columns(2)
                    options_src = ["(Isi median default model)"] + list(df_uploaded.columns)
                    for idx, req_col in enumerate(kolom_masuk):
                        cur_src = auto_map[req_col]
                        default_idx = options_src.index(cur_src) if cur_src in options_src else 0
                        with map_cols_ui[idx % 2]:
                            chosen = st.selectbox(
                                f"{req_col} — {FEATURE_META.get(req_col, {}).get('short', req_col)}",
                                options=options_src,
                                index=default_idx,
                                key=f"map_{file_sig}_{req_col}",
                            )
                            final_map[req_col] = None if chosen == options_src[0] else chosen

                # Bangun DataFrame fitur sesuai pemetaan
                df_mapped = pd.DataFrame(index=df_uploaded.index)
                for req_col, src_col in final_map.items():
                    if src_col is not None and src_col in df_uploaded.columns:
                        df_mapped[req_col] = df_uploaded[src_col]
                    else:
                        df_mapped[req_col] = np.nan

                # Deteksi skala desimal standar (BMI / DPF)
                is_decimal_detected, scale_reasons = detect_decimal_scale(df_mapped)
                if is_decimal_detected:
                    st.warning(
                        "**Terdeteksi format desimal standar:** "
                        + " | ".join(scale_reasons)
                        + ". Centang opsi konversi di bawah agar nilai sesuai dengan skala pelatihan model."
                    )
                convert_batch_scale = st.checkbox(
                    "Konversi skala desimal standar ke skala model (BMI ×10 dan DiabetesPedigreeFunction ×1000)",
                    value=is_decimal_detected,
                    key=f"conv_{file_sig}",
                )

                # Deteksi kolom label aktual (opsional untuk evaluasi akurasi)
                used_src_cols = {v for v in final_map.values() if v is not None}
                detected_target = find_target_column(list(df_uploaded.columns), used_src_cols)
                eval_target_col = None
                if detected_target is not None:
                    use_eval = st.checkbox(
                        f"Evaluasi akurasi prediksi menggunakan kolom label `{detected_target}`",
                        value=True,
                        key=f"eval_{file_sig}",
                    )
                    if use_eval:
                        eval_target_col = detected_target

                # Pratinjau Data Mentah
                with st.expander(f"Pratinjau data unggahan ({min(10, len(df_uploaded))} baris pertama)", expanded=False):
                    st.dataframe(df_uploaded.head(10), width="stretch", hide_index=True)

                # Tombol Eksekusi Batch
                run_batch = st.button(
                    f"Jalankan Prediksi untuk {len(df_uploaded):,} Data",
                    type="primary",
                    icon="🚀",
                    width="stretch",
                )

                if run_batch:
                    with st.spinner("Memproses data dan menjalankan prediksi model..."):
                        batch_res = preprocess_and_predict(
                            df_mapped,
                            paket,
                            convert_decimal_scale=convert_batch_scale,
                        )
                        df_out = df_uploaded.copy()
                        df_out["Hasil_Prediksi"] = batch_res["labels"]
                        df_out["Probabilitas_Diabetes_%"] = np.round(batch_res["prob_ya"] * 100, 2)
                        df_out["Probabilitas_Tidak_Diabetes_%"] = np.round(batch_res["prob_tidak"] * 100, 2)
                        df_out["Keyakinan_Model_%"] = np.round(batch_res["confidence"] * 100, 2)
                        df_out["Tingkat_Risiko"] = batch_res["risk_tiers"]

                        st.session_state["batch_result_payload"] = {
                            "df_out": df_out,
                            "preds": batch_res["preds"],
                            "prob_ya": batch_res["prob_ya"],
                            "missing_report": batch_res["missing_report"],
                            "processed_features": batch_res["processed_features"],
                            "eval_target_col": eval_target_col,
                            "file_name": file_name,
                            "convert_scale": convert_batch_scale,
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        }

                # Tampilkan Hasil Batch jika tersedia
                if "batch_result_payload" in st.session_state:
                    payload = st.session_state["batch_result_payload"]
                    df_out = payload["df_out"]
                    missing_report = payload["missing_report"]
                    total_n = len(df_out)
                    n_diab = int((df_out["Hasil_Prediksi"] == nama_kelas[1]).sum())
                    n_safe = int((df_out["Hasil_Prediksi"] == nama_kelas[0]).sum())
                    pct_diab = (n_diab / total_n * 100) if total_n > 0 else 0.0
                    pct_safe = (n_safe / total_n * 100) if total_n > 0 else 0.0
                    avg_prob = float(df_out["Probabilitas_Diabetes_%"].mean()) if total_n > 0 else 0.0

                    st.markdown("---")
                    st.markdown("### Ringkasan Hasil Prediksi Batch")

                    if missing_report:
                        miss_txt = ", ".join(f"`{k}` ({v} kosong)" for k, v in missing_report.items())
                        st.info(
                            f"Beberapa nilai kosong/tidak valid diimputasi otomatis menggunakan median model: {miss_txt}"
                        )

                    b1, b2, b3, b4 = st.columns(4)
                    b1.markdown(
                        render_kpi("Total Data Diproses", f"{total_n:,}", "Baris berhasil diprediksi", "primary"),
                        unsafe_allow_html=True,
                    )
                    b2.markdown(
                        render_kpi(
                            "Terindikasi Diabetes",
                            f"{n_diab:,}",
                            f"{pct_diab:.1f}% dari total data",
                            "risk",
                        ),
                        unsafe_allow_html=True,
                    )
                    b3.markdown(
                        render_kpi(
                            "Tidak Diabetes",
                            f"{n_safe:,}",
                            f"{pct_safe:.1f}% dari total data",
                            "safe",
                        ),
                        unsafe_allow_html=True,
                    )
                    b4.markdown(
                        render_kpi(
                            "Rata-rata Risiko",
                            f"{avg_prob:.1f}%",
                            "Rata-rata probabilitas diabetes",
                            "warn" if avg_prob >= 50 else "primary",
                        ),
                        unsafe_allow_html=True,
                    )

                    st.write("")

                    # Visualisasi Batch
                    vc1, vc2 = st.columns([1.0, 1.35], gap="large")
                    with vc1:
                        st.markdown("#### Proporsi Hasil Prediksi")
                        df_pie = pd.DataFrame(
                            {
                                "Hasil": [nama_kelas[0], nama_kelas[1]],
                                "Jumlah": [n_safe, n_diab],
                                "Persen": [pct_safe, pct_diab],
                            }
                        )
                        pie = (
                            alt.Chart(df_pie)
                            .mark_arc(innerRadius=64, outerRadius=105, cornerRadius=5)
                            .encode(
                                theta=alt.Theta("Jumlah:Q"),
                                color=alt.Color(
                                    "Hasil:N",
                                    scale=alt.Scale(
                                        domain=[nama_kelas[0], nama_kelas[1]],
                                        range=[COLOR_SAFE, COLOR_RISK],
                                    ),
                                    legend=alt.Legend(orient="bottom", title=None),
                                ),
                                tooltip=[
                                    "Hasil:N",
                                    alt.Tooltip("Jumlah:Q", format=","),
                                    alt.Tooltip("Persen:Q", format=".1f", title="Persentase (%)"),
                                ],
                            )
                            .properties(height=275)
                        )
                        txt_total = (
                            alt.Chart(pd.DataFrame({"t": [f"{total_n:,}"]}))
                            .mark_text(fontSize=26, fontWeight="bold", color="#0F172A", dy=-6)
                            .encode(text="t:N")
                        )
                        txt_sub = (
                            alt.Chart(pd.DataFrame({"s": ["Total Pasien"]}))
                            .mark_text(fontSize=12, color=COLOR_SLATE, dy=18)
                            .encode(text="s:N")
                        )
                        st.altair_chart(pie + txt_total + txt_sub, width="stretch")

                    with vc2:
                        st.markdown("#### Sebaran Probabilitas Risiko Diabetes")
                        hist = (
                            alt.Chart(df_out)
                            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, opacity=0.88)
                            .encode(
                                x=alt.X(
                                    "Probabilitas_Diabetes_%:Q",
                                    bin=alt.Bin(maxbins=12, extent=[0, 100]),
                                    title="Probabilitas Diabetes (%)",
                                ),
                                y=alt.Y("count():Q", title="Jumlah Pasien"),
                                color=alt.Color(
                                    "Hasil_Prediksi:N",
                                    scale=alt.Scale(
                                        domain=[nama_kelas[0], nama_kelas[1]],
                                        range=[COLOR_SAFE, COLOR_RISK],
                                    ),
                                    legend=alt.Legend(orient="bottom", title=None),
                                ),
                                tooltip=[
                                    alt.Tooltip("count():Q", title="Jumlah Pasien"),
                                    alt.Tooltip("Hasil_Prediksi:N", title="Prediksi"),
                                ],
                            )
                            .properties(height=275)
                        )
                        st.altair_chart(hist, width="stretch")

                    # Scatter Plot Eksplorasi Fitur
                    if len(kolom_angka) >= 2 and total_n >= 3:
                        with st.expander("Visualisasi sebaran 2 fitur medis berdasarkan hasil prediksi"):
                            sc_x_default = kolom_angka.index("Glucose") if "Glucose" in kolom_angka else 0
                            sc_y_default = kolom_angka.index("Insulin") if "Insulin" in kolom_angka else min(1, len(kolom_angka) - 1)
                            sx1, sx2 = st.columns(2)
                            x_feat = sx1.selectbox("Sumbu X", kolom_angka, index=sc_x_default, key="batch_sx")
                            y_feat = sx2.selectbox("Sumbu Y", kolom_angka, index=sc_y_default, key="batch_sy")
                            df_sc = payload["processed_features"][[x_feat, y_feat]].copy()
                            df_sc["Hasil_Prediksi"] = df_out["Hasil_Prediksi"].values
                            df_sc["Probabilitas_Diabetes_%"] = df_out["Probabilitas_Diabetes_%"].values
                            scatter = (
                                alt.Chart(df_sc)
                                .mark_circle(size=75, opacity=0.78)
                                .encode(
                                    x=alt.X(f"{x_feat}:Q", title=x_feat),
                                    y=alt.Y(f"{y_feat}:Q", title=y_feat),
                                    color=alt.Color(
                                        "Hasil_Prediksi:N",
                                        scale=alt.Scale(
                                            domain=[nama_kelas[0], nama_kelas[1]],
                                            range=[COLOR_SAFE, COLOR_RISK],
                                        ),
                                        legend=alt.Legend(title="Prediksi"),
                                    ),
                                    tooltip=[
                                        alt.Tooltip(f"{x_feat}:Q"),
                                        alt.Tooltip(f"{y_feat}:Q"),
                                        "Hasil_Prediksi:N",
                                        alt.Tooltip("Probabilitas_Diabetes_%:Q", title="Risiko (%)"),
                                    ],
                                )
                                .properties(height=300)
                                .interactive()
                            )
                            st.altair_chart(scatter, width="stretch")

                    # Evaluasi Ground-Truth Opsional
                    eval_col = payload.get("eval_target_col")
                    if eval_col and eval_col in df_out.columns:
                        y_true = parse_ground_truth(df_out[eval_col])
                        valid_mask = y_true.notna()
                        if int(valid_mask.sum()) >= 2:
                            yt = y_true[valid_mask].astype(int).values
                            yp = payload["preds"][valid_mask.values]
                            acc = accuracy_score(yt, yp)
                            prec = precision_score(yt, yp, zero_division=0)
                            rec = recall_score(yt, yp, zero_division=0)
                            f1 = f1_score(yt, yp, zero_division=0)
                            cm = confusion_matrix(yt, yp, labels=[0, 1])

                            st.markdown(f"#### Evaluasi Terhadap Label Aktual (`{eval_col}`)")
                            ev1, ev2 = st.columns([1.25, 1.0], gap="large")
                            with ev1:
                                ec1, ec2 = st.columns(2)
                                ec1.markdown(render_kpi("Akurasi", f"{acc * 100:.1f}%", f"{int(valid_mask.sum())} data berlabel", "primary"), unsafe_allow_html=True)
                                ec2.markdown(render_kpi("F1-Score", f"{f1 * 100:.1f}%", "Keseimbangan presisi & recall", "primary"), unsafe_allow_html=True)
                                st.write("")
                                ec3, ec4 = st.columns(2)
                                ec3.markdown(render_kpi("Presisi", f"{prec * 100:.1f}%", "Ketepatan prediksi positif", "safe"), unsafe_allow_html=True)
                                ec4.markdown(render_kpi("Recall", f"{rec * 100:.1f}%", "Sensitivitas deteksi diabetes", "warn"), unsafe_allow_html=True)
                            with ev2:
                                cm_df = pd.DataFrame(
                                    [
                                        {"Aktual": nama_kelas[0], "Prediksi": nama_kelas[0], "Jumlah": int(cm[0, 0])},
                                        {"Aktual": nama_kelas[0], "Prediksi": nama_kelas[1], "Jumlah": int(cm[0, 1])},
                                        {"Aktual": nama_kelas[1], "Prediksi": nama_kelas[0], "Jumlah": int(cm[1, 0])},
                                        {"Aktual": nama_kelas[1], "Prediksi": nama_kelas[1], "Jumlah": int(cm[1, 1])},
                                    ]
                                )
                                hm = (
                                    alt.Chart(cm_df)
                                    .mark_rect(cornerRadius=6)
                                    .encode(
                                        x=alt.X("Prediksi:N", title="Hasil Prediksi"),
                                        y=alt.Y("Aktual:N", title="Label Aktual"),
                                        color=alt.Color(
                                            "Jumlah:Q",
                                            scale=alt.Scale(scheme="tealblues"),
                                            legend=None,
                                        ),
                                        tooltip=["Aktual:N", "Prediksi:N", "Jumlah:Q"],
                                    )
                                )
                                hm_txt = (
                                    alt.Chart(cm_df)
                                    .mark_text(fontSize=18, fontWeight="bold")
                                    .encode(
                                        x="Prediksi:N",
                                        y="Aktual:N",
                                        text="Jumlah:Q",
                                        color=alt.condition(
                                            alt.datum.Jumlah > float(cm.max()) * 0.5,
                                            alt.value("#FFFFFF"),
                                            alt.value("#0F172A"),
                                        ),
                                    )
                                )
                                st.altair_chart((hm + hm_txt).properties(height=210), width="stretch")

                    # Filter & Tabel Hasil
                    st.markdown("#### Tabel Hasil Prediksi Detail")
                    f1, f2, f3 = st.columns([1.0, 1.0, 1.4])
                    filter_status = f1.selectbox(
                        "Filter Status Prediksi",
                        ["Semua", nama_kelas[1], nama_kelas[0]],
                        key="batch_filter_status",
                    )
                    filter_risk = f2.selectbox(
                        "Filter Tingkat Risiko",
                        ["Semua", "Risiko Tinggi", "Risiko Sedang", "Risiko Rendah"],
                        key="batch_filter_risk",
                    )
                    search_txt = f3.text_input(
                        "Cari teks (mis. ID / Nama)",
                        placeholder="Ketik kata kunci...",
                        key="batch_search_txt",
                    )

                    df_view = df_out.copy()
                    if filter_status != "Semua":
                        df_view = df_view[df_view["Hasil_Prediksi"] == filter_status]
                    if filter_risk != "Semua":
                        df_view = df_view[df_view["Tingkat_Risiko"] == filter_risk]
                    if search_txt.strip():
                        q = search_txt.strip().lower()
                        mask = df_view.astype(str).apply(lambda col: col.str.lower().str.contains(q, na=False)).any(axis=1)
                        df_view = df_view[mask]

                    # Urutkan kolom hasil di depan setelah kolom identitas agar mudah dibaca
                    id_cols = [c for c in df_out.columns if c not in kolom_masuk and c not in (
                        "Hasil_Prediksi",
                        "Probabilitas_Diabetes_%",
                        "Probabilitas_Tidak_Diabetes_%",
                        "Keyakinan_Model_%",
                        "Tingkat_Risiko",
                    )]
                    ordered_cols = (
                        id_cols
                        + [
                            "Hasil_Prediksi",
                            "Tingkat_Risiko",
                            "Probabilitas_Diabetes_%",
                            "Keyakinan_Model_%",
                        ]
                        + [c for c in df_out.columns if c not in id_cols and c not in (
                            "Hasil_Prediksi",
                            "Tingkat_Risiko",
                            "Probabilitas_Diabetes_%",
                            "Keyakinan_Model_%",
                        )]
                    )

                    st.caption(f"Menampilkan **{len(df_view):,}** dari **{total_n:,}** baris data.")
                    st.dataframe(
                        df_view[ordered_cols],
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "Hasil_Prediksi": st.column_config.TextColumn("Prediksi", width="medium"),
                            "Tingkat_Risiko": st.column_config.TextColumn("Tingkat Risiko", width="medium"),
                            "Probabilitas_Diabetes_%": st.column_config.ProgressColumn(
                                "Probabilitas Diabetes (%)",
                                format="%.1f%%",
                                min_value=0,
                                max_value=100,
                            ),
                            "Probabilitas_Tidak_Diabetes_%": st.column_config.NumberColumn(
                                "Prob. Tidak Diabetes (%)",
                                format="%.1f%%",
                            ),
                            "Keyakinan_Model_%": st.column_config.NumberColumn(
                                "Keyakinan (%)",
                                format="%.1f%%",
                            ),
                        },
                    )

                    # Tombol Unduh Hasil
                    st.write("")
                    base_stem = Path(payload["file_name"]).stem
                    summary_rows = [
                        ("File Sumber", payload["file_name"]),
                        ("Waktu Prediksi", payload["timestamp"]),
                        ("Model Digunakan", nama_model),
                        ("Konversi Skala Desimal", "Ya (BMI ×10, DPF ×1000)" if payload["convert_scale"] else "Tidak (Skala Asli Model)"),
                        ("Total Data Diproses", str(total_n)),
                        (f"Prediksi {nama_kelas[1]}", f"{n_diab} ({pct_diab:.1f}%)"),
                        (f"Prediksi {nama_kelas[0]}", f"{n_safe} ({pct_safe:.1f}%)"),
                        ("Rata-rata Probabilitas Diabetes", f"{avg_prob:.2f}%"),
                    ]

                    dl1, dl2 = st.columns(2)
                    with dl1:
                        st.download_button(
                            "Unduh Semua Hasil (CSV)",
                            data=df_out[ordered_cols].to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"hasil_prediksi_{base_stem}.csv",
                            mime="text/csv",
                            type="primary",
                            icon="📥",
                            width="stretch",
                        )
                    with dl2:
                        st.download_button(
                            "Unduh Semua Hasil + Ringkasan (Excel)",
                            data=build_excel_bytes(df_out[ordered_cols], summary_rows=summary_rows),
                            file_name=f"hasil_prediksi_{base_stem}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            type="secondary",
                            icon="📊",
                            width="stretch",
                        )


# ===========================================================================
# TAB 3: WAWASAN MODEL
# ===========================================================================
with tab_insights:
    st.markdown(
        '<div class="section-title">Profil &amp; Interpretasi Model Machine Learning</div>'
        '<div class="section-caption">Informasi transparansi tentang arsitektur model, kontribusi setiap fitur, '
        'dan distribusi data referensi pelatihan.</div>',
        unsafe_allow_html=True,
    )

    model = paket["model"]
    i1, i2, i3, i4 = st.columns(4)
    i1.markdown(render_kpi("Algoritma Model", nama_model, "Tersimpan di model_terbaik.joblib", "primary"), unsafe_allow_html=True)
    i2.markdown(render_kpi("Jumlah Fitur", f"{len(kolom_masuk)}", "Seluruhnya fitur numerik", "primary"), unsafe_allow_html=True)
    i3.markdown(
        render_kpi("Penskalaan", type(paket.get("penskala")).__name__ if paket.get("penskala") else "Tidak Ada", "Preprocessing otomatis", "safe"),
        unsafe_allow_html=True,
    )
    i4.markdown(render_kpi("Sampel Referensi", f"{n_profil:,}", "300 Diabetes • 300 Tidak" if n_profil == 600 else "Profil dataset", "warn"), unsafe_allow_html=True)

    st.write("")
    in_left, in_right = st.columns(2, gap="large")

    with in_left:
        st.markdown("#### Tingkat Kepentingan Fitur (Feature Importance)")
        if hasattr(model, "feature_importances_"):
            fi_df = pd.DataFrame(
                {
                    "Fitur": paket["kolom_akhir"],
                    "Label": [FEATURE_META.get(c, {}).get("short", c) for c in paket["kolom_akhir"]],
                    "Importance": model.feature_importances_ * 100,
                }
            ).sort_values("Importance", ascending=False)
            fi_chart = (
                alt.Chart(fi_df)
                .mark_bar(cornerRadiusEnd=6, color=COLOR_PRIMARY)
                .encode(
                    x=alt.X("Importance:Q", title="Kontribusi Relatif (%)"),
                    y=alt.Y("Label:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("Fitur:N", title="Kolom Asli"),
                        alt.Tooltip("Importance:Q", format=".2f", title="Kontribusi (%)"),
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(fi_chart, width="stretch")
        else:
            st.info("Model ini tidak menyediakan atribut `feature_importances_`.")

    with in_right:
        st.markdown("#### Distribusi Fitur pada Data Referensi")
        if isinstance(profil_df, pd.DataFrame) and len(profil_df) > 0:
            selected_feat = st.selectbox(
                "Pilih fitur untuk melihat perbandingannya:",
                kolom_masuk,
                index=kolom_masuk.index("Glucose") if "Glucose" in kolom_masuk else 0,
                key="insight_feat_sel",
            )
            dist_chart = (
                alt.Chart(profil_df)
                .mark_bar(opacity=0.65, binSpacing=1)
                .encode(
                    x=alt.X(f"{selected_feat}:Q", bin=alt.Bin(maxbins=22), title=selected_feat),
                    y=alt.Y("count():Q", stack=None, title="Jumlah Sampel"),
                    color=alt.Color(
                        "kelas:N",
                        scale=alt.Scale(
                            domain=[nama_kelas[0], nama_kelas[1]],
                            range=[COLOR_SAFE, COLOR_RISK],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("kelas:N", title="Kelas"),
                        alt.Tooltip("count():Q", title="Jumlah"),
                    ],
                )
                .properties(height=235)
            )
            st.altair_chart(dist_chart, width="stretch")
        else:
            st.info("Data profil referensi tidak tersedia di file model.")

    st.markdown("#### Panduan Fitur & Skala Data Pelatihan")
    guide_rows = []
    for col in kolom_masuk:
        meta = FEATURE_META.get(col, {})
        row = {
            "Nama Kolom CSV/Excel": col,
            "Nama Medis": meta.get("label", col),
            "Satuan": meta.get("unit", "-"),
            "Median Model": format_number_id(float(isi_angka.get(col, 0.0))),
        }
        if isinstance(profil_df, pd.DataFrame) and col in profil_df.columns:
            row["Rentang Data Referensi"] = (
                f"{format_number_id(float(profil_df[col].min()))} – {format_number_id(float(profil_df[col].max()))}"
            )
        sf = float(meta.get("scale_factor", 1.0))
        row["Catatan Skala"] = f"Tersimpan ×{int(sf)} (konversi tersedia)" if sf > 1.0 else "Skala standar"
        guide_rows.append(row)
    st.dataframe(pd.DataFrame(guide_rows), hide_index=True, width="stretch")

    st.markdown(
        '<div class="info-strip">'
        '<b>Penting (Disclaimer Medis):</b> Aplikasi ini adalah alat bantu skrining berbasis Machine Learning '
        'untuk tujuan edukasi dan analisis awal data. Hasil prediksi <b>bukan</b> merupakan diagnosis medis resmi '
        'dan tidak menggantikan pemeriksaan atau saran dokter.</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# 7. Footer
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="footer-note">'
    'DiabeCheck • Dibangun dengan Streamlit, Scikit-Learn &amp; Altair • '
    'Gunakan hasil prediksi sebagai pendukung skrining awal, bukan pengganti diagnosis dokter.'
    '</div>',
    unsafe_allow_html=True,
)
