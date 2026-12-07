import base64
import io
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
st.set_page_config(page_title="Ulasan Google Play", layout="wide")

try:
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split
except ImportError as error:
    st.error(f"Dependensi model belum terpasang: {error}")
    st.markdown("Pasang dependensi proyek, lalu jalankan ulang aplikasi:")
    st.code("python -m pip install -r requirements.txt")
    st.stop()
# ------------------------------------------------------------------ gaya (font, warna, navigasi)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

/* Gunakan Plus Jakarta Sans secara konsisten di dashboard dan chart. */
:where(.stApp, .stApp *:not([data-testid="stIconMaterial"]):not([class*="material"]):not(code):not(pre):not(kbd)) {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
}
/* Pertahankan ketebalan judul tanpa jarak huruf dekoratif. */
.stApp :is(h1, h2, h3, h4, h5, h6), .stApp :is(h1, h2, h3, h4, h5, h6) *, .topbar h1, .ptitle, [data-testid="stMetricValue"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    letter-spacing: normal;
}

#MainMenu, .stDeployButton {visibility: hidden;}
header[data-testid="stHeader"] {height: 2.4rem; min-height: 2.4rem; background: transparent;}
.block-container {padding-top: 0.65rem; padding-bottom: 0.1rem; max-width: 1680px;}

/* Judul atas */
.topbar {
    background: linear-gradient(135deg, #34236a 0%, #231742 70%);
    border: 1px solid rgba(167, 139, 250, 0.28);
    border-radius: 14px; padding: 0 22px; height: 52px; display: flex; align-items: center; margin-bottom: 14px;
}
.topbar h1 {margin: 0; padding: 0; font-size: 1.35rem; font-weight: 700; color: #f3e8ff; line-height: 1;}
.ptitle {font-size: 0.82rem; font-weight: 600; color: #f3e8ff; margin: 0 0 4px; height: 20px; line-height: 20px;}

/* Navigasi bagian (pil besar) */
div[role="radiogroup"] {
    display: flex; flex-wrap: wrap; gap: 8px;
    background-color: #231742; padding: 8px; border-radius: 12px;
    border: 1px solid rgba(167, 139, 250, 0.22); margin: 0 0 14px;
}
div[role="radiogroup"] label > div:first-child {display: none;}
div[role="radiogroup"] label {
    background-color: transparent; padding: 8px 20px; border-radius: 8px;
    cursor: pointer; transition: all 0.2s ease; margin: 0 !important;
}
div[role="radiogroup"] label p {font-size: 1rem !important; font-weight: 600 !important; color: #c4b5fd !important;}
div[role="radiogroup"] label:has(input:checked) {background-color: #7c3aed !important;}
div[role="radiogroup"] label:has(input:checked) p {color: #ffffff !important;}
div[role="radiogroup"] label:hover {background-color: rgba(124, 58, 237, 0.28);}

/* Menu di sidebar (daftar vertikal) */

span[data-baseweb="tag"] {background-color: #5b21b6 !important; color: #f3e8ff !important;}

/* Tabel ringkas (tanpa scroll internal) */
.tbl {width: 100%; border-collapse: collapse; font-size: 0.82rem;}
.tbl th {text-align: left; color: #c4b5fd; font-weight: 600; padding: 5px 8px; border-bottom: 1px solid rgba(167, 139, 250, 0.35);}
.tbl td {padding: 5px 8px; border-bottom: 1px solid rgba(167, 139, 250, 0.14); color: #e9ddff;}
.tbl td.num, .tbl th.num {text-align: right;}
.overview-ornament {display:flex; align-items:center; gap:12px; margin:14px 0 4px; color:#b9a5e8; font-size:.75rem; letter-spacing:.08em; text-transform:uppercase;}
.overview-ornament::before, .overview-ornament::after {content:""; flex:1; height:1px; background:linear-gradient(90deg, transparent, rgba(167,139,250,.55), transparent);}
.overview-ornament span {color:#a78bfa; font-size:1rem;}
.stApp h2 {margin-top: 0.15rem !important; margin-bottom: 0.25rem !important; position: relative;}
.stApp h2::after {content: ""; display: block; width: 42px; height: 3px; margin-top: 7px; border-radius: 4px; background: linear-gradient(90deg, #a78bfa, #be4b7a);}
[data-testid="stMetric"] {position: relative; overflow: hidden; min-height: 70px; padding: 9px 12px; border: 1px solid rgba(167, 139, 250, 0.22); border-radius: 14px; background: linear-gradient(145deg, rgba(52, 35, 106, 0.48), rgba(35, 23, 66, 0.42)); box-shadow: inset 0 1px 0 rgba(255,255,255,0.035);}
[data-testid="stMetricValue"] {font-size:1.55rem !important;}
[data-testid="stMetric"]::before {content: ""; position: absolute; top: 0; left: 14px; width: 30px; height: 3px; border-radius: 0 0 4px 4px; background: linear-gradient(90deg, #a78bfa, #f5d0fe);}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 16px !important; border-color: rgba(167, 139, 250, 0.28) !important; background: linear-gradient(145deg, rgba(35, 23, 66, 0.24), rgba(23, 15, 39, 0.15)); box-shadow: 0 8px 24px rgba(8, 5, 18, 0.12);}
.overview-context {min-height:84px; padding:10px 12px; box-sizing:border-box; color:#e9ddff; line-height:1.55;}
.stVerticalBlockBorderWrapper:has(.overview-context) {min-height:128px; box-sizing:border-box; display:flex; align-items:center;}
.overview-context b {display:block; color:#c4b5fd; margin-bottom:4px;}
.overview-kpi {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px;}
.overview-kpi-card {min-width:0; padding:12px 16px; border:1px solid rgba(167,139,250,.25); border-radius:12px; background:rgba(35,23,66,.48);}
.overview-kpi-label {font-size:.78rem; color:#c4b5fd;}
.overview-kpi-value {font-size:1.55rem; font-weight:700; color:#f3e8ff; line-height:1.3; overflow-wrap:anywhere;}
.overview-kpi-period .overview-kpi-value {font-size:1.05rem; padding-top:5px;}
.sentiment-mini-grid {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:6px; margin-top:8px;}
.sentiment-mini {padding:8px 6px; border:1px solid rgba(167,139,250,.2); border-radius:9px; background:rgba(35,23,66,.5); text-align:center;}
.sentiment-mini-label {font-size:.7rem; color:#c4b5fd;}
.sentiment-mini-value {font-size:1rem; font-weight:700; color:#f3e8ff;}
@media (max-width: 760px) {.overview-kpi {grid-template-columns:repeat(2,minmax(0,1fr));}}

/* ---- Beranda: banner dengan hiasan ---- */
.hero-home {position:relative; overflow:hidden; display:flex; align-items:center; justify-content:space-between; gap:18px; padding:14px 24px; margin-bottom:14px; border-radius:16px; border:1px solid rgba(167,139,250,.32);
    background: radial-gradient(circle at 10% 15%, rgba(190,75,122,.34), transparent 36%), radial-gradient(circle at 90% 85%, rgba(124,58,237,.45), transparent 42%), linear-gradient(135deg, #34236a 0%, #231742 70%);}
.hero-home::before {content:""; position:absolute; inset:0; pointer-events:none; opacity:.55; background-image: radial-gradient(rgba(243,232,255,.18) 1px, transparent 1px); background-size:18px 18px;
    -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 55%, transparent 100%); mask-image: linear-gradient(90deg, transparent 0%, #000 55%, transparent 100%);}
.hero-orb {position:absolute; border-radius:50%; opacity:.5; animation: floaty 7s ease-in-out infinite; pointer-events:none;}
.hero-orb.o1 {width:92px; height:92px; right:330px; top:-38px; background: radial-gradient(circle at 30% 30%, #f5d0fe, #7c3aed 70%);}
.hero-orb.o2 {width:44px; height:44px; left:47%; bottom:-16px; background: radial-gradient(circle at 30% 30%, #fbcfe8, #be4b7a 70%); animation-delay:-3s;}
@keyframes floaty {0%,100% {transform: translateY(0);} 50% {transform: translateY(8px);}}
.hero-text {position:relative; z-index:1; min-width:0;}
.hero-kicker {font-size:.7rem; letter-spacing:.1em; text-transform:uppercase; color:#d8c8ff; margin:0 0 3px; line-height:1.45;}
.hero-members {font-size:.54rem; font-weight:500; letter-spacing:.015em; text-transform:none; color:#e4d9ff;}
.hero-text h1 {margin:0; padding:0; font-size:1.15rem; line-height:1.25; color:#fff;}
.hero-logos {position:relative; z-index:1; display:flex; gap:10px; flex-shrink:0;}
.hero-logo {width:42px; height:42px; border-radius:12px; display:flex; align-items:center; justify-content:center; background:rgba(23,15,39,.6); border:1px solid rgba(255,255,255,.14); box-shadow:0 0 16px var(--glow);}
.hero-logo img {width:21px; height:21px;}
@media (max-width: 1000px) {.hero-logos {display:none;}}
.overview-context {border-left:3px solid #a78bfa; padding-left:14px;}
.overview-context b {display:flex; align-items:center; gap:8px;}
.overview-context svg {width:18px; height:18px; flex:0 0 18px;}
.overview-kpi-card {transition: transform .2s ease, border-color .2s ease;}
.overview-kpi-card:hover {transform: translateY(-2px); border-color: rgba(167,139,250,.55);}
.overview-kpi-card:nth-child(1) {border-top:3px solid #a78bfa;}
.overview-kpi-card:nth-child(2) {border-top:3px solid #f5d0fe;}
.overview-kpi-card:nth-child(3) {border-top:3px solid #c4b5fd;}
.overview-kpi-card:nth-child(4) {border-top:3px solid #be4b7a;}
.sentiment-mini:nth-child(1) {border-bottom:3px solid #a78bfa;}
.sentiment-mini:nth-child(2) {border-bottom:3px solid #f5d0fe;}
.sentiment-mini:nth-child(3) {border-bottom:3px solid #be4b7a;}

/* ---- Ringkasan rekomendasi ---- */
.conclusion-actions {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:6px;}
.conclusion-action {min-height:94px;padding:12px 15px;border:1px solid rgba(167,139,250,.24);border-top:3px solid var(--acc);border-radius:13px;background:linear-gradient(145deg,rgba(52,35,106,.38),rgba(35,23,66,.28));}
.conclusion-action-head {display:flex;justify-content:space-between;align-items:center;color:#c4b5fd;font-size:.68rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;}
.conclusion-action-number {font-size:1rem;color:var(--acc);}
.conclusion-action-tags {display:flex;flex-wrap:wrap;gap:7px;margin-top:12px;}
.conclusion-action-tag {padding:5px 10px;border:1px solid rgba(167,139,250,.25);border-radius:999px;background:rgba(23,15,39,.48);color:#f3e8ff;font-size:.76rem;font-weight:600;}
.conclusion-action-lines {display:grid;gap:7px;margin-top:10px;}
.conclusion-action-line {display:grid;grid-template-columns:100px minmax(40px,1fr) 42px;gap:8px;align-items:center;font-size:.72rem;color:#e9ddff;}
.conclusion-action-track {height:7px;border-radius:99px;background:rgba(167,139,250,.16);overflow:hidden;}
.conclusion-action-track i {display:block;height:100%;border-radius:99px;background:var(--acc);}
.conclusion-platform-focus {display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:10px;padding-top:9px;border-top:1px solid rgba(167,139,250,.16);font-size:.72rem;color:#e9ddff;}
.conclusion-platform-focus img {width:16px;height:16px;vertical-align:-4px;margin:0 4px;}
.conclusion-platform-focus b {font-size:.9rem;color:#fbcfe8;}
.conclusion-focus-track {height:5px;margin-top:6px;border-radius:99px;background:rgba(190,75,122,.15);overflow:hidden;}
.conclusion-focus-track i {display:block;height:100%;border-radius:99px;background:#be4b7a;}
.conclusion-highlights {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:0 0 12px;}
.conclusion-highlight {min-width:0;padding:10px 14px;border:1px solid rgba(167,139,250,.22);border-left:4px solid var(--acc);border-radius:12px;background:linear-gradient(135deg,rgba(52,35,106,.5),rgba(35,23,66,.32));}
.conclusion-highlight-label {color:#c4b5fd;font-size:.62rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;}
.conclusion-highlight-value {overflow:hidden;margin-top:3px;color:#fff;font-size:1.08rem;font-weight:700;text-overflow:ellipsis;white-space:nowrap;}
.conclusion-highlight-note {overflow:hidden;margin-top:1px;color:#c9b8e6;font-size:.65rem;text-overflow:ellipsis;white-space:nowrap;}
.conclusion-class-mix {margin-top:11px;padding-top:9px;border-top:1px solid rgba(167,139,250,.16);}
.conclusion-class-bar {display:flex;height:8px;overflow:hidden;border-radius:99px;background:rgba(167,139,250,.12);}
.conclusion-class-bar i {display:block;height:100%;min-width:2px;}
.conclusion-class-legend {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:7px;}
.conclusion-class-item {display:flex;justify-content:space-between;gap:5px;font-size:.64rem;color:#c9b8e6;}
.conclusion-class-item b {color:#f3e8ff;}
.page-heading {display:flex;align-items:center;gap:12px;margin:2px 0 12px;padding:10px 14px;border:1px solid rgba(167,139,250,.24);border-radius:12px;background:linear-gradient(100deg,rgba(52,35,106,.48),rgba(35,23,66,.16));color:#f3e8ff;font-size:1.12rem;font-weight:700;}
.page-heading::before {content:"";width:4px;height:25px;border-radius:4px;background:linear-gradient(#a78bfa,#be4b7a);}
.page-heading small {margin-left:auto;color:#b9a5e8;font-size:.7rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;}
.section-label {display:flex;align-items:center;gap:8px;margin:8px 0 4px;color:#d8c8ff;font-size:.9rem;font-weight:700;}
.section-label::before {content:"";width:7px;height:7px;border-radius:50%;background:#a78bfa;box-shadow:0 0 10px rgba(167,139,250,.65);}
.metric-row [data-testid="stMetric"] {height:100%;}
.stVerticalBlockBorderWrapper:has(.wordcloud-panel) {min-height:264px; box-sizing:border-box;}
</style>
""", unsafe_allow_html=True)

SENT = ["Positif", "Netral", "Negatif"]
SENT_C = {"Positif": "#a78bfa", "Netral": "#f5d0fe", "Negatif": "#be4b7a"}
RATING_C = {"1": "#be4b7a", "2": "#e0a3bf", "3": "#f5d0fe", "4": "#c4b5fd", "5": "#a78bfa"}
DEFAULT_FILE = Path(__file__).parent / "Preprocessing_Tanpa_Stemming.xlsx"
# Tinggi area browser (px CSS) yang dipakai untuk menghitung ukuran chart agar tidak perlu scroll.
# Layar 1080p dengan skala Windows 125% kira-kira 775. Kecilkan jika masih ke-scroll, besarkan jika ada ruang kosong.
TINGGI_LAYAR = 770
H = TINGGI_LAYAR
NW, WSEL, DAYS = 10, "Semua", 30      # nilai awal kontrol (diatur langsung di halaman masing-masing)
FONT_BODY = "Plus Jakarta Sans, sans-serif"
FONT_HEAD = "Plus Jakarta Sans, sans-serif"
PLATFORM_LOGOS = {
    "Facebook": "facebook",
    "Instagram": "instagram",
    "Threads": "threads",
    "TikTok": "tiktok",
    "WhatsApp": "whatsapp",
    "YouTube": "youtube",
    "X (Twitter)": "x",
}
PLATFORM_ORDER = ["Facebook", "Instagram", "Threads", "TikTok", "YouTube", "X (Twitter)"]
PLATFORM_C = {
    "Facebook": "#818cf8", "Instagram": "#f472b6", "Threads": "#a78bfa",
    "TikTok": "#22d3ee", "YouTube": "#fb923c", "X (Twitter)": "#c4b5fd"
}

LEXICON_POS = {
    "bagus": 4, "keren": 4, "mantap": 4, "baik": 3, "membantu": 4, "suka": 3,
    "seru": 3, "good": 3, "nice": 3, "best": 5, "lancar": 4, "cepat": 3,
    "mudah": 3, "berguna": 4, "bermanfaat": 4, "puas": 4, "terbaik": 5,
    "aman": 3, "nyaman": 3, "hebat": 4, "top": 4, "oke": 2, "ok": 2,
    "love": 4, "great": 4, "amazing": 5, "helpful": 4, "recommended": 4,
    "menarik": 3, "lengkap": 3, "rapi": 3, "stabil": 3, "ringan": 3,
    "senang": 4, "cocok": 3, "sempurna": 5, "luar": 3, "biasa": 3
}

LEXICON_NEG = {
    "bug": -4, "error": -4, "lemot": -4, "lag": -4, "loading": -3, "crash": -5,
    "hang": -4, "macet": -4, "rusak": -4, "lambat": -3, "force": -3, "close": -3,
    "jelek": -4, "buruk": -4, "parah": -4, "kecewa": -4, "susah": -3, "sulit": -3,
    "gagal": -4, "blokir": -4, "diblokir": -4, "banned": -5, "suspend": -5,
    "nonaktifkan": -4, "dinonaktifkan": -4, "ditangguhkan": -4, "iklan": -2,
    "spam": -3, "bohong": -4, "penipuan": -5, "sampah": -5, "aneh": -3,
    "ribet": -3, "berat": -3, "boros": -3, "hilang": -3, "tolong": -2,
    "perbaiki": -3, "bad": -4, "worst": -5, "useless": -4, "broken": -4,
    "benci": -4, "kesal": -4, "rugi": -4, "palsu": -4, "gangguan": -3,
    "kontol": -5, "anjing": -5, "bangsat": -5, "goblok": -4, "tolol": -4, "bodoh": -4, "bego": -4, "tai": -4, "kampret": -4
}


# ------------------------------------------------------------------ util
def idn(x, d=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def plot_layout(h, small):
    """Pengaturan tampilan chart. small=True untuk mode satu halaman (font dan margin lebih kecil)."""
    d = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=int(h),
             margin=dict(l=8, r=8, t=32 if small else 55, b=42 if small else 10),
             font=dict(family=FONT_BODY, size=11 if small else 13, color="#e9ddff"),
             title=dict(font=dict(family=FONT_HEAD, size=13 if small else 16, color="#f3e8ff")))
    d["legend"] = (dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5, font=dict(size=10), title_text="")
                   if small else dict(font=dict(family=FONT_BODY, size=12)))
    return d


def show(fig, c, h, small, axes=True, border=True, **layout):
    logo_images = list(fig.layout.images or [])
    logo_on_y = any(img.xref == "paper" and img.yref == "y" for img in logo_images)
    logo_on_x = any(img.xref == "x" and img.yref == "paper" for img in logo_images)
    fig.update_layout(**plot_layout(h, small))
    if logo_on_y:
        margin = fig.layout.margin.to_plotly_json()
        margin["l"] = 72
        fig.update_layout(margin=margin)
    if logo_on_x:
        margin = fig.layout.margin.to_plotly_json()
        margin["b"] = max(margin.get("b", 0), 72 if small else 10)
        fig.update_layout(margin=margin)
    if layout:
        fig.update_layout(**layout)
    if small and axes:
        fig.update_xaxes(title_text=None)
        fig.update_yaxes(title_text=None)
    with c.container(border=border):
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False} if small else None)


def chart_h(rows, top, H, cap=None):
    """Tinggi tiap chart supaya `rows` baris panel muat dalam tinggi layar H (px). top = ruang di atas panel."""
    h = (H - top - 12 - rows * 34 - (rows - 1) * 16) / rows
    return int(min(h, cap) if cap else h)


def add_platform_logos(fig, platforms, axis, logo_scale=1.0):
    """Ganti label kategori platform dengan logo Simple Icons."""
    names = list(dict.fromkeys(platforms))
    images = []
    if axis == "y":
        fig.update_yaxes(title_text=None, tickmode="array", tickvals=names, ticktext=[""] * len(names), categoryorder="array", categoryarray=names)
        for name in names:
            slug = PLATFORM_LOGOS.get(name)
            if slug:
                images.append(dict(source=f"https://cdn.simpleicons.org/{slug}/FFFFFF", x=-0.055, y=name, xref="paper", yref="y", sizex=0.045, sizey=0.62, xanchor="right", yanchor="middle", sizing="contain", layer="above"))
        fig.update_layout(margin=dict(l=72))
    else:
        fig.update_xaxes(title_text="Platform", title_standoff=38, tickmode="array", tickvals=names, ticktext=[""] * len(names), categoryorder="array", categoryarray=names)
        for name in names:
            slug = PLATFORM_LOGOS.get(name)
            if slug:
                images.append(dict(source=f"https://cdn.simpleicons.org/{slug}/FFFFFF", x=name, y=-0.17, xref="x", yref="paper", sizex=0.78 * logo_scale, sizey=0.075 * logo_scale, xanchor="center", yanchor="top", sizing="contain", layer="above"))
        fig.update_layout(margin=dict(b=104))
    fig.update_layout(images=images)
    return fig


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Memuat data...")
def load_master(src) -> pd.DataFrame:
    df = pd.read_excel(io.BytesIO(src) if isinstance(src, bytes) else src, sheet_name="Data_Master")
    df = df.rename(columns={"1. Teks Asli": "teks_asli", "5. Teks Final": "teks_final",
                            "Jml Token Awal": "tok_awal", "Jml Token Akhir": "tok_akhir"})
    df["teks_final"] = df["teks_final"].fillna("").astype(str)
    df["teks_asli"] = df["teks_asli"].fillna("").astype(str)
    df["Tanggal"] = pd.to_datetime(df["Tanggal"])
    df["Platform"] = df["Platform"].replace({"X_Twitter": "X (Twitter)", "Youtube": "YouTube", "Tiktok": "TikTok"})
    df["R"] = df["Rating"].astype(str)
    df["panjang_char"] = df["teks_asli"].str.len()
    return df


@st.cache_data
def load_labels(src: bytes, name: str) -> pd.DataFrame:
    buf = io.BytesIO(src)
    lab = pd.read_csv(buf) if name.lower().endswith(".csv") else pd.read_excel(buf)
    lab = lab[["Review ID", "Sentimen"]].drop_duplicates("Review ID")
    lab["Sentimen"] = lab["Sentimen"].astype(str).str.strip().str.capitalize()
    return lab


@st.cache_data
def label_lexicon(texts: pd.Series, pos_dict: dict, neg_dict: dict) -> tuple[pd.Series, pd.Series]:
    scores = []
    labels = []
    for t in texts:
        tokens = re.findall(r"[a-zA-Z]+", t.lower())
        bobot = [pos_dict.get(w, 0) + neg_dict.get(w, 0) for w in tokens]
        bobot_maks = max((abs(v) for v in (*pos_dict.values(), *neg_dict.values())), default=1)
        sc = sum(bobot) / (len(tokens) * bobot_maks) if tokens else 0.0
        scores.append(sc)
        if sc > 0:
            labels.append("Positif")
        elif sc < 0:
            labels.append("Negatif")
        else:
            labels.append("Netral")
    return pd.Series(labels, index=texts.index), pd.Series(scores, index=texts.index)


def classify_review(text, model, vectorizer):
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    scored = [(token, LEXICON_POS.get(token, 0) + LEXICON_NEG.get(token, 0)) for token in tokens]
    matched = [(token, score) for token, score in scored if score]
    bobot_maks = max((abs(v) for v in (*LEXICON_POS.values(), *LEXICON_NEG.values())), default=1)
    score = sum(value for _, value in matched) / (len(tokens) * bobot_maks) if tokens else 0.0
    lex_label = "Positif" if score > 0 else "Negatif" if score < 0 else "Netral"
    text_features = vectorizer.transform([text])
    if score == 0 and text_features.nnz == 0:
        return "Netral", 1.0, score, matched, lex_label
    features = hstack([text_features, csr_matrix([[score]])], format="csr")
    label = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    confidence = float(probabilities.max())
    return label, confidence, score, matched, lex_label

def word_freq(texts: pd.Series) -> Counter:
    return Counter(w for t in texts for w in t.split())


@st.cache_data(show_spinner=False)
def wc_png(items: tuple, w: int, h: int) -> str:
    from wordcloud import WordCloud
    wc = WordCloud(width=w, height=h, background_color="#170f27", colormap="Purples", max_words=100).generate_from_frequencies(dict(items))
    buf = io.BytesIO()
    wc.to_image().save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@st.cache_resource(show_spinner="Melatih model hybrid...")
def train_hybrid(texts, targets, lex_scores):
    texts = np.asarray(texts, dtype=object)
    targets = np.asarray(targets, dtype=object)
    lex_scores = np.asarray(lex_scores, dtype=float)
    indexes = np.arange(len(texts))
    train_idx, test_idx = train_test_split(
        indexes, test_size=0.2, random_state=42, stratify=targets
    )
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=30000,
        sublinear_tf=True, strip_accents="unicode"
    )
    x_train_text = vectorizer.fit_transform(texts[train_idx])
    x_test_text = vectorizer.transform(texts[test_idx])
    x_all_text = vectorizer.transform(texts)
    x_train = hstack([x_train_text, csr_matrix(lex_scores[train_idx, None])], format="csr")
    x_test = hstack([x_test_text, csr_matrix(lex_scores[test_idx, None])], format="csr")
    x_all = hstack([x_all_text, csr_matrix(lex_scores[:, None])], format="csr")
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(x_train, targets[train_idx])
    test_predictions = model.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(targets[test_idx], test_predictions),
        "macro_f1": f1_score(targets[test_idx], test_predictions, average="macro"),
        "matrix": confusion_matrix(targets[test_idx], test_predictions, labels=SENT),
        "test_labels": targets[test_idx],
        "test_predictions": test_predictions,
    }
    return model, vectorizer, metrics, model.predict(x_all)

# ------------------------------------------------------------------ data (langsung dari file di folder yang sama)
if not DEFAULT_FILE.exists():
    st.error("File data tidak ditemukan. Taruh Preprocessing_Tanpa_Stemming.xlsx di folder yang sama dengan app.py.")
    st.stop()
df = load_master(str(DEFAULT_FILE))
_, df["Skor_Lexicon"] = label_lexicon(df.teks_final, LEXICON_POS, LEXICON_NEG)
if "Sentimen" in df.columns and df["Sentimen"].notna().all():
    target = df["Sentimen"].astype(str).str.strip().str.capitalize()
    if target.isin(SENT).all():
        sumber_label = "kolom Sentimen pada dataset"
    else:
        target = None
else:
    target = None
if target is None:
    rating = pd.to_numeric(df.Rating, errors="coerce")
    target = rating.map(lambda nilai: "Negatif" if nilai <= 2 else "Netral" if nilai == 3 else "Positif" if nilai >= 4 else np.nan)
    sumber_label = "rating sebagai label proxy: 1–2 negatif, 3 netral, 4–5 positif"
valid = target.notna() & df.teks_final.str.strip().ne("")
model, vectorizer, evaluasi_model, prediksi_semua = train_hybrid(
    tuple(df.loc[valid, "teks_final"]), tuple(target[valid]),
    tuple(df.loc[valid, "Skor_Lexicon"])
)
df["Sentimen"] = "Netral"
df.loc[valid, "Sentimen"] = prediksi_semua
f = df

# ------------------------------------------------------------------ chart
def fig_donut():
    sc = f.Sentimen.value_counts().reindex(SENT).fillna(0).reset_index()
    sc.columns = ["Sentimen", "Jumlah"]
    return px.pie(sc, names="Sentimen", values="Jumlah", hole=.55, color="Sentimen", color_discrete_map=SENT_C, category_orders={"Sentimen": SENT}, title="Distribusi sentimen")


def fig_rating():
    rc = f.Rating.value_counts().sort_index().reset_index()
    rc.columns = ["Rating", "Jumlah"]
    rc["R"] = rc.Rating.astype(str)
    rc["Persen"] = rc.Jumlah / rc.Jumlah.sum() * 100
    fig = px.bar(rc, x="Jumlah", y="R", color="R", orientation="h",
                 color_discrete_map=RATING_C, category_orders={"R": list("12345")},
                 hover_data={"Persen": ":.1f", "Jumlah": ":,"},
                 title="Distribusi rating", labels={"R": "Rating", "Jumlah": "Jumlah ulasan"})
    fig.update_layout(showlegend=False, margin=dict(l=35, r=16, t=32, b=30))
    fig.update_yaxes(categoryorder="array", categoryarray=list("12345"))
    return fig


def fig_sent_rating():
    ps = (pd.crosstab(f.R, f.Sentimen, normalize="index") * 100).reindex(columns=SENT).fillna(0).reset_index().melt("R", var_name="Sentimen", value_name="Persen")
    return px.bar(ps, x="R", y="Persen", color="Sentimen", color_discrete_map=SENT_C, category_orders={"Sentimen": SENT}, title="Sentimen per rating (%)", labels={"R": "Rating"})


def fig_sent_platform():
    sp = (pd.crosstab(f.Platform, f.Sentimen, normalize="index").reindex(columns=SENT).fillna(0) * 100).reset_index()
    ps = sp.sort_values("Negatif")[["Platform"] + SENT].melt("Platform", var_name="Sentimen", value_name="Persen")
    fig = px.bar(ps, y="Platform", x="Persen", color="Sentimen", orientation="h", color_discrete_map=SENT_C, category_orders={"Sentimen": SENT}, hover_name="Platform", title="Komposisi sentimen per platform (%)")
    return add_platform_logos(fig, f.Platform.unique(), "y")


def fig_rating_platform():
    order = [p for p in PLATFORM_ORDER if p in f.Platform.unique()]
    dist = (pd.crosstab(f.Platform, f.R, normalize="index").reindex(order) * 100).reset_index().melt("Platform", var_name="Rating", value_name="Persen")
    fig = px.bar(dist, x="Platform", y="Persen", color="Rating", color_discrete_map=RATING_C, category_orders={"Rating": list("12345"), "Platform": order}, hover_name="Platform", title="Komposisi rating per platform (%)")
    return add_platform_logos(fig, order, "x")


def fig_panjang_rating():
    data = pd.DataFrame({"Rating": f.Rating, "Jumlah kata": f.teks_asli.str.split().str.len()})
    ringkas = data.groupby("Rating", as_index=False).agg(
        Rata_rata_kata=("Jumlah kata", "mean"), Jumlah_ulasan=("Jumlah kata", "size")
    )
    ringkas["R"] = ringkas.Rating.astype(str)
    fig = px.bar(ringkas, x="R", y="Rata_rata_kata", text="Rata_rata_kata", color="R",
                 title="Panjang ulasan menurut rating", color_discrete_map=RATING_C,
                 category_orders={"R": list("12345")},
                 hover_data={"Jumlah_ulasan": True, "Rata_rata_kata": ":.1f"})
    fig.update_traces(texttemplate="%{y:.1f}", textposition="outside", cliponaxis=False)
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Rating")
    fig.update_yaxes(title_text="Rata-rata kata")
    return fig


def fig_panjang_platform():
    data = pd.DataFrame({"Platform": f.Platform, "Jumlah kata": f.teks_asli.str.split().str.len()})
    order = [p for p in PLATFORM_ORDER if p in data.Platform.unique()]
    rata = data.groupby("Platform", as_index=False)["Jumlah kata"].mean()
    rata["Platform"] = pd.Categorical(rata.Platform, categories=order, ordered=True)
    rata = rata.sort_values("Platform")
    fig = px.bar(rata, x="Jumlah kata", y="Platform", orientation="h", text="Jumlah kata",
                 title="Rata-rata panjang ulasan per platform", color="Platform",
                 color_discrete_map=PLATFORM_C, category_orders={"Platform": order})
    fig.update_traces(texttemplate="%{x:.1f}", textposition="outside", cliponaxis=False)
    fig.update_layout(margin=dict(l=70, r=32, t=28, b=24), showlegend=False)
    fig.update_xaxes(title_text="Kata per ulasan")
    return add_platform_logos(fig, order, "y")


def fig_rating_sebaran_platform(data_sumber=None):
    data_sumber = f if data_sumber is None else data_sumber
    order = [p for p in PLATFORM_ORDER if p in data_sumber.Platform.unique()]
    data = data_sumber[["Platform", "Rating"]].copy()
    fig = px.box(data, x="Rating", y="Platform", color="Platform", points=False,
                 color_discrete_map=PLATFORM_C,
                 category_orders={"Platform": order},
                 title="Sebaran rating per platform")
    fig.update_traces(
        hoveron="boxes",
        hovertemplate=("<b>%{y}</b><br>" "Median: %{median:.2f}<br>" "Q1–Q3: %{q1:.2f}–%{q3:.2f}<extra></extra>")
    )
    fig.update_layout(showlegend=False, hovermode="closest", hoverlabel=dict(align="left", namelength=0))
    fig.update_xaxes(title_text="Rating", range=[0.5, 5.5], dtick=1)
    return add_platform_logos(fig, order, "y")



def fig_rating_rata_platform(metrik):
    warna = "#a78bfa"
    if metrik == "Rata-rata rating":
        data = f.groupby("Platform", as_index=False).Rating.mean().rename(columns={"Rating": "Nilai"})
        label_x, tampilan, batas = "Rata-rata rating", "{:.2f}", [0, 5]
    else:
        rating = pd.to_numeric(f.Rating, errors="coerce")
        distribusi = pd.crosstab(f.Platform, rating, normalize="index").reindex(columns=[1, 2, 3, 4, 5]).fillna(0) * 100
        if metrik == "Rating tinggi (4–5)":
            nilai = distribusi[4] + distribusi[5]
            warna = "#a78bfa"
        else:
            nilai = distribusi[1] + distribusi[2]
            warna = "#be4b7a"
        data = nilai.rename("Nilai").reset_index()
        label_x, tampilan, batas = "Persentase ulasan", "{:.1f}%", [0, 100]
    data = data.sort_values("Nilai")
    data["Label"] = data["Nilai"].map(tampilan.format)
    fig = px.bar(data, x="Nilai", y="Platform", orientation="h", text="Label",
                 color_discrete_sequence=[warna], title=metrik,
                 labels={"Nilai": label_x}, hover_name="Platform")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=batas, dtick=1 if batas[1] == 5 else 20,
                     ticksuffix="%" if batas[1] == 100 else "",
                     gridcolor="rgba(196,181,253,0.14)")
    return add_platform_logos(fig, data.Platform.tolist(), "y")

def fig_scatter(data_sumber=None):
    data_sumber = f if data_sumber is None else data_sumber
    data = data_sumber.assign(Jumlah_kata=data_sumber.teks_asli.str.split().str.len())
    bp = data.groupby("Platform", as_index=False).agg(
        Ulasan=("Rating", "size"),
        Rata_rating=("Rating", "mean"),
        Rata_kata=("Jumlah_kata", "mean")
    )
    urutan = [p for p in PLATFORM_ORDER if p in bp.Platform.unique()]
    fig = px.scatter(
        bp, x="Rata_kata", y="Rata_rating", color="Platform",
        color_discrete_map=PLATFORM_C, category_orders={"Platform": urutan},
        hover_name="Platform", hover_data={"Ulasan": ":,", "Rata_kata": ":.1f", "Rata_rating": ":.2f"},
        title="Panjang ulasan dan rating per platform",
        labels={"Rata_kata": "Rata-rata kata per ulasan", "Rata_rating": "Rata-rata rating"}
    )
    fig.update_traces(marker=dict(opacity=0.38, size=30, line=dict(width=1.5, color="#f3e8ff")))
    fig.update_layout(showlegend=False)
    x_min, x_max = float(bp.Rata_kata.min()), float(bp.Rata_kata.max())
    y_min, y_max = float(bp.Rata_rating.min()), float(bp.Rata_rating.max())
    fig.update_xaxes(range=[max(0, x_min - 1), x_max + 1], dtick=2,
                     gridcolor="rgba(196,181,253,0.14)")
    fig.update_yaxes(range=[max(1, y_min - 0.35), min(5, y_max + 0.35)], dtick=0.5,
                     gridcolor="rgba(196,181,253,0.14)")
    for row in bp.itertuples():
        slug = PLATFORM_LOGOS.get(row.Platform)
        if slug:
            warna_logo = PLATFORM_C.get(row.Platform, "#F3E8FF").lstrip("#")
            fig.add_layout_image(dict(source=f"https://cdn.simpleicons.org/{slug}/{warna_logo}", x=row.Rata_kata, y=row.Rata_rating, xref="x", yref="y", sizex=0.4, sizey=0.3, xanchor="center", yanchor="middle", sizing="contain", layer="above"))
    return fig


def fig_token(data=None):
    data = f if data is None else data
    g = data.groupby("Platform").agg(Sebelum=("tok_awal", "mean"), Sesudah=("tok_akhir", "mean")).reset_index().melt("Platform", var_name="Tahap", value_name="Rata-rata token")
    fig = px.bar(g, x="Platform", y="Rata-rata token", color="Tahap", barmode="group", text_auto=".1f", hover_name="Platform", title="Token sebelum vs sesudah preprocessing", color_discrete_map={"Sebelum": "#f5d0fe", "Sesudah": "#a78bfa"})
    return add_platform_logos(fig, data.Platform.unique(), "x", logo_scale=1.4)


def fig_panjang_teks():
    panjang = f.teks_asli.str.split().str.len().rename("Jumlah kata")
    data = pd.DataFrame({"Jumlah kata": panjang})
    fig = px.histogram(data, x="Jumlah kata", nbins=28, range_x=[0, 40],
                       color_discrete_sequence=["#a78bfa"], title="Panjang ulasan (0–40 kata)")
    fig.update_xaxes(dtick=5, title_text="Jumlah kata")
    fig.update_yaxes(title_text="Jumlah ulasan")
    return fig


def fig_panjang_sentimen():
    panjang = f.teks_asli.str.split().str.len()
    data = pd.DataFrame({"Sentimen": f.Sentimen, "Jumlah kata": panjang})
    fig = px.box(data, x="Sentimen", y="Jumlah kata", color="Sentimen",
                 color_discrete_map=SENT_C, category_orders={"Sentimen": SENT},
                 points=False, title="Panjang ulasan menurut sentimen",
                 labels={"Sentimen": "Sentimen", "Jumlah kata": "Jumlah kata"})
    fig.update_traces(boxmean=True)
    fig.update_yaxes(rangemode="tozero", gridcolor="rgba(196,181,253,0.14)")
    return fig


def persen(bagian, total):
    return bagian / total * 100 if total else 0


def fig_kata_umum(teks=None):
    cnt = word_freq(f.teks_final if teks is None else teks)
    if not cnt:
        return None
    d = pd.DataFrame(cnt.most_common(8), columns=["item", "frekuensi"]).iloc[::-1]
    fig = px.bar(d, x="frekuensi", y="item", orientation="h", title="Kata Tunggal",
                 color_discrete_sequence=["#a78bfa"])
    fig.update_yaxes(automargin=True, tickfont=dict(size=10), ticklabelstandoff=8)
    return fig


def fig_bigram_umum(teks):
    istilah_platform = {
        "facebook", "fb", "instagram", "insta", "ig", "threads", "utas",
        "tiktok", "tik", "tok", "twitter", "youtube", "yutub", "ytub", "yt",
        "aplikasi", "aplikasinya", "app"
    }
    frekuensi = Counter()
    for ulasan in teks.fillna("").astype(str):
        token = ulasan.split()
        bigram = [f"{a} {b}" for a, b in zip(token, token[1:])
                  if len(a) >= 3 and len(b) >= 3
                  and a.lower() not in istilah_platform and b.lower() not in istilah_platform]
        frekuensi.update(bigram)
    if not frekuensi:
        return None
    data = pd.DataFrame(frekuensi.most_common(8), columns=["Frasa", "Frekuensi"]).iloc[::-1]
    fig = px.bar(data, x="Frekuensi", y="Frasa", orientation="h",
                 title="Bigram",
                 color_discrete_sequence=["#a78bfa"])
    fig.update_yaxes(automargin=True, tickfont=dict(size=9), ticklabelstandoff=6)
    return fig


def fig_harian():
    rr = f[f.Tanggal >= f.Tanggal.max() - pd.Timedelta(days=DAYS)]
    pp = rr.groupby([rr.Tanggal.dt.date, "Platform"]).size().reset_index(name="Ulasan")
    pp.columns = ["Tanggal", "Platform", "Ulasan"]
    platforms = [platform for platform in PLATFORM_ORDER if platform in pp.Platform.unique()]
    platforms = sorted(
        platforms,
        key=lambda platform: pp.loc[pp.Platform.eq(platform), "Ulasan"].max(),
        reverse=True
    )
    colors = {platform: PLATFORM_C.get(platform, "#a78bfa") for platform in platforms}
    fig = px.line(pp, x="Tanggal", y="Ulasan", color="Platform", color_discrete_map=colors,
                  title="Ulasan harian per platform")
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text=None, tickformat="%d %b", nticks=6)
    fig.update_yaxes(title_text="Jumlah ulasan")
    ikon = [
        dict(
            source=f"https://cdn.simpleicons.org/{PLATFORM_LOGOS[p]}/{PLATFORM_C.get(p, '#A78BFA').lstrip('#')}",
            x=0.91, y=0.90 - i * (0.80 / max(len(platforms) - 1, 1)),
            xref="paper", yref="paper", sizex=0.075, sizey=0.12,
            xanchor="center", yanchor="middle", sizing="contain", layer="above"
        )
        for i, p in enumerate(platforms) if p in PLATFORM_LOGOS
    ]
    fig.update_layout(images=ikon, margin=dict(l=8, r=18, t=28, b=32))
    fig.update_xaxes(domain=[0, 0.82])
    return fig


def cakupan():
    cov = f.groupby("Platform").Tanggal.agg(Mulai="min", Selesai="max").reset_index()
    cov["Hari"] = (cov.Selesai - cov.Mulai).dt.days
    return cov


def panel_wordcloud(c, h, disp_w, teks=None):
    with c.container(border=True):
        frq = word_freq(f.teks_final if teks is None else teks)
        if not frq:
            st.info("Tidak ada data.")
            return
        ih = max(h - 24, 80)
        try:
            b64 = wc_png(tuple(frq.most_common(250)), 1400, int(1400 * ih / disp_w))
            st.markdown(
                f'<div class="wordcloud-panel"><div class="ptitle">Word Cloud</div>'
                f'<img src="data:image/png;base64,{b64}" style="width:100%;height:{ih}px;object-fit:contain;display:block"></div>',
                unsafe_allow_html=True
            )
        except ImportError:
            st.info("Paket `wordcloud` belum terpasang. Jalankan: py -m pip install wordcloud")


def panel_cakupan(c, h):
    cov = cakupan()
    rows = "".join(f"<tr><td>{r.Platform}</td><td>{r.Mulai:%Y-%m-%d}</td><td>{r.Selesai:%Y-%m-%d}</td><td class='num'>{int(r.Hari)}</td></tr>" for r in cov.itertuples())
    with c.container(border=True):
        st.markdown('<div class="ptitle">Cakupan tanggal per platform</div>', unsafe_allow_html=True)
        st.markdown(f"<table class='tbl'><tr><th>Platform</th><th>Mulai</th><th>Selesai</th><th class='num'>Hari</th></tr>{rows}</table>", unsafe_allow_html=True)


# ================================================================== MENU dan HALAMAN
PAGES = ["Beranda", "Eksplorasi Data", "Analisis Teks", "Analisis Sentimen", "Kesimpulan"]


def page_heading(title, detail):
    st.markdown(f'<div class="page-heading">{title}<small>{detail}</small></div>', unsafe_allow_html=True)


if "active_page" not in st.session_state:
    st.session_state.active_page = PAGES[0]
if st.session_state.active_page == "Beranda":
    _logos = "".join(
        f'<div class="hero-logo" style="--glow:{PLATFORM_C[p]}66"><img src="https://cdn.simpleicons.org/{PLATFORM_LOGOS[p]}/FFFFFF" alt="{p}"></div>'
        for p in PLATFORM_ORDER)
    st.markdown(
        '<div class="hero-home"><span class="hero-orb o1"></span><span class="hero-orb o2"></span>'
        '<div class="hero-text"><div class="hero-kicker">PENGANTAR SAINS DATA · KELOMPOK 6 <span class="hero-members">· Fadly Syabani · Rifdah Nasyiah Arini · Dylan Aurell Anwar · Ibnu Yazid · Rio Faudzan Pritajaya · M. Dava Arya Permadi · Dosen Pengampu: Dr. Cici Suhaeni, S.Si., M.Si., Ph.D.</span></div>'
        '<h1>Analisis Sentimen dan Identifikasi Keluhan Ulasan Google Play Store pada Enam Aplikasi Media Sosial Populer</h1></div>'
        f'<div class="hero-logos">{_logos}</div></div>', unsafe_allow_html=True)
page = st.radio("Menu", PAGES, label_visibility="collapsed", horizontal=True, key="active_page")
if page == "Beranda":
    konteks = st.columns(2, gap="large")
    with konteks[0].container(border=True):
        st.markdown('<div class="overview-context"><b><svg viewBox="0 0 24 24" fill="none" stroke="#a78bfa" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>Latar belakang</b>Aplikasi media sosial menjadi bagian utama aktivitas digital masyarakat Indonesia, sehingga perubahan fitur, iklan, maupun gangguan teknis langsung memengaruhi pengalaman jutaan penggunanya.</div>', unsafe_allow_html=True)
    with konteks[1].container(border=True):
        st.markdown('<div class="overview-context"><b><svg viewBox="0 0 24 24" fill="none" stroke="#f5d0fe" stroke-width="2"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.6" fill="#f5d0fe"/></svg>Tujuan</b>Mengeksplorasi rating, kata kunci keluhan, dan prediksi sentimen pada ulasan Google Play Store untuk membandingkan kondisi antarplatform serta menyoroti catatan keterbatasan data.</div>', unsafe_allow_html=True)
    st.subheader("Detail Dataset")
    jumlah = len(f)
    jumlah_platform = f.Platform.nunique()
    tanggal_awal, tanggal_akhir = f.Tanggal.min(), f.Tanggal.max()
    with st.container(border=True):
        jumlah_format = f"{jumlah:,}".replace(",", ".")
        st.markdown(
            '<div class="overview-kpi">' +
            f'<div class="overview-kpi-card"><div class="overview-kpi-label">Total ulasan</div><div class="overview-kpi-value">{jumlah_format}</div></div>' +
            f'<div class="overview-kpi-card"><div class="overview-kpi-label">Aplikasi</div><div class="overview-kpi-value">{jumlah_platform}</div></div>' +
            f'<div class="overview-kpi-card overview-kpi-period"><div class="overview-kpi-label">Periode data</div><div class="overview-kpi-value">{tanggal_awal:%d/%m/%Y} – {tanggal_akhir:%d/%m/%Y}</div></div>' +
            f'<div class="overview-kpi-card"><div class="overview-kpi-label">Rata-rata rating</div><div class="overview-kpi-value">{f.Rating.mean():.2f} / 5</div></div>' +
            '</div>', unsafe_allow_html=True
        )

    panel_grafik, panel_ringkasan, panel_sampel = st.columns([1, 1, 1.35], gap="small")
    with panel_grafik:
        metrik_overview = st.selectbox(
            "Pilih perbandingan",
            ["Rata-rata rating", "Rating tinggi (4–5)", "Rating rendah (1–2)"],
            key="overview_metric", label_visibility="collapsed"
        )
        show(fig_rating_rata_platform(metrik_overview), st, 225, True,
             margin=dict(l=76, r=24, t=24, b=30))

    with panel_ringkasan.container(border=True):
        st.markdown("#### Ringkasan aplikasi")
        aplikasi_pilihan = st.selectbox(
            "Pilih aplikasi", sorted(f.Platform.dropna().unique()), key="overview_app"
        )
        data_aplikasi = f[f.Platform.eq(aplikasi_pilihan)]
        ringkas = st.columns(2, gap="small")
        ringkas[0].metric("Jumlah ulasan", f"{len(data_aplikasi):,}".replace(",", "."))
        ringkas[1].metric("Rating rata-rata", f"{data_aplikasi.Rating.mean():.2f} / 5")
        sentimen_aplikasi = data_aplikasi.Sentimen.value_counts(normalize=True).reindex(SENT).fillna(0) * 100
        st.markdown(
            '<div class="sentiment-mini-grid">' + "".join(
                f'<div class="sentiment-mini"><div class="sentiment-mini-label">{label}</div>'
                f'<div class="sentiment-mini-value">{sentimen_aplikasi[label]:.1f}%</div></div>'
                for label in SENT
            ) + '</div>',
            unsafe_allow_html=True
        )

    with panel_sampel.container(border=True):
        judul_sampel, tombol_sampel = st.columns([1, 0.55], vertical_alignment="center")
        judul_sampel.markdown("#### Contoh ulasan")
        if "overview_sample_seed" not in st.session_state:
            st.session_state.overview_sample_seed = 17
        if tombol_sampel.button("Contoh lain", key="overview_sample_button", use_container_width=True):
            st.session_state.overview_sample_seed = int(np.random.randint(0, 2**31 - 1))
        data_overview = f[["Platform", "teks_asli", "Rating"]].drop_duplicates()
        sampel_overview = data_overview.sample(
            n=min(5, len(data_overview)), random_state=st.session_state.overview_sample_seed
        ).rename(columns={"Platform": "Aplikasi", "teks_asli": "Ulasan"})
        st.dataframe(
            sampel_overview, use_container_width=True, hide_index=True, height=250,
            column_config={
                "Aplikasi": st.column_config.TextColumn("Aplikasi", width=75),
                "Ulasan": st.column_config.TextColumn("Ulasan", width=225),
                "Rating": st.column_config.NumberColumn("Rating", width=55)
            }
        )

elif page == "Eksplorasi Data":
    data_eda_semua = f.copy()
    judul_eda, filter_eda = st.columns([2.8, 1], gap="small", vertical_alignment="center")
    with judul_eda:
        page_heading("Eksplorasi Data", "Pola ulasan & rating")
    aplikasi_eda = filter_eda.selectbox(
        "Platform",
        ["Semua aplikasi"] + sorted(f.Platform.dropna().unique().tolist()),
        key="eksplorasi_platform", label_visibility="collapsed"
    )
    if aplikasi_eda != "Semua aplikasi":
        f = f.loc[f.Platform.eq(aplikasi_eda)].copy()

    jumlah = len(f)
    teks_kosong = int(f.teks_asli.str.strip().eq("").sum())
    final_kosong = int(f.teks_final.str.strip().eq("").sum())
    duplikat = int(f["Review ID"].duplicated().sum()) if "Review ID" in f.columns else int(f.teks_asli.duplicated().sum())
    panjang = f.teks_asli.str.split().str.len()
    jumlah_kata_unik = len(word_freq(f.teks_final))
    a = st.columns(4, gap="small")
    a[0].metric("Rata-rata kata / ulasan", f"{panjang.mean():.1f}")
    a[1].metric("Jumlah kata unik", f"{jumlah_kata_unik:,}".replace(",", "."))
    a[2].metric("Teks asli kosong", f"{teks_kosong:,}".replace(",", "."))
    a[3].metric("Ulasan duplikat", f"{duplikat:,}".replace(",", "."))
    st.markdown('<div class="section-label">Distribusi dan perbandingan</div>', unsafe_allow_html=True)
    tinggi_eda = 245
    baris_1 = st.columns(3, gap="small")
    show(fig_rating(), baris_1[0], tinggi_eda, True)
    show(fig_panjang_teks(), baris_1[1], tinggi_eda, True)
    show(fig_panjang_rating(), baris_1[2], tinggi_eda, True)
    baris_2 = st.columns(3, gap="small")
    show(fig_scatter(data_eda_semua), baris_2[0], tinggi_eda, True,
         margin=dict(l=42, r=18, t=30, b=34))
    show(fig_rating_sebaran_platform(data_eda_semua), baris_2[1], tinggi_eda, True)
    show(fig_harian(), baris_2[2], tinggi_eda, True,
         margin=dict(l=8, r=8, t=28, b=32))

elif page == "Analisis Teks":
    judul_teks, filter_platform_teks = st.columns([2.8, 1], gap="small", vertical_alignment="center")
    with judul_teks:
        page_heading("Analisis Teks", "Preprocessing & kosakata")
    pilihan_aplikasi_teks = filter_platform_teks.selectbox(
        "Platform",
        ["Semua aplikasi"] + sorted(f.Platform.dropna().unique().tolist()),
        key="analisis_teks_platform", label_visibility="collapsed"
    )
    data_teks = f if pilihan_aplikasi_teks == "Semua aplikasi" else f.loc[f.Platform.eq(pilihan_aplikasi_teks)]
    jumlah = len(data_teks)
    final_kosong = int(data_teks.teks_final.str.strip().eq("").sum())
    b = st.columns(4, gap="small")
    token_awal = data_teks.tok_awal.mean() if "tok_awal" in data_teks.columns else np.nan
    token_akhir = data_teks.tok_akhir.mean() if "tok_akhir" in data_teks.columns else np.nan
    b[0].metric("Rata-rata token awal", f"{token_awal:.1f}" if pd.notna(token_awal) else "-")
    b[1].metric("Rata-rata token akhir", f"{token_akhir:.1f}" if pd.notna(token_akhir) else "-")
    b[2].metric("Teks akhir kosong", f"{final_kosong:,}".replace(",", "."))
    berkurang = persen(token_awal - token_akhir, token_awal) if pd.notna(token_awal) and token_awal else 0
    b[3].metric("Pengurangan token rata-rata", f"{berkurang:.1f}%")
    grafik_token, tabel_sampel = st.columns([1.2, 1], gap="small")
    show(fig_token(data_teks), grafik_token, 235, True)
    with tabel_sampel.container(border=True):
        judul_tabel, tombol_tabel = st.columns([1, 0.5], vertical_alignment="center")
        judul_tabel.markdown("#### Contoh teks preprocessing")
        if "sample_preprocessing_seed" not in st.session_state:
            st.session_state.sample_preprocessing_seed = 42
        if tombol_tabel.button("Contoh lain", key="acak_sampel_preprocessing", use_container_width=True):
            st.session_state.sample_preprocessing_seed = int(np.random.randint(0, 2**31 - 1))
        data_contoh = data_teks[["Platform", "teks_asli", "teks_final"]].drop_duplicates()
        contoh = data_contoh.sample(
            n=min(5, len(data_contoh)), random_state=st.session_state.sample_preprocessing_seed
        ).rename(columns={"teks_asli": "Sebelum Preprocessing", "teks_final": "Sesudah Preprocessing"})
        st.dataframe(
            contoh, use_container_width=True, hide_index=True, height=215,
            column_config={
                "Platform": st.column_config.TextColumn("Platform", width=75),
                "Sebelum Preprocessing": st.column_config.TextColumn("Sebelum Preprocessing", width=150),
                "Sesudah Preprocessing": st.column_config.TextColumn("Sesudah Preprocessing", width=150)
            }
        )

    teks_terpilih = data_teks.teks_final
    h_kata = 185
    c = st.columns(3, gap="small")
    kata_umum = fig_kata_umum(teks_terpilih)
    if kata_umum is None:
        c[0].info("Tidak ada teks untuk dianalisis.")
    else:
        show(kata_umum, c[0], h_kata, True, margin=dict(l=58, r=10, t=32, b=22))
    bigram_umum = fig_bigram_umum(teks_terpilih)
    if bigram_umum is None:
        c[1].info("Belum ada bigram untuk ditampilkan.")
    else:
        show(bigram_umum, c[1], h_kata, True, margin=dict(l=92, r=10, t=32, b=22))
    panel_wordcloud(c[2], 225, 440, teks_terpilih)
elif page == "Analisis Sentimen":
    page_heading("Analisis Sentimen", "Distribusi & pemeriksaan model")
    jumlah = len(f)
    jumlah_sentimen = f.Sentimen.value_counts().reindex(SENT).fillna(0).astype(int)
    metrik = st.columns(5, gap="small")
    for kolom, sentimen in enumerate(SENT):
        metrik[kolom].metric(sentimen, f"{jumlah_sentimen[sentimen]:,}".replace(",", "."))
    metrik[3].metric("Akurasi uji", f"{evaluasi_model['accuracy']:.1%}")
    metrik[4].metric("Macro F1", f"{evaluasi_model['macro_f1']:.3f}")

    kiri, tengah, kanan = st.columns([1, 1, 0.95], gap="small")
    show(fig_donut(), kiri, 235, True,
         margin=dict(l=8, r=8, t=26, b=34),
         legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5,
                     font=dict(size=10), title_text=""))
    show(fig_sent_rating(), tengah, 235, True,
         margin=dict(l=8, r=108, t=28, b=28),
         legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.04,
                     font=dict(size=9), title_text=""))
    with kanan.container(border=True):
        st.markdown("#### Cek sentimen ulasan")
        with st.form("cek_ulasan_form", clear_on_submit=False):
            teks_uji = st.text_area("Masukkan ulasan", height=72, placeholder="Contoh: aplikasinya mudah dipakai")
            cek = st.form_submit_button("Cek sentimen", use_container_width=True)
        if cek:
            if not teks_uji.strip():
                st.warning("Masukkan teks ulasan terlebih dahulu.")
            else:
                label_uji, keyakinan_uji, skor_uji, kata_berbobot, label_lexicon_uji = classify_review(teks_uji, model, vectorizer)
                st.metric("Prediksi", label_uji)
                st.metric("Keakuratan model", f"{keyakinan_uji:.1%}")
                st.metric("Skor leksikon", f"{skor_uji:+.2f}", help="Rumus: jumlah bobot kata yang cocok dibagi (jumlah token × bobot maksimum kamus). Hasil berada di antara −1 dan +1.")
                st.caption(f"Label leksikon: {label_lexicon_uji} · Rentang skor −1 sampai +1")
                if kata_berbobot:
                    with st.expander("Lihat bobot kata"):
                        st.write(" · ".join(f"{kata} ({bobot:+d})" for kata, bobot in kata_berbobot))

    show(fig_sent_platform(), kiri, 235, True,
         margin=dict(l=72, r=108, t=28, b=28),
         legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.04,
                     font=dict(size=9), title_text=""))
    show(fig_panjang_sentimen(), tengah, 235, True, margin=dict(l=36, r=8, t=26, b=24), showlegend=False)
else:
    page_heading("Kesimpulan", "Inti temuan & rekomendasi")
    proporsi_sentimen = f.Sentimen.value_counts(normalize=True).reindex(SENT).fillna(0) * 100
    sentimen_dominan = proporsi_sentimen.idxmax()
    rating_platform = f.groupby("Platform").Rating.mean().dropna()
    platform_rating_tertinggi = rating_platform.idxmax()
    platform_rating_terendah = rating_platform.idxmin()
    # Keluhan dihitung dari ulasan negatif agar sorotan selaras dengan grafik rekomendasi.
    kategori_keluhan = {
        "iklan": {"iklan", "ads", "advertisement", "advertising"},
        "bug/stabilitas": {"bug", "error", "crash", "lemot", "lag", "lambat", "macet", "hang", "loading"},
        "akses akun": {"login", "masuk", "blokir", "diblokir", "suspend", "akun"}
    }
    def _keluhan_ringkas(teks_ulasan):
        hitung = Counter()
        for ulasan in teks_ulasan:
            kata = set(re.findall(r"[a-zA-Z]+", ulasan.lower()))
            for kategori, pemicu in kategori_keluhan.items():
                if kata & pemicu:
                    hitung[kategori] += 1
        return hitung
    semua_keluhan = _keluhan_ringkas(f.loc[f.Sentimen.eq("Negatif"), "teks_final"])
    jumlah_keluhan_teratas = semua_keluhan.most_common(1)[0][1] if semua_keluhan else 0
    keluhan_teratas = semua_keluhan.most_common(1)[0][0] if semua_keluhan else "Belum terdeteksi"
    st.markdown(
        "<div class='conclusion-highlights'>"
        f"<div class='conclusion-highlight' style='--acc:{SENT_C[sentimen_dominan]}'><div class='conclusion-highlight-label'>Sentimen dominan</div>"
        f"<div class='conclusion-highlight-value'>{sentimen_dominan} {proporsi_sentimen[sentimen_dominan]:.1f}%</div>"
        f"<div class='conclusion-highlight-note'>Netral {proporsi_sentimen['Netral']:.1f}% · Negatif {proporsi_sentimen['Negatif']:.1f}%</div></div>"
        f"<div class='conclusion-highlight' style='--acc:#a78bfa'><div class='conclusion-highlight-label'>Rating tertinggi</div>"
        f"<div class='conclusion-highlight-value'>{platform_rating_tertinggi} {rating_platform[platform_rating_tertinggi]:.2f}/5</div>"
        f"<div class='conclusion-highlight-note'>Rata-rata semua platform {f.Rating.mean():.2f}/5</div></div>"
        f"<div class='conclusion-highlight' style='--acc:#be4b7a'><div class='conclusion-highlight-label'>Rating terendah</div>"
        f"<div class='conclusion-highlight-value'>{platform_rating_terendah} {rating_platform[platform_rating_terendah]:.2f}/5</div>"
        f"<div class='conclusion-highlight-note'>Selisih {rating_platform[platform_rating_tertinggi] - rating_platform[platform_rating_terendah]:.2f} dari yang tertinggi</div></div>"
        f"<div class='conclusion-highlight' style='--acc:#f5d0fe'><div class='conclusion-highlight-label'>Keluhan terbanyak</div>"
        f"<div class='conclusion-highlight-value'>{keluhan_teratas}</div>"
        f"<div class='conclusion-highlight-note'>{jumlah_keluhan_teratas:,} ulasan negatif</div></div></div>",
        unsafe_allow_html=True
    )
    st.markdown('<div class="section-label">Inti temuan</div>', unsafe_allow_html=True)
    visual = st.columns(3, gap="small")
    show(fig_donut(), visual[0], 260, True,
         margin=dict(l=8, r=8, t=28, b=34),
         legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5,
                     font=dict(size=9), title_text=""))
    show(fig_rating_rata_platform("Rata-rata rating"), visual[1], 260, True,
         margin=dict(l=72, r=30, t=28, b=22))

    semua_keluhan = _keluhan_ringkas(f.loc[f.Sentimen.eq("Negatif"), "teks_final"])
    sentimen_platform = (pd.crosstab(f.Platform, f.Sentimen, normalize="index")
                         .reindex(columns=SENT).fillna(0) * 100)
    platform_neg_tertinggi = sentimen_platform["Negatif"].idxmax()
    porsi_neg_tertinggi = sentimen_platform.loc[platform_neg_tertinggi, "Negatif"]
    if semua_keluhan:
        data_keluhan = pd.DataFrame(semua_keluhan.most_common(), columns=["Keluhan", "Jumlah"])
        data_keluhan = data_keluhan.iloc[::-1]
        warna_keluhan = {"akses akun": "#be4b7a", "bug/stabilitas": "#f5d0fe", "iklan": "#a78bfa"}
        fig_keluhan = px.bar(
            data_keluhan, x="Jumlah", y="Keluhan", orientation="h", color="Keluhan",
            color_discrete_map=warna_keluhan, title="Keluhan pada ulasan negatif",
            text="Jumlah", category_orders={"Keluhan": data_keluhan.Keluhan.tolist()}
        )
        fig_keluhan.update_traces(textposition="outside", cliponaxis=False, showlegend=False)
        fig_keluhan.update_layout(showlegend=False)
        fig_keluhan.update_xaxes(range=[0, max(data_keluhan.Jumlah.max() * 1.2, 1)])
        show(fig_keluhan, visual[2], 260, True, margin=dict(l=12, r=24, t=28, b=22))
    else:
        visual[2].info("Belum ada kategori keluhan yang terdeteksi.")

    st.markdown('<div class="section-label">Rekomendasi</div>', unsafe_allow_html=True)
    keluhan_urut = semua_keluhan.most_common()
    maksimum_keluhan = max((n for _, n in keluhan_urut), default=1)
    baris_keluhan = "".join(
        f"<div class='conclusion-action-line'><span>{nama}</span>"
        f"<span class='conclusion-action-track'><i style='width:{jumlah / maksimum_keluhan * 100:.1f}%'></i></span>"
        f"<b>{jumlah:,}</b></div>"
        for nama, jumlah in keluhan_urut
    )
    # Gunakan hasil prediksi hybrid yang sama dengan donat distribusi sentimen.
    target_proporsi = f.Sentimen.value_counts(normalize=True).reindex(SENT).fillna(0) * 100
    class_segments = "".join(
        f"<i style='width:{target_proporsi[label]:.2f}%;background:{SENT_C[label]}'></i>"
        for label in SENT
    )
    class_legend = "".join(
        f"<div class='conclusion-class-item'><span>{label}</span><b>{target_proporsi[label]:.1f}%</b></div>"
        for label in SENT
    )
    slug_neg = PLATFORM_LOGOS.get(platform_neg_tertinggi)
    ikon_neg = f"<img src='https://cdn.simpleicons.org/{slug_neg}' alt=''>" if slug_neg else ""
    st.markdown(
        "<div class='conclusion-actions'>"
        "<div class='conclusion-action' style='--acc:#a78bfa'>"
        "<div class='conclusion-action-head'><span>Pengembang aplikasi</span><span class='conclusion-action-number'>01</span></div>"
        f"<div class='conclusion-action-lines'>{baris_keluhan}</div>"
        f"<div class='conclusion-platform-focus'><span>Negatif tertinggi · {ikon_neg}{platform_neg_tertinggi}</span>"
        f"<b>{porsi_neg_tertinggi:.1f}%</b></div>"
        f"<div class='conclusion-focus-track'><i style='width:{porsi_neg_tertinggi:.1f}%'></i></div></div>"
        "<div class='conclusion-action' style='--acc:#be4b7a'>"
        "<div class='conclusion-action-head'><span>Model sentimen</span><span class='conclusion-action-number'>02</span></div>"
        "<div class='conclusion-action-tags'>"
        f"<span class='conclusion-action-tag'>Netral · {target_proporsi['Netral']:.1f}%</span>"
        f"<span class='conclusion-action-tag'>Macro F1 · {evaluasi_model['macro_f1']:.3f}</span>"
        "<span class='conclusion-action-tag'>Seimbangkan kelas</span>"
        f"</div><div class='conclusion-class-mix'><div class='conclusion-class-bar'>{class_segments}</div>"
        f"<div class='conclusion-class-legend'>{class_legend}</div></div></div></div>",
        unsafe_allow_html=True
    )
