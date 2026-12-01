import io
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Dashboard Sentimen Ulasan", layout="wide")

# ------------------------------------------------------------------ gaya (font, warna, navigasi)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Sora:wght@500;600;700&display=swap');

/* Font isi: DM Sans (semua teks kecuali ikon dan kode). :where() = prioritas rendah agar font judul bisa menimpa */
:where(.stApp, .stApp *:not([data-testid="stIconMaterial"]):not([class*="material"]):not(code):not(pre):not(kbd)) {
    font-family: 'DM Sans', sans-serif !important;
}
/* Font judul dan angka: Sora */
.stApp :is(h1, h2, h3, h4, h5, h6), .stApp :is(h1, h2, h3, h4, h5, h6) *, .hero h1, [data-testid="stMetricValue"] {
    font-family: 'Sora', sans-serif !important;
    letter-spacing: -0.01em;
}

#MainMenu, .stDeployButton {visibility: hidden;}
.block-container {padding-top: 1.6rem; max-width: 1500px;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(167, 139, 250, 0.22);}

/* Header */
.hero {
    background: linear-gradient(135deg, #34236a 0%, #231742 70%);
    border: 1px solid rgba(167, 139, 250, 0.28);
    border-radius: 16px;
    padding: 22px 28px;
    margin-bottom: 14px;
}
.hero h1 {margin: 0; padding: 0; font-size: 1.95rem; font-weight: 700; color: #f3e8ff;}
.hero p {margin: 6px 0 0; color: #c4b5fd; font-size: 0.98rem;}

/* Navigasi bagian (pil besar) */
div[role="radiogroup"] {
    display: flex; flex-wrap: wrap; gap: 8px;
    background-color: #231742; padding: 10px; border-radius: 12px;
    border: 1px solid rgba(167, 139, 250, 0.22); margin: 4px 0 14px;
}
div[role="radiogroup"] label > div:first-child {display: none;}
div[role="radiogroup"] label {
    background-color: transparent; padding: 10px 20px; border-radius: 8px;
    cursor: pointer; transition: all 0.2s ease; margin: 0 !important;
}
div[role="radiogroup"] label p {font-size: 1rem !important; font-weight: 600 !important; color: #c4b5fd !important;}
div[role="radiogroup"] label:has(input:checked) {background-color: #7c3aed !important;}
div[role="radiogroup"] label:has(input:checked) p {color: #ffffff !important;}
div[role="radiogroup"] label:hover {background-color: rgba(124, 58, 237, 0.28);}

/* Judul bagian */
.sec {margin: 4px 0 2px; font-family: 'Sora', sans-serif !important; font-size: 1.15rem; font-weight: 600; color: #f3e8ff;}
.sec-sub {margin: 0 0 10px; color: #c4b5fd; font-size: 0.9rem;}

span[data-baseweb="tag"] {background-color: #5b21b6 !important; color: #f3e8ff !important;}
</style>
""", unsafe_allow_html=True)

SENT = ["Positif", "Netral", "Negatif"]
SENT_C = {"Positif": "#a78bfa", "Netral": "#f5d0fe", "Negatif": "#be4b7a"}
RATING_C = {"1": "#be4b7a", "2": "#e0a3bf", "3": "#f5d0fe", "4": "#c4b5fd", "5": "#a78bfa"}
DEFAULT_FILE = Path(__file__).parent / "Preprocessing_Tanpa_Stemming.xlsx"
FONT_BODY = "DM Sans, sans-serif"
FONT_HEAD = "Sora, sans-serif"
PLOT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=55, b=10), height=380,
            font=dict(family=FONT_BODY, size=13, color="#e9ddff"),
            title=dict(font=dict(family=FONT_HEAD, size=16, color="#f3e8ff")),
            legend=dict(font=dict(family=FONT_BODY, size=12)))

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
    "benci": -4, "kesal": -4, "rugi": -4, "palsu": -4, "gangguan": -3
}



# ------------------------------------------------------------------ util
def idn(x, d=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def show(fig, c=st, **layout):
    fig.update_layout(**PLOT)
    if layout:
        fig.update_layout(**layout)
    with c.container(border=True):
        st.plotly_chart(fig, use_container_width=True)


def section(title, sub=""):
    st.markdown(f'<div class="sec">{title}</div>' + (f'<div class="sec-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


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
        sc = sum(pos_dict.get(w, 0) + neg_dict.get(w, 0) for w in t.split())
        scores.append(sc)
        if sc > 0:
            labels.append("Positif")
        elif sc < 0:
            labels.append("Negatif")
        else:
            labels.append("Netral")
    return pd.Series(labels, index=texts.index), pd.Series(scores, index=texts.index)


@st.cache_data
def word_freq(texts: pd.Series) -> Counter:
    return Counter(w for t in texts for w in t.split())



# ------------------------------------------------------------------ sidebar
st.sidebar.title("Pengaturan")
up = st.sidebar.file_uploader("Data_Master (xlsx)", type="xlsx")
if up is not None:
    df = load_master(up.getvalue())
elif DEFAULT_FILE.exists():
    df = load_master(str(DEFAULT_FILE))
else:
    st.info("Unggah file Data_Master (.xlsx) di sidebar untuk memulai.")
    st.stop()

lab_up = st.sidebar.file_uploader("Label sentimen (opsional)", type=["csv", "xlsx"])
lex_up = st.sidebar.file_uploader("Kamus Lexicon (opsional)", type=["csv", "xlsx", "tsv"])

pos_dict, neg_dict = LEXICON_POS.copy(), LEXICON_NEG.copy()
if lex_up is not None:
    buf = io.BytesIO(lex_up.getvalue())
    if lex_up.name.lower().endswith(".tsv"):
        ldf = pd.read_csv(buf, sep="\t")
    elif lex_up.name.lower().endswith(".csv"):
        ldf = pd.read_csv(buf)
    else:
        ldf = pd.read_excel(buf)
    ldf.columns = [c.strip().lower() for c in ldf.columns]
    w_col = next((c for c in ["kata", "word", "term", "token"] if c in ldf.columns), None)
    b_col = next((c for c in ["bobot", "weight", "score", "skor", "nilai"] if c in ldf.columns), None)
    if w_col and b_col:
        ldf[w_col] = ldf[w_col].astype(str).str.strip().str.lower()
        ldf[b_col] = pd.to_numeric(ldf[b_col], errors="coerce").fillna(0)
        pos_dict = dict(zip(ldf[ldf[b_col] > 0][w_col], ldf[ldf[b_col] > 0][b_col]))
        neg_dict = dict(zip(ldf[ldf[b_col] < 0][w_col], ldf[ldf[b_col] < 0][b_col]))

lex_mode = False
if lab_up is not None:
    df = df.merge(load_labels(lab_up.getvalue(), lab_up.name), on="Review ID", how="left")
    df["Sentimen"] = df["Sentimen"].where(df["Sentimen"].isin(SENT), "Netral")
elif "Sentimen" not in df.columns:
    lex_mode = True
    df["Sentimen"], df["Skor_Lexicon"] = label_lexicon(df.teks_final, pos_dict, neg_dict)

st.sidebar.header("Filter")
plat = st.sidebar.multiselect("Platform", sorted(df.Platform.unique()), default=sorted(df.Platform.unique()))
rat = st.sidebar.multiselect("Rating", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
sen = st.sidebar.multiselect("Sentimen", SENT, default=SENT)
dmin, dmax = df.Tanggal.dt.date.min(), df.Tanggal.dt.date.max()
dr = st.sidebar.date_input("Rentang tanggal", (dmin, dmax), min_value=dmin, max_value=dmax)
d1, d2 = dr if isinstance(dr, tuple) and len(dr) == 2 else (dmin, dmax)

f = df[df.Platform.isin(plat) & df.Rating.isin(rat) & df.Sentimen.isin(sen) & df.Tanggal.dt.date.between(d1, d2)]

st.markdown('<div class="hero"><h1>Dashboard Sentimen Ulasan Media Sosial</h1></div>', unsafe_allow_html=True)
if f.empty:
    st.warning("Tidak ada data untuk filter ini.")
    st.stop()

PAGES = ["Gambaran Umum", "Perbandingan Platform", "Kata Dominan", "Waktu & Cakupan Data"]
page = st.radio("Navigasi", PAGES, horizontal=True, label_visibility="collapsed")

# ================================================================== 1 GAMBARAN UMUM
if page == PAGES[0]:
    r = f.Rating
    c1, c2, c3 = st.columns([1, 1.2, 1.2])
    sc = f.Sentimen.value_counts().reindex(SENT).fillna(0).reset_index()
    sc.columns = ["Sentimen", "Jumlah"]
    show(px.pie(sc, names="Sentimen", values="Jumlah", hole=.55, color="Sentimen", color_discrete_map=SENT_C, category_orders={"Sentimen": SENT}, title="Distribusi sentimen"), c1)
    rc = r.value_counts().sort_index().reset_index()
    rc.columns = ["Rating", "Jumlah"]
    rc["R"] = rc.Rating.astype(str)
    rc["Persen"] = rc.Jumlah / rc.Jumlah.sum() * 100
    show(px.bar(rc, x="R", y="Jumlah", color="R", color_discrete_map=RATING_C, text=rc.Persen.map(lambda x: f"{x:.1f}%"), title="Distribusi rating", labels={"R": "Rating"}), c2, showlegend=False)
    ps = (pd.crosstab(f.R, f.Sentimen, normalize="index") * 100).reindex(columns=SENT).fillna(0).reset_index().melt("R", var_name="Sentimen", value_name="Persen")
    show(px.bar(ps, x="R", y="Persen", color="Sentimen", color_discrete_map=SENT_C, category_orders={"Sentimen": SENT}, title="Sentimen per rating (%)", labels={"R": "Rating"}), c3)

# ================================================================== 2 PERBANDINGAN PLATFORM
elif page == PAGES[1]:
    bp = f.groupby("Platform").agg(Ulasan=("Rating", "size"), Rata_rating=("Rating", "mean"), Rata_token=("tok_akhir", "mean")).reset_index()
    sp = (pd.crosstab(f.Platform, f.Sentimen, normalize="index").reindex(columns=SENT).fillna(0) * 100).reset_index()
    c1, c2 = st.columns(2)
    ps = sp.sort_values("Negatif")[["Platform"] + SENT].melt("Platform", var_name="Sentimen", value_name="Persen")
    show(px.bar(ps, y="Platform", x="Persen", color="Sentimen", orientation="h", color_discrete_map=SENT_C, category_orders={"Sentimen": SENT}, text_auto=".1f", title="Komposisi sentimen per platform (%)"), c1)
    dist = (pd.crosstab(f.Platform, f.R, normalize="index") * 100).reset_index().melt("Platform", var_name="Rating", value_name="Persen")
    show(px.bar(dist, x="Platform", y="Persen", color="Rating", color_discrete_map=RATING_C, text_auto=".0f", category_orders={"Rating": list("12345")}, title="Komposisi rating per platform (%)"), c2)
    c1, c2 = st.columns(2)
    fig = px.scatter(bp, x="Rata_token", y="Rata_rating", size="Ulasan", text="Platform", title="Panjang ulasan vs rata-rata rating", labels={"Rata_token": "Rata-rata token", "Rata_rating": "Rata-rata rating"})
    fig.update_traces(textposition="top center", marker_color="#a78bfa")
    show(fig, c1)
    g = f.groupby("Platform").agg(Sebelum=("tok_awal", "mean"), Sesudah=("tok_akhir", "mean")).reset_index().melt("Platform", var_name="Tahap", value_name="Rata-rata token")
    show(px.bar(g, x="Platform", y="Rata-rata token", color="Tahap", barmode="group", text_auto=".1f", title="Token sebelum vs sesudah preprocessing", color_discrete_map={"Sebelum": "#f5d0fe", "Sesudah": "#a78bfa"}), c2)

# ================================================================== 3 KATA DOMINAN
elif page == PAGES[2]:
    n = st.slider("Jumlah kata ditampilkan", 5, 25, 12)
    c1, c2 = st.columns(2)
    for col, s_ in ((c1, "Positif"), (c2, "Negatif")):
        cnt = word_freq(f[f.Sentimen == s_].teks_final)
        if cnt:
            d = pd.DataFrame(cnt.most_common(n), columns=["item", "frekuensi"]).iloc[::-1]
            show(px.bar(d, x="frekuensi", y="item", orientation="h", title=f"Top kata: {s_}", color_discrete_sequence=[SENT_C[s_]]), col)
        else:
            col.info(f"Tidak ada ulasan {s_}.")
    st.markdown("&nbsp;")
    section("Word cloud")
    wsel = st.selectbox("Tampilkan untuk", ["Semua"] + SENT, label_visibility="collapsed")
    sub = f if wsel == "Semua" else f[f.Sentimen == wsel]
    try:
        from wordcloud import WordCloud
        frq = word_freq(sub.teks_final)
        if frq:
            with st.container(border=True):
                st.image(WordCloud(width=1400, height=450, background_color="#170f27", colormap="Purples", max_words=120).generate_from_frequencies(dict(frq)).to_array(), use_container_width=True)
    except ImportError:
        st.info("Paket `wordcloud` belum terpasang. Jalankan: py -m pip install wordcloud")

# ================================================================== 4 WAKTU & CAKUPAN DATA
else:
    days = st.slider("Tampilkan N hari terakhir", 7, 120, 30)
    rr = f[f.Tanggal >= f.Tanggal.max() - pd.Timedelta(days=days)]
    pp = rr.groupby([rr.Tanggal.dt.date, "Platform"]).size().reset_index(name="Ulasan")
    pp.columns = ["Tanggal", "Platform", "Ulasan"]
    show(px.line(pp, x="Tanggal", y="Ulasan", color="Platform", title="Ulasan harian per platform"), st, height=420)
    st.markdown("&nbsp;")
    section("Cakupan tanggal per platform")
    cov = f.groupby("Platform").Tanggal.agg(Mulai="min", Selesai="max").reset_index()
    cov["Hari cakupan"] = (cov.Selesai - cov.Mulai).dt.days
    st.dataframe(cov, hide_index=True, use_container_width=True, column_config={
        "Mulai": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm"), "Selesai": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm")})
