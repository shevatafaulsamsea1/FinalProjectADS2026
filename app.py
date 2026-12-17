import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Segmentasi Rumah Tangga & Kupon | Maroon Edition",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==============================================================================
# 1. TEMA WARNA MAROON + CHAMPAGNE GOLD + WARM CHARCOAL
# ==============================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Poppins:wght@400;500;600;700&display=swap');

:root {
    --primary-color: #D4AF6A !important;
}

html {
    scroll-behavior: smooth;
}

html, body, [class*="css"], .stApp {
    background-color: #110B0D !important;
    color: #F7F2F3 !important;
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1360px !important;
}

.mono {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
}

.maroon-panel {
    background: linear-gradient(155deg, #241016 0%, #180C10 100%);
    border: 1px solid #4A1E29;
    border-radius: 12px;
    padding: 18px 20px;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.maroon-panel:hover {
    border-color: #D4AF6A;
    transform: translateY(-2px);
}

.gold-accent-card {
    background-color: #1A1114;
    border: 1px solid #3D1C24;
    border-top: 3px solid #D4AF6A;
    border-radius: 10px;
    padding: 16px 18px;
}

.callout-banner {
    background: linear-gradient(90deg, rgba(122, 31, 53, 0.35) 0%, rgba(26, 17, 20, 0.95) 100%);
    border: 1px solid #6E2536;
    border-left: 4px solid #D4AF6A;
    border-radius: 10px;
    padding: 15px 20px;
    margin-bottom: 16px;
}
.callout-banner.alert-tone {
    border-left-color: #E88D72;
    background: linear-gradient(90deg, rgba(138, 46, 36, 0.32) 0%, rgba(26, 17, 20, 0.95) 100%);
}

.eyebrow {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #D4AF6A;
    margin-bottom: 6px;
}
.metric-big {
    font-family: 'JetBrains Mono', monospace;
    font-size: 26px;
    font-weight: 600;
    color: #F7F2F3;
    line-height: 1.15;
}
.metric-sub {
    font-size: 12px;
    color: #C7B4B9;
    margin-top: 6px;
}

.bar-track {
    width: 100%;
    height: 6px;
    background-color: #2B141A;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 6px;
}
.bar-fill-gold {
    height: 100%;
    background: linear-gradient(90deg, #9E2A45 0%, #D4AF6A 100%);
}

.tbl-wrap {
    background-color: #1A1114;
    border: 1px solid #3D1C24;
    border-radius: 10px;
    overflow-x: auto;
}
table.m-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}
table.m-table thead th {
    text-align: left;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #D4AF6A;
    padding: 12px 15px;
    background-color: #241016;
    border-bottom: 1px solid #4A1E29;
}
table.m-table thead th.num,
table.m-table tbody td.num {
    text-align: right;
}
table.m-table tbody td.num {
    font-family: 'JetBrains Mono', monospace;
}
table.m-table tbody tr {
    border-bottom: 1px solid #2A151B;
}
table.m-table tbody tr:last-child {
    border-bottom: none;
}
table.m-table tbody td {
    padding: 11px 15px;
    color: #F7F2F3;
}

.pill-gold {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    color: #F6E2B3;
    background-color: #36151E;
    border: 1px solid #D4AF6A;
}
.pill-rose {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    color: #FFB4A2;
    background-color: #3B1719;
    border: 1px solid #A84438;
}
.pill-muted {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 500;
    color: #D2C2C6;
    background-color: #241519;
    border: 1px solid #4A252E;
}

div[data-testid="stPlotlyChart"] {
    background-color: #1A1114 !important;
    border: 1px solid #3D1C24 !important;
    border-radius: 10px !important;
    padding: 10px 12px !important;
    overflow: hidden !important;
}
div[data-testid="stForm"] {
    background-color: #1A1114 !important;
    border: 1px solid #4A1E29 !important;
    border-radius: 10px !important;
    padding: 18px 20px !important;
}
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #1A1114 !important;
    border: 1px solid #4A1E29 !important;
    border-radius: 8px !important;
    color: #F7F2F3 !important;
    font-size: 13px !important;
}
input {
    color: #F7F2F3 !important;
    font-family: 'JetBrains Mono', monospace !important;
}
label[data-testid="stWidgetLabel"] p {
    font-size: 12px !important;
    color: #C7B4B9 !important;
}
.stDownloadButton button, .stButton button, div[data-testid="stFormSubmitButton"] button {
    background-color: #3B121D !important;
    color: #F6E2B3 !important;
    border: 1px solid #D4AF6A !important;
    border-radius: 8px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}
.stDownloadButton button:hover, .stButton button:hover, div[data-testid="stFormSubmitButton"] button:hover {
    background-color: #5C1A2C !important;
}
div[data-testid="stRadio"] > div {
    gap: 10px;
    flex-wrap: wrap;
}
</style>
""",
    unsafe_allow_html=True,
)


def fmt_usd(val: float, gold: bool = False) -> str:
    txt = f"{float(val):,.2f}"
    whole, dec = txt.split(".")
    cls = ' style="color:#D4AF6A;"' if gold else ""
    return (
        f'<span class="mono">'
        f'<span style="color:#B8A3A8; font-size:0.8em;">$</span>'
        f'<span{cls}>{whole}</span>'
        f'<span style="color:#B8A3A8; font-size:0.8em;">.{dec}</span>'
        f"</span>"
    )


# ==============================================================================
# 2. DATA LOADER & MODEL K-MEANS + PCA
# ==============================================================================
CLUSTER_FEATURES = [
    "recency",
    "frequency",
    "monetary",
    "discount_ratio",
    "private_brand_share",
]

PALETTE = {
    "high_value": "#D4AF6A",      # Champagne Gold
    "private_loyal": "#9E2A45",   # Rich Crimson Maroon
    "discount_hunter": "#E88D72", # Coral Terracotta
    "dormant": "#8E737B",         # Dusty Mauve
}

SHORT_LABELS = {
    "high_value": "Nilai Tinggi",
    "private_loyal": "Private Label",
    "discount_hunter": "Pemburu Diskon",
    "dormant": "Pasif / Dormant",
}

DATA_CANDIDATES = [
    "Data_Bersih_FP_ADS_2026_Dataset1.xlsx",
    "data_bersih_fp_ads_2026_dataset1.xlsx",
]


def _file_sig():
    for f in DATA_CANDIDATES:
        if os.path.exists(f):
            return f"{f}:{os.path.getmtime(f)}:{os.path.getsize(f)}"
    return "sim_fallback"


@st.cache_data(show_spinner=False)
def load_all_sheets(_sig: str):
    fpath = next((f for f in DATA_CANDIDATES if os.path.exists(f)), None)
    if fpath is not None:
        xls = pd.ExcelFile(fpath)
        hh = pd.read_excel(xls, "Household_Master_Clean")
        tx = pd.read_excel(xls, "Transactions_Clean") if "Transactions_Clean" in xls.sheet_names else pd.DataFrame()
        coup = pd.read_excel(xls, "Coupons_Clean") if "Coupons_Clean" in xls.sheet_names else pd.DataFrame()
        return hh, tx, coup, fpath

    rng = np.random.default_rng(42)
    specs = [
        ("high_value", 1238, 7.0, 27.0, 122.245, 0.1549, 0.2781, 0.3013, 0.75),
        ("private_loyal", 327, 45.0, 7.0, 24.450, 0.1398, 0.5653, 0.0336, 0.03),
        ("discount_hunter", 286, 42.0, 7.0, 23.345, 0.3013, 0.2481, 0.0559, 0.35),
        ("dormant", 521, 50.0, 5.0, 22.610, 0.0874, 0.1426, 0.0192, 0.04),
    ]
    rows = []
    hid = 1
    for _, cnt, m_rec, m_freq, m_mon, m_disc, m_priv, red_p, m_cdisc in specs:
        rec = np.clip(rng.lognormal(np.log(max(m_rec, 1.0)), 0.65, cnt), 0, 365).astype(int)
        freq = np.clip(rng.lognormal(np.log(max(m_freq, 1.0)), 0.55, cnt), 1, 150).astype(int)
        mon = np.round(np.clip(rng.lognormal(np.log(max(m_mon, 1.0)), 0.65, cnt), 0.5, 1200.0), 2)
        disc = np.clip(rng.beta(2.5, max(2.5 * (1.0 - m_disc) / max(m_disc, 0.02), 1.0), cnt), 0.0, 0.85)
        priv = np.clip(rng.beta(2.5, max(2.5 * (1.0 - m_priv) / max(m_priv, 0.02), 1.0), cnt), 0.0, 1.0)
        is_red = (rng.random(cnt) < red_p).astype(int)
        c_disc = np.round(mon * disc * 0.04 * (0.5 + rng.random(cnt)) + m_cdisc * 0.2 * is_red, 2)
        r_disc = np.round(np.maximum(mon * disc - c_disc, 0.0), 2)
        m_disc_v = np.round(c_disc * 0.2, 2)
        rec_camp = ((is_red == 1) | (rng.random(cnt) < 0.55)).astype(int)
        ca = np.where(rec_camp == 1, rng.poisson(1.5, cnt), 0)
        cb = np.where(rec_camp == 1, rng.poisson(1.0, cnt), 0)
        cc = np.where(rec_camp == 1, rng.poisson(0.25, cnt), 0)
        rows.append(
            pd.DataFrame(
                {
                    "household_id": np.arange(hid, hid + cnt),
                    "frequency": freq,
                    "monetary": mon,
                    "total_retail_disc": r_disc,
                    "total_coupon_disc": c_disc,
                    "total_coupon_match_disc": m_disc_v,
                    "recency": rec,
                    "discount_ratio": np.round(disc, 4),
                    "private_brand_share": np.round(priv, 4),
                    "camp_A_count": ca,
                    "camp_B_count": cb,
                    "camp_C_count": cc,
                    "total_campaigns": ca + cb + cc,
                    "total_redemptions": np.where(is_red == 1, rng.integers(1, 7, cnt), 0),
                    "received_campaign": rec_camp,
                    "is_redeemer": is_red,
                }
            )
        )
        hid += cnt
    hh_fb = pd.concat(rows, ignore_index=True)
    tx_fb = pd.DataFrame(
        {
            "week": rng.integers(1, 53, 2000),
            "sales_value": np.round(rng.uniform(1.0, 22.0, 2000), 2),
            "coupon_disc": np.where(rng.random(2000) < 0.04, np.round(rng.uniform(0.25, 2.5, 2000), 2), 0.0),
            "product_category": rng.choice(
                ["SOFT DRINKS", "FROZEN PIZZA", "COLD CEREAL", "REFRGRATD DOUGH PRODUCTS", "YOGURT", "FRZN MEAT/MEAT DINNERS", "BATH TISSUES"],
                2000,
            ),
        }
    )
    coup_fb = pd.DataFrame({"coupon_upc": np.arange(1, 982), "campaign_id": rng.integers(1, 28, 981), "product_id": rng.integers(100, 9999, 981)})
    return hh_fb, tx_fb, coup_fb, "Simulasi Lokal"


@st.cache_resource(show_spinner=False)
def train_segmentation(hh_df: pd.DataFrame, _sig: str):
    df = hh_df.copy()
    for col, dflt in [
        ("recency", 0.0),
        ("frequency", 1.0),
        ("monetary", 0.0),
        ("discount_ratio", 0.0),
        ("private_brand_share", 0.0),
        ("total_retail_disc", 0.0),
        ("total_coupon_disc", 0.0),
        ("total_coupon_match_disc", 0.0),
        ("camp_A_count", 0),
        ("camp_B_count", 0),
        ("camp_C_count", 0),
        ("total_campaigns", 0),
        ("total_redemptions", 0),
        ("received_campaign", 0),
        ("is_redeemer", 0),
    ]:
        if col not in df.columns:
            df[col] = dflt

    x_in = df[CLUSTER_FEATURES].fillna(0.0).copy()
    skewed_cols = ["recency", "frequency", "monetary"]
    for c in skewed_cols:
        x_in[c] = np.log1p(x_in[c].clip(lower=0.0))

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_in)

    pca_full = PCA(random_state=42).fit(x_scaled)
    pca2 = PCA(n_components=2, random_state=42)
    coords2 = pca2.fit_transform(x_scaled)

    k_vals = list(range(2, 8))
    inertias, sils = [], []
    for k in k_vals:
        km_t = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
        lbl_t = km_t.fit_predict(x_scaled)
        inertias.append(float(km_t.inertia_))
        sils.append(float(silhouette_score(x_scaled, lbl_t, random_state=42)))

    km = KMeans(n_clusters=4, init="k-means++", n_init=20, random_state=42)
    labels = km.fit_predict(x_scaled)

    df["Cluster"] = labels
    df["PC1"] = coords2[:, 0]
    df["PC2"] = coords2[:, 1]

    grp = df.groupby("Cluster").agg(
        med_mon=("monetary", "median"),
        mean_priv=("private_brand_share", "mean"),
        mean_disc=("discount_ratio", "mean"),
    )
    rem = set(grp.index)
    persona = {}

    c_hv = grp.loc[list(rem), "med_mon"].idxmax()
    persona[c_hv] = {
        "key": "high_value",
        "name": "Nilai Tinggi & Aktif",
        "badge": "SEGMEN UTAMA KUPON",
        "coupon_plan": "Kupon Bernilai Tinggi & Kategori Segar",
        "desc": "Frekuensi tinggi, recency rendah, dan belanja bersih terbesar. Respon penukaran kupon paling kuat sehingga layak menerima kupon kategori pemicu & multipack.",
    }
    rem.remove(c_hv)

    c_pr = grp.loc[list(rem), "mean_priv"].idxmax()
    persona[c_pr] = {
        "key": "private_loyal",
        "name": "Pembeli Private Label",
        "badge": "LOYAL MEREK TOKO",
        "coupon_plan": "Kupon Cross-Sell & Bundling Private Brand",
        "desc": "Pangsa pembelian private brand menonjol. Arahkan kupon produk private label pendamping untuk memperluas keranjang belanja.",
    }
    rem.remove(c_pr)

    c_di = grp.loc[list(rem), "mean_disc"].idxmax()
    persona[c_di] = {
        "key": "discount_hunter",
        "name": "Pemburu Diskon",
        "badge": "SENSITIF PROMO",
        "coupon_plan": "Kupon Bersyarat Belanja Minimum",
        "desc": "Rasio diskon paling tinggi di portofolio. Gunakan kupon kategori spesifik dengan ambang belanja minimum agar margin tetap terjaga.",
    }
    rem.remove(c_di)

    c_do = list(rem)[0]
    persona[c_do] = {
        "key": "dormant",
        "name": "Pasif / Dormant",
        "badge": "PERLU REAKTIVASI",
        "coupon_plan": "Kupon Pembuka Kunjungan Awal",
        "desc": "Frekuensi rendah dengan jeda kunjungan lebih panjang. Berikan kupon aktivasi ringan untuk memicu kunjungan ulang.",
    }

    loads = pd.DataFrame(
        {
            "feature": CLUSTER_FEATURES,
            "PC1": pca_full.components_[0],
            "PC2": pca_full.components_[1],
        }
    )
    loads["abs_max"] = loads[["PC1", "PC2"]].abs().max(axis=1)
    loads = loads.sort_values("abs_max", ascending=True)

    meta = {
        "k_vals": k_vals,
        "inertias": inertias,
        "sils": sils,
        "var_ratio": pca_full.explained_variance_ratio_.tolist(),
        "cum_var": np.cumsum(pca_full.explained_variance_ratio_).tolist(),
        "n_pca85": int(np.argmax(np.cumsum(pca_full.explained_variance_ratio_) >= 0.85) + 1),
        "loads": loads,
    }
    return df, skewed_cols, scaler, km, persona, meta


sig = _file_sig()
hh_raw, tx_raw, coup_raw, src_name = load_all_sheets(sig)
df_seg, skewed_cols, scaler, km_model, persona_map, pca_meta = train_segmentation(hh_raw, sig)

df_seg["Seg_Key"] = df_seg["Cluster"].map(lambda c: persona_map[c]["key"])
df_seg["Seg_Name"] = df_seg["Cluster"].map(lambda c: persona_map[c]["name"])
df_seg["Coupon_Plan"] = df_seg["Cluster"].map(lambda c: persona_map[c]["coupon_plan"])

ordered_clusters = sorted(persona_map.keys())
ALL_OPT = "Semua Rumah Tangga"
seg_choices = [ALL_OPT] + [persona_map[c]["name"] for c in ordered_clusters]

if "sel_seg" not in st.session_state:
    st.session_state.sel_seg = ALL_OPT

# ==============================================================================
# 3. LAYOUT BARU: KARTU 3D MAROON & GOLD DI KIRI, PANEL RINGKAS DI KANAN
# ==============================================================================
card_items = []
for i, cid in enumerate(ordered_clusters):
    sub = df_seg[df_seg["Cluster"] == cid]
    card_items.append(
        {
            "name": persona_map[cid]["name"],
            "badge": persona_map[cid]["badge"],
            "plan": persona_map[cid]["coupon_plan"],
            "med_mon": f"${sub['monetary'].median():,.2f}",
            "avg_coup": f"${sub['total_coupon_disc'].mean():,.2f}",
            "red_pct": f"{sub['is_redeemer'].mean() * 100:.1f}%",
            "share": f"{len(sub) / len(df_seg) * 100:.1f}%",
            "pan": f"•••• •••• •••• {7010 + i}",
            "code": f"CPN-{20 + i * 5}",
        }
    )

n_coupons_total = int(coup_raw["coupon_upc"].nunique()) if (not coup_raw.empty and "coupon_upc" in coup_raw.columns) else 981
n_camps_total = int(coup_raw["campaign_id"].nunique()) if (not coup_raw.empty and "campaign_id" in coup_raw.columns) else 27

hero_left, hero_right = st.columns([1.05, 1.35], gap="large")

with hero_left:
    card_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Poppins:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{
        background: transparent;
        color: #F7F2F3;
        font-family: 'Poppins', sans-serif;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        height: 100%;
        padding: 10px 4px;
        perspective: 1100px;
      }}
      @keyframes sway {{
        0%, 100% {{ transform: translateY(0px) rotate(-1deg); }}
        50% {{ transform: translateY(-7px) rotate(1deg); }}
      }}
      .float-box {{
        animation: sway 4.4s ease-in-out infinite;
        width: 100%;
        max-width: 410px;
      }}
      .coupon-3d {{
        width: 100%;
        height: 215px;
        position: relative;
        transform-style: preserve-3d;
        transition: transform 0.6s cubic-bezier(0.22, 1, 0.36, 1);
        cursor: pointer;
      }}
      .coupon-3d.flipped {{
        transform: rotateY(180deg) !important;
      }}
      .side {{
        position: absolute;
        inset: 0;
        border-radius: 14px;
        backface-visibility: hidden;
        display: flex;
        border: 1.5px solid #D4AF6A;
        box-shadow: 0 20px 38px rgba(0, 0, 0, 0.55);
        overflow: hidden;
      }}
      /* Lekukan setengah lingkaran (Notch) khas kupon di sisi kiri & kanan */
      .side::before, .side::after {{
        content: "";
        position: absolute;
        width: 24px;
        height: 24px;
        background: #110B0D; /* Samakan dengan warna background app */
        border: 1.5px solid #D4AF6A;
        border-radius: 50%;
        top: 50%;
        transform: translateY(-50%);
        z-index: 4;
      }}
      .side::before {{ left: -13px; }}
      .side::after {{ right: -13px; }}

      .front {{
        background: linear-gradient(135deg, #6E182D 0%, #2C0B13 62%, #4A1120 100%);
      }}
      .back {{
        background: linear-gradient(135deg, #240D13 0%, #14080B 100%);
        transform: rotateY(180deg);
        flex-direction: column;
        justify-content: space-between;
        padding: 20px 28px;
      }}
      .shine {{
        position: absolute;
        inset: 0;
        pointer-events: none;
        opacity: 0;
        transition: opacity 0.2s ease;
        z-index: 3;
      }}

      /* Bagian utama kupon (kiri) */
      .c-main {{
        flex: 1;
        padding: 18px 16px 18px 26px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        border-right: 2px dashed rgba(212, 175, 106, 0.55);
        position: relative;
      }}
      /* Bagian sobekan kupon / Stub (kanan) */
      .c-stub {{
        width: 112px;
        padding: 16px 22px 16px 12px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: space-between;
        background: rgba(17, 11, 13, 0.32);
      }}

      .badge {{
        display: inline-block;
        width: fit-content;
        font-family: 'JetBrains Mono', monospace;
        font-size: 9.5px;
        font-weight: 600;
        color: #F6E2B3;
        background: rgba(17, 11, 13, 0.65);
        border: 1px solid rgba(212, 175, 106, 0.65);
        padding: 2px 8px;
        border-radius: 999px;
      }}
      .c-name {{
        font-size: 16px;
        font-weight: 700;
        color: #F6E2B3;
        line-height: 1.25;
        margin-top: 6px;
      }}
      .c-sub {{
        font-size: 10.5px;
        color: #DFC7CD;
        margin-top: 2px;
      }}
      .stats {{
        display: flex;
        justify-content: space-between;
        border-top: 1px solid rgba(247, 242, 243, 0.16);
        padding-top: 9px;
      }}
      .cap {{
        font-size: 8.5px;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #DFC7CD;
      }}
      .num {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 12.5px;
        font-weight: 700;
        color: #FFFFFF;
      }}

      /* Barcode CSS sederhana */
      .barcode {{
        height: 46px;
        width: 100%;
        background: repeating-linear-gradient(
          90deg,
          #F6E2B3 0px, #F6E2B3 2px,
          transparent 2px, transparent 4px,
          #F6E2B3 4px, #F6E2B3 5px,
          transparent 5px, transparent 8px,
          #F6E2B3 8px, #F6E2B3 11px,
          transparent 11px, transparent 13px
        );
        border-radius: 2px;
        opacity: 0.9;
      }}
      .stub-code {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 700;
        color: #F6E2B3;
        letter-spacing: 0.06em;
      }}
      .stub-rate {{
        text-align: center;
      }}
      .stub-rate .big {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 19px;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1;
      }}

      .hint {{
        margin-top: 11px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
        color: #C7B4B9;
        text-align: center;
      }}
    </style>
    </head>
    <body>
      <div class="float-box" id="box">
        <div class="coupon-3d" id="card" onclick="flip()">
          <!-- SISI DEPAN: KUPON -->
          <div class="side front">
            <div class="shine" id="shine"></div>
            <div class="c-main">
              <div>
                <span class="badge" id="bTag">SEGMEN UTAMA KUPON</span>
                <div class="c-name" id="bName">Nilai Tinggi &amp; Aktif</div>
                <div class="c-sub">Porsi Portofolio: <strong id="bShareMain" style="color:#F6E2B3;">52.2%</strong></div>
              </div>
              <div class="stats">
                <div><div class="cap">MEDIAN BELANJA</div><div class="num" style="color:#F6E2B3;" id="bMon">$0.00</div></div>
                <div style="text-align:right;"><div class="cap">RATA KUPON</div><div class="num" id="bCoup">$0.00</div></div>
              </div>
            </div>
            <div class="c-stub">
              <div class="stub-rate">
                <div class="cap">PENUKAR</div>
                <div class="big" id="bRed">0.0%</div>
              </div>
              <div class="barcode"></div>
              <div class="stub-code" id="bCode">CPN-20</div>
            </div>
          </div>

          <!-- SISI BELAKANG: DETAIL STRATEGI -->
          <div class="side back">
            <div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px dashed #6E2536; padding-bottom:8px;">
              <span class="badge" id="bCodeBack">CPN-20</span>
              <span style="font-family:'JetBrains Mono', monospace; font-size:11px; color:#F6E2B3;">PORSI: <strong id="bShare">52.2%</strong></span>
            </div>
            <div>
              <div class="cap" style="color:#D4AF6A; margin-bottom:4px;">REKOMENDASI STRATEGI KUPON</div>
              <div style="font-size:14px; font-weight:700; color:#FFFFFF; line-height:1.35;" id="bPlan">Kupon Bernilai Tinggi &amp; Kategori Segar</div>
            </div>
            <div style="font-size:10.5px; color:#C7B4B9; display:flex; justify-content:space-between;">
              <span id="bPan">&bull;&bull;&bull;&bull; 7010</span>
              <span>Klik untuk balik &#8644;</span>
            </div>
          </div>
        </div>
      </div>
      <div class="hint">KLIK KUPON UNTUK BALIK &middot; Arahkan kursor untuk efek 3D</div>
    <script>
      const items = {json.dumps(card_items)};
      let cur = 0;
      let flipped = false;
      const card = document.getElementById('card');
      const box = document.getElementById('box');
      const shine = document.getElementById('shine');

      function draw() {{
        const it = items[cur];
        document.getElementById('bTag').textContent = it.badge;
        document.getElementById('bName').textContent = it.name;
        document.getElementById('bMon').textContent = it.med_mon;
        document.getElementById('bCoup').textContent = it.avg_coup;
        document.getElementById('bRed').textContent = it.red_pct;
        document.getElementById('bShare').textContent = it.share;
        document.getElementById('bShareMain').textContent = it.share;
        document.getElementById('bCode').textContent = it.code;
        document.getElementById('bCodeBack').textContent = it.code;
        document.getElementById('bPlan').textContent = it.plan;
        document.getElementById('bPan').textContent = it.pan;
      }}

      function flip() {{
        flipped = !flipped;
        card.classList.toggle('flipped', flipped);
      }}

      window.addEventListener('message', (ev) => {{
        if (ev.data && ev.data.type === 'NEXT_SEG') {{
          cur = (cur + 1) % items.length;
          draw();
        }} else if (ev.data && ev.data.type === 'FLIP_SEG') {{
          flip();
        }}
      }});

      box.addEventListener('mousemove', (e) => {{
        if (flipped) return;
        const r = box.getBoundingClientRect();
        const nx = (e.clientX - r.left) / r.width - 0.5;
        const ny = (e.clientY - r.top) / r.height - 0.5;
        card.style.transform = `rotateX(${{(-ny * 16).toFixed(1)}}deg) rotateY(${{(nx * 20).toFixed(1)}}deg)`;
        shine.style.opacity = 1;
        shine.style.background = `radial-gradient(circle at ${{(nx + 0.5)*100}}% ${{(ny + 0.5)*100}}%, rgba(246, 226, 179, 0.22), transparent 60%)`;
      }});

      box.addEventListener('mouseleave', () => {{
        if (!flipped) card.style.transform = 'rotateX(0deg) rotateY(0deg)';
        shine.style.opacity = 0;
      }});

      draw();
    </script>
    </body>
    </html>
    """
    components.html(card_html, height=270, scrolling=False)

    b_col1, b_col2 = st.columns(2)
    with b_col1:
        if st.button("Ganti Persona Kartu", use_container_width=True):
            components.html(
                "<script>window.parent.postMessage({type: 'NEXT_SEG'}, '*');</script>",
                height=0,
            )
    with b_col2:
        if st.button("Balik Sisi Kartu", use_container_width=True):
            components.html(
                "<script>window.parent.postMessage({type: 'FLIP_SEG'}, '*');</script>",
                height=0,
            )

with hero_right:
    st.markdown(
        f"""
        <div class="maroon-panel">
            <div class="eyebrow">FINAL PROJECT ADS 2026 &middot; MAROON &amp; GOLD EDITION</div>
            <h2 style="margin:0 0 8px 0; font-size:26px; line-height:1.2; color:#F7F2F3;">
                Segmentasi Rumah Tangga &amp; <span style="color:#D4AF6A;">Strategi Kupon Ritel</span>
            </h2>
            <p style="margin:0 0 14px 0; font-size:13px; color:#D2C2C6; line-height:1.6;">
                Analisis perilaku belanja <strong>{len(df_seg):,} rumah tangga</strong> dan <strong>{len(tx_raw):,} baris transaksi bersih</strong>
                menggunakan transformasi <code>log1p</code>, <code>StandardScaler</code>, <code>PCA</code>, dan <code>K-Means</code>
                untuk memetakan respons serta target kupon per segmen.
            </p>
            <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:10px; padding-top:12px; border-top:1px solid #4A1E29;">
                <div>
                    <div class="eyebrow" style="margin-bottom:2px;">KATALOG KUPON</div>
                    <div class="mono" style="font-size:16px; font-weight:600; color:#F6E2B3;">{n_coupons_total:,} UPC</div>
                </div>
                <div>
                    <div class="eyebrow" style="margin-bottom:2px;">KAMPANYE AKTIF</div>
                    <div class="mono" style="font-size:16px; font-weight:600; color:#F7F2F3;">{n_camps_total} Kampanye</div>
                </div>
                <div>
                    <div class="eyebrow" style="margin-bottom:2px;">SUMBER DATA</div>
                    <div class="mono" style="font-size:12px; font-weight:600; color:#D4AF6A; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{src_name}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 4. FILTER SEGMEN & MODE HALAMAN
# ==============================================================================
f_col1, f_col2, f_col3 = st.columns([1.8, 1.3, 1.4])
with f_col1:
    mode_view = st.radio(
        "Mode Tampilan",
        ["Ringkasan, Klaster & Kupon", "Direktori RT & Simulasi Kupon"],
        horizontal=True,
        label_visibility="collapsed",
    )
with f_col2:
    st.markdown('<div class="eyebrow" style="padding-top:8px; margin-bottom:0; text-align:right;">FILTER SEGMEN AKTIF:</div>', unsafe_allow_html=True)
with f_col3:
    chosen_seg = st.selectbox(
        "Pilih Segmen",
        seg_choices,
        index=seg_choices.index(st.session_state.sel_seg),
        label_visibility="collapsed",
    )
    st.session_state.sel_seg = chosen_seg

if chosen_seg != ALL_OPT:
    df_sub = df_seg[df_seg["Seg_Name"] == chosen_seg].copy()
    c_id_act = int(df_sub["Cluster"].iloc[0])
    p_act = persona_map[c_id_act]
    b_cls = "callout-banner alert-tone" if p_act["key"] == "discount_hunter" else "callout-banner"
    st.markdown(
        f'<div class="{b_cls}">'
        f'<div class="eyebrow">{p_act["badge"]} &middot; {p_act["coupon_plan"]}</div>'
        f'<div style="font-size:15px; font-weight:700; margin-bottom:4px;">{p_act["name"]} '
        f'<span class="mono" style="font-size:13px; color:#D4AF6A;">({len(df_sub):,} RT &middot; {len(df_sub)/len(df_seg)*100:.1f}%)</span></div>'
        f'<div style="font-size:13px; color:#E3D4D8; line-height:1.55;">{p_act["desc"]}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
else:
    df_sub = df_seg.copy()

# ==============================================================================
# 5. MODE A: RINGKASAN, KLASTER & KUPON
# ==============================================================================
if mode_view == "Ringkasan, Klaster & Kupon":
    red_rate = float(df_sub["is_redeemer"].mean() * 100.0)
    tot_sales = float(df_sub["monetary"].sum())
    avg_cdisc = float(df_sub["total_coupon_disc"].mean())
    avg_priv = float(df_sub["private_brand_share"].mean() * 100.0)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f'<div class="gold-accent-card">'
            f'<div class="eyebrow">TINGKAT PENUKAR KUPON</div>'
            f'<div class="metric-big">{red_rate:.1f}<span style="font-size:15px; color:#D4AF6A;">%</span></div>'
            f'<div class="bar-track"><div class="bar-fill-gold" style="width:{min(red_rate, 100):.1f}%;"></div></div>'
            f'<div class="metric-sub"><span class="mono">{int(df_sub["is_redeemer"].sum()):,}</span> dari <span class="mono">{len(df_sub):,}</span> RT menukar kupon</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="gold-accent-card">'
            f'<div class="eyebrow">TOTAL OMZET BERSIH</div>'
            f'<div class="metric-big">{fmt_usd(tot_sales, gold=True)}</div>'
            f'<div class="metric-sub">Median per RT: {fmt_usd(df_sub["monetary"].median())}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="gold-accent-card">'
            f'<div class="eyebrow">RATA-RATA DISKON KUPON</div>'
            f'<div class="metric-big">{fmt_usd(avg_cdisc)}</div>'
            f'<div class="metric-sub">Total diskon kupon: {fmt_usd(df_sub["total_coupon_disc"].sum(), gold=True)}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f'<div class="gold-accent-card">'
            f'<div class="eyebrow">PANGSA PRIVATE LABEL</div>'
            f'<div class="metric-big">{avg_priv:.1f}<span style="font-size:15px; color:#D4AF6A;">%</span></div>'
            f'<div class="metric-sub">Rasio diskon rata-rata: <span class="mono" style="color:#F6E2B3;">{df_sub["discount_ratio"].mean()*100:.1f}%</span></div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    # Baris Visualisasi 1: Peta Klaster (PC1 vs PC2) + Komposisi Diskon & Kupon
    v1_l, v1_r = st.columns([1.35, 1])

    with v1_l:
        st.markdown('<div class="eyebrow" style="margin-bottom:6px;">PROYEKSI KLASTER RUMAH TANGGA (PCA 2D)</div>', unsafe_allow_html=True)
        pc1_p = pca_meta["var_ratio"][0] * 100.0
        pc2_p = pca_meta["var_ratio"][1] * 100.0
        fig_pca = go.Figure()
        for cid in ordered_clusters:
            sub_c = df_seg[df_seg["Cluster"] == cid]
            plot_c = sub_c.sample(min(len(sub_c), 450), random_state=42)
            skey = persona_map[cid]["key"]
            fig_pca.add_trace(
                go.Scatter(
                    x=plot_c["PC1"],
                    y=plot_c["PC2"],
                    mode="markers",
                    name=SHORT_LABELS[skey],
                    marker=dict(size=5.5, color=PALETTE[skey], opacity=0.85),
                    customdata=plot_c[["household_id", "monetary", "total_coupon_disc"]],
                    hovertemplate=(
                        "<b>RT #%{customdata[0]}</b><br>"
                        "PC1: %{x:.2f} | PC2: %{y:.2f}<br>"
                        "Monetary: $%{customdata[1]:,.2f}<br>"
                        "Diskon Kupon: $%{customdata[2]:,.2f}<extra></extra>"
                    ),
                )
            )
        fig_pca.update_layout(
            paper_bgcolor="#1A1114",
            plot_bgcolor="#1A1114",
            height=330,
            margin=dict(l=14, r=14, t=18, b=14),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color="#E3D4D8", size=11)),
            xaxis=dict(title=f"PC1 ({pc1_p:.1f}% Varians)", gridcolor="#2E161D", tickfont=dict(color="#C7B4B9", size=10, family="JetBrains Mono")),
            yaxis=dict(title=f"PC2 ({pc2_p:.1f}% Varians)", gridcolor="#2E161D", tickfont=dict(color="#C7B4B9", size=10, family="JetBrains Mono")),
            hoverlabel=dict(bgcolor="#241016", bordercolor="#D4AF6A", font=dict(color="#F7F2F3", family="JetBrains Mono", size=11)),
        )
        st.plotly_chart(fig_pca, use_container_width=True, config={"displayModeBar": False})

    with v1_r:
        st.markdown('<div class="eyebrow" style="margin-bottom:6px;">PERFORMA KAMPANYE &amp; PENUKARAN KUPON</div>', unsafe_allow_html=True)
        camp_df = pd.DataFrame(
            {
                "Kampanye": ["Camp A", "Camp B", "Camp C"],
                "Rata_Eksposur": [
                    float(df_sub["camp_A_count"].mean()),
                    float(df_sub["camp_B_count"].mean()),
                    float(df_sub["camp_C_count"].mean()),
                ],
            }
        )
        fig_camp = go.Figure(
            go.Bar(
                x=camp_df["Kampanye"],
                y=camp_df["Rata_Eksposur"],
                marker=dict(color=["#D4AF6A", "#9E2A45", "#E88D72"]),
                hovertemplate="<b>%{x}</b><br>Rata-rata Kampanye/RT: %{y:.2f}<extra></extra>",
            )
        )
        fig_camp.update_layout(
            paper_bgcolor="#1A1114",
            plot_bgcolor="#1A1114",
            height=215,
            margin=dict(l=14, r=14, t=14, b=12),
            xaxis=dict(showgrid=False, tickfont=dict(color="#E3D4D8", size=11, family="JetBrains Mono")),
            yaxis=dict(title="Rata-rata / RT", gridcolor="#2E161D", tickfont=dict(color="#C7B4B9", size=10, family="JetBrains Mono")),
            hoverlabel=dict(bgcolor="#241016", bordercolor="#D4AF6A", font=dict(color="#F7F2F3", family="JetBrains Mono", size=11)),
        )
        st.plotly_chart(fig_camp, use_container_width=True, config={"displayModeBar": False})

        r_disc = float(df_sub["total_retail_disc"].mean())
        c_disc = float(df_sub["total_coupon_disc"].mean())
        m_disc = float(df_sub["total_coupon_match_disc"].mean())
        st.markdown(
            f"""
            <div class="maroon-panel" style="padding:12px 15px; margin-top:8px;">
                <div class="eyebrow" style="margin-bottom:6px;">RATA-RATA POTONGAN DISKON / RT</div>
                <div style="display:flex; justify-content:space-between; font-size:12px; margin-bottom:4px;">
                    <span>Retail Disc</span><span class="mono">{fmt_usd(r_disc)}</span>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:12px; margin-bottom:4px;">
                    <span>Coupon Disc</span><span class="mono">{fmt_usd(c_disc, gold=True)}</span>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:12px;">
                    <span>Coupon Match</span><span class="mono">{fmt_usd(m_disc)}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    # Baris Visualisasi 2: Kategori Kupon Teratas + Evaluasi K-Means & Varians PCA
    v2_l, v2_r = st.columns([1, 1.35])

    with v2_l:
        st.markdown('<div class="eyebrow" style="margin-bottom:6px;">KATEGORI PRODUK DENGAN DISKON KUPON</div>', unsafe_allow_html=True)
        if not tx_raw.empty and "product_category" in tx_raw.columns and "coupon_disc" in tx_raw.columns:
            c_tx = tx_raw[tx_raw["coupon_disc"] > 0].dropna(subset=["product_category"])
            top_c = c_tx["product_category"].value_counts().head(7).iloc[::-1]
            y_c = top_c.index.tolist()
            x_c = top_c.values.tolist()
        else:
            y_c = ["BATH TISSUES", "FRZN MEAT/MEAT DINNERS", "YOGURT", "REFRGRATD DOUGH PRODUCTS", "COLD CEREAL", "FROZEN PIZZA", "SOFT DRINKS"]
            x_c = [27, 27, 28, 31, 33, 34, 42]

        fig_cat = go.Figure(
            go.Bar(
                x=x_c,
                y=y_c,
                orientation="h",
                marker=dict(color="#9E2A45", line=dict(color="#D4AF6A", width=0.6)),
                hovertemplate="<b>%{y}</b><br>Transaksi Ber-Kupon: %{x}<extra></extra>",
            )
        )
        fig_cat.update_layout(
            paper_bgcolor="#1A1114",
            plot_bgcolor="#1A1114",
            height=320,
            margin=dict(l=12, r=14, t=14, b=14),
            xaxis=dict(title="Jumlah Baris Transaksi", gridcolor="#2E161D", tickfont=dict(color="#C7B4B9", size=10, family="JetBrains Mono")),
            yaxis=dict(tickfont=dict(color="#F7F2F3", size=10, family="JetBrains Mono")),
            hoverlabel=dict(bgcolor="#241016", bordercolor="#D4AF6A", font=dict(color="#F7F2F3", family="JetBrains Mono", size=11)),
        )
        st.plotly_chart(fig_cat, use_container_width=True, config={"displayModeBar": False})

    with v2_r:
        st.markdown('<div class="eyebrow" style="margin-bottom:6px;">EVALUASI KLASTER (ELBOW &amp; SILHOUETTE K=2..7)</div>', unsafe_allow_html=True)
        fig_ev = make_subplots(specs=[[{"secondary_y": True}]])
        fig_ev.add_trace(
            go.Scatter(
                x=pca_meta["k_vals"],
                y=pca_meta["inertias"],
                name="Inertia",
                mode="lines+markers",
                line=dict(color="#D4AF6A", width=2.5),
                marker=dict(size=6, color="#D4AF6A"),
            ),
            secondary_y=False,
        )
        fig_ev.add_trace(
            go.Scatter(
                x=pca_meta["k_vals"],
                y=pca_meta["sils"],
                name="Silhouette",
                mode="lines+markers",
                line=dict(color="#E88D72", width=2, dash="dot"),
                marker=dict(size=5, color="#E88D72"),
            ),
            secondary_y=True,
        )
        fig_ev.add_vline(x=4, line_dash="dash", line_width=1.4, line_color="#F6E2B3")
        fig_ev.update_layout(
            paper_bgcolor="#1A1114",
            plot_bgcolor="#1A1114",
            height=320,
            margin=dict(l=14, r=14, t=34, b=14),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color="#E3D4D8", size=10.5)),
            xaxis=dict(title="Jumlah Klaster (K)", dtick=1, showgrid=False, tickfont=dict(color="#C7B4B9", size=10, family="JetBrains Mono")),
            yaxis=dict(title="Inertia", gridcolor="#2E161D", tickfont=dict(color="#C7B4B9", size=9.5, family="JetBrains Mono")),
            yaxis2=dict(title="Silhouette", showgrid=False, tickfont=dict(color="#E88D72", size=9.5, family="JetBrains Mono")),
            hoverlabel=dict(bgcolor="#241016", bordercolor="#D4AF6A", font=dict(color="#F7F2F3", family="JetBrains Mono", size=11)),
        )
        st.plotly_chart(fig_ev, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    # Tabel Ringkasan 4 Segmen & Kupon
    st.markdown('<div class="eyebrow" style="margin-bottom:6px;">MATRIKS PERFORMA &amp; REKOMENDASI KUPON PER SEGMEN</div>', unsafe_allow_html=True)
    t_body = ""
    for cid in ordered_clusters:
        s_df = df_seg[df_seg["Cluster"] == cid]
        p = persona_map[cid]
        pill = (
            f'<span class="pill-gold">{p["name"]}</span>'
            if p["key"] == "high_value"
            else (f'<span class="pill-rose">{p["name"]}</span>' if p["key"] == "discount_hunter" else f'<span class="pill-muted">{p["name"]}</span>')
        )
        t_body += (
            f"<tr>"
            f"<td>{pill}</td>"
            f'<td style="color:#D2C2C6; font-size:12px;">{p["coupon_plan"]}</td>'
            f'<td class="num">{len(s_df):,}</td>'
            f'<td class="num">{fmt_usd(s_df["monetary"].median(), gold=True)}</td>'
            f'<td class="num">{s_df["discount_ratio"].mean()*100:.1f}%</td>'
            f'<td class="num">{fmt_usd(s_df["total_coupon_disc"].mean())}</td>'
            f'<td class="num">{s_df["is_redeemer"].mean()*100:.1f}%</td>'
            f"</tr>"
        )
    st.markdown(
        f'<div class="tbl-wrap"><table class="m-table"><thead><tr>'
        f"<th>Segmen</th><th>Rekomendasi Kupon</th><th class=\"num\">Jumlah RT</th>"
        f"<th class=\"num\">Median Belanja</th><th class=\"num\">Rasio Diskon</th>"
        f"<th class=\"num\">Rata Kupon</th><th class=\"num\">Penukar</th>"
        f"</tr></thead><tbody>{t_body}</tbody></table></div>",
        unsafe_allow_html=True,
    )

# ==============================================================================
# 6. MODE B: DIREKTORI RT & SIMULASI KUPON
# ==============================================================================
else:
    c_s1, c_s2, c_s3 = st.columns([2, 1.2, 1])
    with c_s1:
        q_id = st.text_input("Cari ID Rumah Tangga", placeholder="Masukkan household_id (mis. 1001)...", label_visibility="collapsed")
    with c_s2:
        flt_opt = st.selectbox(
            "Filter Perilaku",
            ["Semua RT", "Penukar Kupon (is_redeemer=1)", "Penerima Kampanye Belum Tukar", "Rasio Diskon > 20%"],
            label_visibility="collapsed",
        )
    with c_s3:
        exp_cols = [
            "household_id",
            "Seg_Name",
            "Coupon_Plan",
            "frequency",
            "recency",
            "monetary",
            "discount_ratio",
            "total_coupon_disc",
            "is_redeemer",
        ]
        st.download_button(
            label=f"Ekspor CSV ({len(df_sub):,})",
            data=df_sub[exp_cols].to_csv(index=False).encode("utf-8"),
            file_name="direktori_rt_kupon_maroon.csv",
            mime="text/csv",
            use_container_width=True,
        )

    tbl_df = df_sub.copy()
    if q_id.strip():
        tbl_df = tbl_df[tbl_df["household_id"].astype(str).str.contains(q_id.strip(), case=False, na=False)]
    if flt_opt == "Penukar Kupon (is_redeemer=1)":
        tbl_df = tbl_df[tbl_df["is_redeemer"] == 1]
    elif flt_opt == "Penerima Kampanye Belum Tukar":
        tbl_df = tbl_df[(tbl_df["received_campaign"] == 1) & (tbl_df["is_redeemer"] == 0)]
    elif flt_opt == "Rasio Diskon > 20%":
        tbl_df = tbl_df[tbl_df["discount_ratio"] > 0.20]

    rows_html = ""
    for _, r in tbl_df.head(18).iterrows():
        s_pill = (
            f'<span class="pill-gold">{r["Seg_Name"]}</span>'
            if r["Seg_Key"] == "high_value"
            else (f'<span class="pill-rose">{r["Seg_Name"]}</span>' if r["Seg_Key"] == "discount_hunter" else f'<span class="pill-muted">{r["Seg_Name"]}</span>')
        )
        rows_html += (
            f"<tr>"
            f'<td class="mono">RT #{int(r["household_id"])}</td>'
            f"<td>{s_pill}</td>"
            f'<td style="color:#D2C2C6; font-size:12px;">{r["Coupon_Plan"]}</td>'
            f'<td class="num">{int(r["frequency"])}x</td>'
            f'<td class="num">{int(r["recency"])} hr</td>'
            f'<td class="num">{r["discount_ratio"]*100:.1f}%</td>'
            f'<td class="num">{fmt_usd(r["total_coupon_disc"])}</td>'
            f'<td class="num">{fmt_usd(r["monetary"], gold=True)}</td>'
            f"</tr>"
        )
    if not rows_html:
        rows_html = '<tr><td colspan="8" style="text-align:center; color:#C7B4B9; padding:22px;">Tidak ada data yang cocok dengan filter.</td></tr>'

    st.markdown(
        f'<div class="tbl-wrap"><table class="m-table"><thead><tr>'
        f'<th>ID RT</th><th>Segmen</th><th>Rekomendasi Kupon</th><th class="num">Freq</th>'
        f'<th class="num">Recency</th><th class="num">Diskon %</th><th class="num">Diskon Kupon</th><th class="num">Monetary</th>'
        f"</tr></thead><tbody>{rows_html}</tbody></table></div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="eyebrow" style="margin-bottom:8px;">SIMULATOR KLASIFIKASI SEGMEN &amp; ESTIMASI KUPON RUMAH TANGGA</div>', unsafe_allow_html=True)

    wib_now = lambda: datetime.now(timezone(timedelta(hours=7))).strftime("%H:%M:%S WIB")
    if "maroon_sim" not in st.session_state:
        st.session_state.maroon_sim = {
            "label": "RT Profil Baru",
            "hh_id": "2502",
            "freq": 22,
            "rec": 10,
            "mon": 110.0,
            "disc": 15.0,
            "priv": 28.0,
            "camps": 3,
            "ts": wib_now(),
        }

    sim_l, sim_r = st.columns([1.3, 1])
    with sim_l:
        with st.form("sim_maroon_form", clear_on_submit=False):
            c_a, c_b = st.columns([1.3, 1])
            with c_a:
                in_lbl = st.text_input("Nama / Label RT", value=st.session_state.maroon_sim["label"])
            with c_b:
                in_hid = st.text_input("ID RT", value=st.session_state.maroon_sim["hh_id"])
            g1, g2, g3 = st.columns(3)
            with g1:
                in_freq = st.number_input("Frekuensi", min_value=1, max_value=200, value=int(st.session_state.maroon_sim["freq"]), step=1)
                in_rec = st.number_input("Recency (hari)", min_value=0, max_value=400, value=int(st.session_state.maroon_sim["rec"]), step=1)
            with g2:
                in_mon = st.number_input("Monetary ($)", min_value=0.0, max_value=5000.0, value=float(st.session_state.maroon_sim["mon"]), step=5.0)
                in_disc = st.slider("Rasio Diskon (%)", min_value=0.0, max_value=80.0, value=float(st.session_state.maroon_sim["disc"]), step=0.5)
            with g3:
                in_priv = st.slider("Private Brand (%)", min_value=0.0, max_value=100.0, value=float(st.session_state.maroon_sim["priv"]), step=1.0)
                in_camps = st.number_input("Jumlah Kampanye", min_value=0, max_value=25, value=int(st.session_state.maroon_sim["camps"]), step=1)

            if st.form_submit_button("Hitung Segmen & Peluang Kupon", use_container_width=True):
                st.session_state.maroon_sim = {
                    "label": in_lbl.strip() or "RT Profil Baru",
                    "hh_id": in_hid.strip() or "2502",
                    "freq": int(in_freq),
                    "rec": int(in_rec),
                    "mon": float(in_mon),
                    "disc": float(in_disc),
                    "priv": float(in_priv),
                    "camps": int(in_camps),
                    "ts": wib_now(),
                }

    sd = st.session_state.maroon_sim
    x_sim = pd.DataFrame(
        [
            {
                "recency": float(sd["rec"]),
                "frequency": float(sd["freq"]),
                "monetary": float(sd["mon"]),
                "discount_ratio": float(sd["disc"]) / 100.0,
                "private_brand_share": float(sd["priv"]) / 100.0,
            }
        ]
    )
    for c in skewed_cols:
        x_sim[c] = np.log1p(x_sim[c].clip(lower=0.0))
    pred_cid = int(km_model.predict(scaler.transform(x_sim))[0])
    p_res = persona_map[pred_cid]
    est_coup = float(sd["mon"]) * (float(sd["disc"]) / 100.0) * min(0.14 + 0.03 * int(sd["camps"]), 0.40)

    with sim_r:
        r_cls = "callout-banner alert-tone" if p_res["key"] == "discount_hunter" else "callout-banner"
        st.markdown(
            f'<div class="{r_cls}" style="height:100%; margin-bottom:0;">'
            f'<div class="eyebrow">{p_res["badge"]}</div>'
            f'<div style="font-size:13px; color:#E3D4D8;">{sd["label"]} <span class="mono" style="color:#D4AF6A;">(RT #{sd["hh_id"]})</span></div>'
            f'<div style="font-size:19px; font-weight:700; color:#F7F2F3; margin:4px 0;">{p_res["name"]}</div>'
            f'<div style="font-size:13px; font-weight:600; color:#F6E2B3; margin-bottom:8px;">{p_res["coupon_plan"]}</div>'
            f'<div style="font-size:12.5px; color:#D2C2C6; line-height:1.55; margin-bottom:14px;">{p_res["desc"]}</div>'
            f'<div style="border-top:1px solid #4A1E29; padding-top:10px; font-size:12px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px;">'
            f'<span>Estimasi Kupon: {fmt_usd(est_coup, gold=True)}</span>'
            f'<span>Monetary: {fmt_usd(sd["mon"])}</span>'
            f'<span class="mono" style="color:#C7B4B9;">{sd["ts"]}</span>'
            f"</div></div>",
            unsafe_allow_html=True,
        )
