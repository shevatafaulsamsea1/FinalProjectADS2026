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

# ==============================================================================
# 1. KONFIGURASI HALAMAN & SISTEM TIPOGRAFI (OBSIDIAN & BRUSHED GOLD)
# ==============================================================================
st.set_page_config(
    page_title="Intelijen Belanja Rumah Tangga & Efektivitas Kupon",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --primary-color: #C9A24D !important;
}

html {
    scroll-behavior: smooth;
}

html, body, [class*="css"], .stApp {
    background-color: #0C0B09 !important;
    color: #F5F2EB !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
    max-width: 1360px !important;
}

.mono-num {
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums !important;
}

.curr-sym {
    font-size: 0.78em;
    font-weight: 500;
    color: #9E978B;
    margin-right: 2px;
}
.curr-dec {
    font-size: 0.80em;
    font-weight: 500;
    color: #9E978B;
}
.gold-text {
    color: #C9A24D;
}

.obsidian-card {
    background-color: #141310;
    border: 1px solid #26231D;
    border-radius: 8px;
    padding: 18px 20px;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.obsidian-card:hover {
    border-color: #4A3E24;
    transform: translateY(-2px);
}

.advisory-box {
    background-color: #141310;
    border: 1px solid #4A3E24;
    border-left: 3px solid #C9A24D;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 16px;
}
.advisory-box.risk-mode {
    border-color: #5C3A28;
    border-left: 3px solid #E07A5F;
}
.advisory-tag {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #C9A24D;
    margin-bottom: 4px;
}
.advisory-box.risk-mode .advisory-tag {
    color: #E07A5F;
}
.advisory-title {
    font-size: 15px;
    font-weight: 600;
    color: #F5F2EB;
    margin-bottom: 6px;
}
.advisory-desc {
    font-size: 13px;
    color: #9E978B;
    line-height: 1.55;
}

.kpi-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8C8578;
    margin-bottom: 8px;
}
.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 28px;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: #F5F2EB;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 12px;
    color: #9E978B;
    margin-top: 8px;
}
.progress-track {
    width: 100%;
    height: 4px;
    background-color: #2A2418;
    border-radius: 2px;
    overflow: hidden;
    margin-top: 12px;
}
.progress-fill {
    height: 100%;
    background-color: #C9A24D;
}

.section-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
}
.section-title {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8C8578;
}
.section-meta {
    font-size: 12px;
    color: #9E978B;
}

.mercury-row {
    margin-bottom: 14px;
}
.mercury-row:last-child {
    margin-bottom: 0;
}
.mercury-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 13px;
    margin-bottom: 6px;
}
.mercury-name {
    color: #F5F2EB;
}
.mercury-val {
    font-family: 'JetBrains Mono', monospace;
    color: #F5F2EB;
    font-weight: 500;
}
.mercury-pct {
    font-family: 'JetBrains Mono', monospace;
    color: #9E978B;
    font-size: 11.5px;
    margin-left: 6px;
}
.mercury-track {
    width: 100%;
    height: 6px;
    background-color: #2A2418;
    border-radius: 2px;
    overflow: hidden;
}
.mercury-fill {
    height: 100%;
    background-color: #C9A24D;
}

.table-wrapper {
    background-color: #141310;
    border: 1px solid #26231D;
    border-radius: 8px;
    overflow-x: auto;
}
table.obsidian-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}
table.obsidian-table thead th {
    text-align: left;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8C8578;
    padding: 12px 16px;
    border-bottom: 1px solid #26231D;
    background-color: #141310;
}
table.obsidian-table thead th.num,
table.obsidian-table tbody td.num {
    text-align: right;
}
table.obsidian-table tbody td.num {
    font-family: 'JetBrains Mono', monospace;
}
table.obsidian-table tbody tr {
    border-bottom: 1px solid #1F1D18;
}
table.obsidian-table tbody tr:last-child {
    border-bottom: none;
}
table.obsidian-table tbody td {
    padding: 11px 16px;
    color: #F5F2EB;
}

.badge-gold {
    display: inline-block;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
    color: #C9A24D;
    background-color: #1C1912;
    border: 1px solid #4A3E24;
    border-radius: 4px;
}
.badge-neutral {
    display: inline-block;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 500;
    color: #9E978B;
    background-color: #1A1814;
    border: 1px solid #26231D;
    border-radius: 4px;
}
.badge-risk {
    display: inline-block;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
    color: #E07A5F;
    background-color: #211612;
    border: 1px solid #5C3A28;
    border-radius: 4px;
}

.analysis-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-top: 14px;
}
.analysis-step {
    background-color: #141310;
    border: 1px solid #26231D;
    border-radius: 8px;
    padding: 14px 16px;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.analysis-step:hover {
    border-color: #4A3E24;
    transform: translateY(-2px);
}
.analysis-step-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    font-weight: 600;
    color: #C9A24D;
    margin-bottom: 4px;
}
.analysis-step-title {
    font-size: 13.5px;
    font-weight: 600;
    color: #F5F2EB;
    margin-bottom: 6px;
}
.analysis-step-body {
    font-size: 12px;
    color: #9E978B;
    line-height: 1.5;
}

div[data-testid="stPlotlyChart"] {
    background-color: #141310 !important;
    border: 1px solid #26231D !important;
    border-radius: 8px !important;
    padding: 12px 14px !important;
    overflow: hidden !important;
}
div[data-testid="stForm"] {
    background-color: #141310 !important;
    border: 1px solid #26231D !important;
    border-radius: 8px !important;
    padding: 18px 20px !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #141310 !important;
    border: 1px solid #26231D !important;
    border-radius: 6px !important;
    color: #F5F2EB !important;
    font-size: 13px !important;
}
input {
    color: #F5F2EB !important;
    font-family: 'JetBrains Mono', monospace !important;
}
label[data-testid="stWidgetLabel"] p {
    font-size: 12px !important;
    color: #9E978B !important;
}

.stDownloadButton button, .stButton button, div[data-testid="stFormSubmitButton"] button {
    background-color: #1C1912 !important;
    color: #C9A24D !important;
    border: 1px solid #4A3E24 !important;
    border-radius: 6px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}
.stDownloadButton button:hover, .stButton button:hover, div[data-testid="stFormSubmitButton"] button:hover {
    background-color: #2A2418 !important;
    border-color: #C9A24D !important;
}

div[data-testid="stTabs"] > div[data-baseweb="tab-list"] {
    gap: 24px;
    margin-bottom: 14px;
}
button[data-baseweb="tab"] {
    font-size: 11.5px !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    color: #8C8578 !important;
    background-color: transparent !important;
    white-space: nowrap !important;
    padding-bottom: 10px !important;
}
button[data-baseweb="tab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] p {
    color: #C9A24D !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: #C9A24D !important;
    height: 2.5px !important;
}
div[data-baseweb="tab-border"] {
    background-color: #26231D !important;
}
</style>
""",
    unsafe_allow_html=True,
)


def fmt_curr(value, highlight_gold=False):
    formatted = f"{float(value):,.2f}"
    whole, dec = formatted.split(".")
    main_cls = "gold-text" if highlight_gold else ""
    return (
        f'<span class="mono-num">'
        f'<span class="curr-sym">$</span>'
        f'<span class="{main_cls}">{whole}</span>'
        f'<span class="curr-dec">.{dec}</span>'
        f"</span>"
    )


# ==============================================================================
# 2. KAMUS TEKS BAHASA INDONESIA & PALET SEGMEN
# ==============================================================================
T = {
    "main_tab_1": "RINGKASAN & KUPON",
    "main_tab_2": "DIREKTORI & SIMULASI",
    "main_tab_3": "ANALISIS & METODOLOGI",
    "all_segments": "Semua Rumah Tangga (Portofolio)",
    "rec_action_prefix": "STRATEGI KUPON & RETNSI",
    "accounts_label": "Rumah Tangga",
    "of_portfolio": "dari Portofolio",
    "kpi_redeem": "Tingkat Penukar Kupon",
    "redeem_high": "Responsif Terhadap Kupon",
    "redeem_low": "Perlu Kampanye Tertarget",
    "accts": "RT",
    "kpi_mon": "Belanja Bersih Rata-rata",
    "total_rev_sub": "Total Omzet Bersih",
    "kpi_disc": "Diskon Kupon Rata-rata",
    "mean_freq_sub": "Rata-rata Frekuensi",
    "kpi_priv": "Pangsa Private Label",
    "coupon_catalog_sub": "Katalog Kupon Aktif",
    "coupon_catalog_val": "981 Kupon",
    "tab_trend": "TREN BELANJA MINGGUAN",
    "tab_map": "PETA FREKUENSI VS MONETARY",
    "tab_coupon": "PERFORMA KAMPANYE & KUPON",
    "vol_title": "Omzet Mingguan Terpilih",
    "period_total": "Total Omzet Segmen",
    "xaxis_freq": "Frekuensi Kunjungan Belanja",
    "yaxis_mon": "Total Belanja Bersih ($)",
    "spend_breakdown": "Komposisi Diskon & Belanja",
    "mean_per_acct": "Rata-rata / RT",
    "cat_retail_disc": "Diskon Ritel (Retail Disc)",
    "cat_coupon_disc": "Diskon Kupon (Coupon Disc)",
    "cat_match_disc": "Diskon Kupon Match",
    "cat_net_mon": "Belanja Bersih (Monetary)",
    "seg_share": "Proporsi Segmen Rumah Tangga",
    "risk_map_title": "PETA NILAI BELANJA VS RASIO DISKON (CENTROID SEGMEN)",
    "comp_title": "KOMPOSISI SEGMEN RUMAH TANGGA",
    "tab_dir": "DIREKTORI RUMAH TANGGA & EKSPOR",
    "tab_strat": "MATRIKS SEGMEN & KUPON",
    "tab_screen": "SIMULATOR RESPONS KUPON & KLASTER",
    "search_ph": "Cari berdasarkan ID Rumah Tangga (mis. 1001)...",
    "filter_opts": [
        "Semua Status Rumah Tangga",
        "Hanya Penukar Kupon Aktif",
        "Penerima Kampanye Non-Penukar",
        "Rasio Diskon Tinggi (>20%)",
    ],
    "export_btn": "Ekspor CSV Segmen",
    "no_match": "Tidak ada data rumah tangga yang sesuai dengan filter saat ini.",
    "th_id": "ID RT",
    "th_seg": "Segmen Perilaku",
    "th_act": "Rekomendasi Kupon & Aktivasi",
    "th_freq": "Frekuensi",
    "th_rec": "Recency",
    "th_disc": "Rasio Diskon",
    "th_coup": "Diskon Kupon",
    "th_mon": "Belanja Bersih",
    "th_persona": "Persona Rumah Tangga",
    "th_policy": "Kebijakan Kampanye & Kupon",
    "th_accts": "Jumlah RT",
    "th_medmon": "Median Monetary",
    "th_avgmon": "Rata-rata Monetary",
    "th_avgdisc": "Rasio Diskon",
    "th_avgpriv": "Private Brand %",
    "th_redrate": "Tingkat Penukar %",
    "screen_desc": "Masukkan profil perilaku belanja dan eksposur kampanye rumah tangga di bawah ini, lalu klik <strong>Analisis Profil &amp; Peluang Kupon</strong>.",
    "single_title": "FORMULIR PROFIL & SIMULASI KUPON RUMAH TANGGA",
    "in_name": "Label Rumah Tangga / Catatan",
    "in_custid": "ID Rumah Tangga",
    "in_freq": "Frekuensi Transaksi",
    "in_rec": "Recency (Hari Sejak Kunjungan)",
    "in_mon": "Belanja Bersih / Monetary ($)",
    "in_disc": "Rasio Diskon (%)",
    "in_priv": "Pangsa Private Label (%)",
    "in_camp": "Jumlah Kampanye Diterima",
    "btn_analyze": "Analisis Profil & Peluang Kupon",
    "screen_res_tag": "HASIL KLASIFIKASI & KUPON",
    "policy_dec": "Strategi Kupon",
    "sim_coup_est": "Estimasi Diskon Kupon",
    "tot_mon": "Belanja Bersih",
    "assessed_at": "Dievaluasi pukul",
    "batch_title": "Klasifikasi & Segmentasi Massal (Unggah CSV / Excel)",
    "batch_success": "Berhasil memproses klasifikasi untuk",
    "batch_dl": "Unduh Hasil Segmentasi (.csv)",
    "missing_cols": "Kolom wajib berikut tidak ditemukan",
    "eda_sec_title": "RINGKASAN DATA BERSIH, KUPON & REDUNDANSI PCA",
    "eda_tab_dist": "DISTRIBUSI FITUR (EDA)",
    "eda_tab_corr": "KATEGORI PENERIMA KUPON",
    "an_chart_pca": "PROYEKSI RUANG LATEN PCA (PC1 VS PC2)",
    "an_chart_eval": "ELBOW & SILHOUETTE (K=2..7)",
    "an_chart_var": "VARIANS KOMPONEN PCA",
    "an_chart_load": "KONTRIBUSI FITUR DOMINAN (PC1 & PC2)",
    "an_s1_num": "TAHAP 01 · PEMBERSIHAN DATA",
    "an_s1_title": "Audit Transaksi & Deduplikasi Kupon",
    "an_s1_body": "Membersihkan anomali transaksi, mengecualikan FUEL, menghapus duplikat pada tabel kupon, dan menyusun tabel master rumah tangga.",
    "an_s2_num": "TAHAP 02 · TRANSFORMASI & PCA",
    "an_s2_title": "Log1p, StandardScaler & PCA",
    "an_s2_body": "Mentransformasi fitur ber-skewness tinggi dengan log1p, menstandarisasi skala, dan memproyeksikan fitur ke ruang komponen utama PCA.",
    "an_s3_num": "TAHAP 03 · K-MEANS NON-SIRKULAR",
    "an_s3_title": "Klasterisasi Perilaku Murni",
    "an_s3_body": "Membentuk 4 klaster perilaku dari metrik transaksi dan diskon tanpa memasukkan variabel penukaran kupon agar validasi tetap independen.",
    "an_s4_num": "TAHAP 04 · AKTIVASI & KUPON",
    "an_s4_title": "Target Kupon per Segmen & Kategori",
    "an_s4_body": "Mengalokasikan kupon bernilai tinggi dan kategori pemicu pada segmen aktif, promo kategori pada pemburu diskon, dan kupon pembuka pada segmen pasif.",
}

SHORT_LEGEND = {
    "high_value": "Nilai Tinggi",
    "private_loyal": "Private Label",
    "discount_hunter": "Pemburu Diskon",
    "dormant": "Pasif / Dormant",
}

KEY_COLORS = {
    "high_value": "#C9A24D",      # Brushed Gold
    "private_loyal": "#2D6A73",   # Deep Teal
    "discount_hunter": "#E07A5F", # Warm Terracotta
    "dormant": "#6E6557",         # Warm Taupe
}

CLUSTER_FEATURES = [
    "recency",
    "frequency",
    "monetary",
    "discount_ratio",
    "private_brand_share",
]

DATA_CANDIDATES = [
    "Data_Bersih_FP_ADS_2026_Dataset1.xlsx",
    "data_bersih_fp_ads_2026_dataset1.xlsx",
]


def _file_signature():
    for fname in DATA_CANDIDATES:
        if os.path.exists(fname):
            return f"{fname}:{os.path.getmtime(fname)}:{os.path.getsize(fname)}"
    return "fallback_demo"


@st.cache_data(show_spinner=False)
def load_dataset_bundle(_sig: str):
    target = next((f for f in DATA_CANDIDATES if os.path.exists(f)), None)
    if target is not None:
        xls = pd.ExcelFile(target)
        hh = pd.read_excel(xls, "Household_Master_Clean")
        tx = pd.read_excel(xls, "Transactions_Clean") if "Transactions_Clean" in xls.sheet_names else pd.DataFrame()
        coup = pd.read_excel(xls, "Coupons_Clean") if "Coupons_Clean" in xls.sheet_names else pd.DataFrame()
        return hh, tx, coup, f"File: {target}"

    rng = np.random.default_rng(42)
    specs = [
        ("high_value", 1238, 7.0, 27.0, 122.245, 0.1549, 0.2781, 0.3013, 1.64, 0.75),
        ("private_loyal", 327, 45.0, 7.0, 24.450, 0.1398, 0.5653, 0.0336, 0.06, 0.03),
        ("discount_hunter", 286, 42.0, 7.0, 23.345, 0.3013, 0.2481, 0.0559, 0.13, 0.35),
        ("dormant", 521, 50.0, 5.0, 22.610, 0.0874, 0.1426, 0.0192, 0.04, 0.04),
    ]
    parts = []
    hid = 1
    for _, n, m_rec, m_freq, m_mon, m_disc, m_priv, red_p, m_red, m_cdisc in specs:
        rec = np.clip(rng.lognormal(np.log(max(m_rec, 1.0)), 0.65, n), 0, 365).astype(int)
        freq = np.clip(rng.lognormal(np.log(max(m_freq, 1.0)), 0.55, n), 1, 150).astype(int)
        mon = np.round(np.clip(rng.lognormal(np.log(max(m_mon, 1.0)), 0.65, n), 0.5, 1200.0), 2)
        disc = np.clip(rng.beta(2.5, max(2.5 * (1.0 - m_disc) / max(m_disc, 0.02), 1.0), n), 0.0, 0.85)
        priv = np.clip(rng.beta(2.5, max(2.5 * (1.0 - m_priv) / max(m_priv, 0.02), 1.0), n), 0.0, 1.0)
        is_red = (rng.random(n) < red_p).astype(int)
        tot_red = np.where(is_red == 1, rng.poisson(max(m_red * 2.5, 1.0), n), 0)
        c_disc = np.round(mon * disc * 0.04 * (0.5 + rng.random(n)) + (m_cdisc * 0.2 * is_red), 2)
        r_disc = np.round(np.maximum(mon * disc - c_disc, 0.0), 2)
        m_disc_val = np.round(c_disc * 0.22, 2)
        rec_camp = ((is_red == 1) | (rng.random(n) < 0.55)).astype(int)
        ca = np.where(rec_camp == 1, rng.poisson(1.5, n), 0)
        cb = np.where(rec_camp == 1, rng.poisson(1.0, n), 0)
        cc = np.where(rec_camp == 1, rng.poisson(0.25, n), 0)

        parts.append(
            pd.DataFrame(
                {
                    "household_id": np.arange(hid, hid + n),
                    "frequency": freq,
                    "monetary": mon,
                    "total_items": freq * rng.integers(3, 12, n),
                    "total_retail_disc": r_disc,
                    "total_coupon_disc": c_disc,
                    "total_coupon_match_disc": m_disc_val,
                    "total_disc": np.round(r_disc + c_disc + m_disc_val, 2),
                    "total_gross": np.round(mon + r_disc + c_disc + m_disc_val, 2),
                    "unique_depts": rng.integers(1, 10, n),
                    "private_items": np.round(freq * priv * 3).astype(int),
                    "total_rows": freq + rng.integers(0, 15, n),
                    "recency": rec,
                    "avg_basket_value": np.round(mon / np.maximum(freq, 1), 2),
                    "discount_ratio": np.round(disc, 4),
                    "private_brand_share": np.round(priv, 4),
                    "camp_A_count": ca,
                    "camp_B_count": cb,
                    "camp_C_count": cc,
                    "total_campaigns": ca + cb + cc,
                    "total_redemptions": tot_red,
                    "unique_coupons_redeemed": np.minimum(tot_red, rng.integers(1, 6, n)),
                    "received_campaign": rec_camp,
                    "is_redeemer": is_red,
                }
            )
        )
        hid += n

    hh_demo = pd.concat(parts, ignore_index=True)
    tx_demo = pd.DataFrame(
        {
            "week": rng.integers(1, 53, 2400),
            "sales_value": np.round(rng.uniform(1.0, 25.0, 2400), 2),
            "coupon_disc": np.where(rng.random(2400) < 0.04, np.round(rng.uniform(0.25, 2.5, 2400), 2), 0.0),
            "product_category": rng.choice(
                [
                    "SOFT DRINKS",
                    "FROZEN PIZZA",
                    "COLD CEREAL",
                    "REFRGRATD DOUGH PRODUCTS",
                    "YOGURT",
                    "FRZN MEAT/MEAT DINNERS",
                    "BATH TISSUES",
                ],
                2400,
            ),
        }
    )
    coup_demo = pd.DataFrame(
        {
            "coupon_upc": np.arange(100000, 100981),
            "product_id": rng.integers(1000000, 9999999, 981),
            "campaign_id": rng.integers(1, 28, 981),
        }
    )
    return hh_demo, tx_demo, coup_demo, "Dataset Simulasi Terkalibrasi (2.372 RT)"


@st.cache_resource(show_spinner=False)
def build_household_model(hh_in: pd.DataFrame, _sig: str):
    df_proc = hh_in.copy()
    for col, default in [
        ("recency", 0.0),
        ("frequency", 1.0),
        ("monetary", 0.0),
        ("discount_ratio", 0.0),
        ("private_brand_share", 0.0),
        ("total_retail_disc", 0.0),
        ("total_coupon_disc", 0.0),
        ("total_coupon_match_disc", 0.0),
        ("total_disc", 0.0),
        ("total_gross", 0.0),
        ("avg_basket_value", 0.0),
        ("camp_A_count", 0),
        ("camp_B_count", 0),
        ("camp_C_count", 0),
        ("total_campaigns", 0),
        ("total_redemptions", 0),
        ("unique_coupons_redeemed", 0),
        ("received_campaign", 0),
        ("is_redeemer", 0),
    ]:
        if col not in df_proc.columns:
            df_proc[col] = default

    feat_df = df_proc[CLUSTER_FEATURES].copy()
    raw_missing = int(feat_df.isna().sum().sum())
    feat_df = feat_df.fillna(0.0)

    skew_series = feat_df.skew(numeric_only=True)
    skewed_cols = [c for c in ["recency", "frequency", "monetary"] if c in feat_df.columns]
    for col in skewed_cols:
        feat_df[col] = np.log1p(feat_df[col].clip(lower=0.0))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feat_df)

    pca_full = PCA(random_state=42).fit(X_scaled)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    loadings_df = pd.DataFrame(
        {
            "feature": CLUSTER_FEATURES,
            "PC1": pca_full.components_[0],
            "PC2": pca_full.components_[1],
        }
    )
    loadings_df["max_abs"] = loadings_df[["PC1", "PC2"]].abs().max(axis=1)
    top_loadings = loadings_df.sort_values("max_abs", ascending=False).iloc[::-1]

    k_range = list(range(2, 8))
    inertias, sil_scores = [], []
    for k in k_range:
        km_tmp = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
        lbl_tmp = km_tmp.fit_predict(X_scaled)
        inertias.append(float(km_tmp.inertia_))
        sil_scores.append(float(silhouette_score(X_scaled, lbl_tmp, random_state=42)))

    model = KMeans(n_clusters=4, init="k-means++", n_init=20, random_state=42)
    labels = model.fit_predict(X_scaled)

    out = df_proc.copy()
    out["Cluster"] = labels
    out["PC1"] = X_pca[:, 0]
    out["PC2"] = X_pca[:, 1]

    summary = out.groupby("Cluster")[
        ["monetary", "frequency", "recency", "discount_ratio", "private_brand_share"]
    ].agg({"monetary": "median", "frequency": "median", "recency": "median", "discount_ratio": "mean", "private_brand_share": "mean"})

    rem = set(summary.index)
    persona_map = {}

    c_hv = summary.loc[list(rem), "monetary"].idxmax()
    persona_map[c_hv] = {
        "key": "high_value",
        "name": "Nilai Tinggi & Aktif",
        "tag": "SEGMEN UTAMA & LOYAL KUPON",
        "decision": "Kupon Bernilai Tinggi & Eksklusif",
        "action": "Segmen dengan frekuensi kunjungan dan belanja bersih tertinggi serta tingkat penukaran kupon terkuat. Prioritaskan kupon multipack, penawaran kategori segar/protein, dan program loyalitas berjenjang.",
    }
    rem.remove(c_hv)

    c_priv = summary.loc[list(rem), "private_brand_share"].idxmax()
    persona_map[c_priv] = {
        "key": "private_loyal",
        "name": "Pembeli Private Label",
        "tag": "PANGSA PRIVATE LABEL TINGGI",
        "decision": "Kupon Produk Private Label & Cross-Sell",
        "action": "Cenderung membeli produk private brand dengan frekuensi moderat. Tawarkan kupon cross-sell ke kategori terkait dan bundling produk merek toko untuk meningkatkan nilai keranjang.",
    }
    rem.remove(c_priv)

    c_disc = summary.loc[list(rem), "discount_ratio"].idxmax()
    persona_map[c_disc] = {
        "key": "discount_hunter",
        "name": "Pemburu Diskon",
        "tag": "SENSITIF PROMO & DISKON",
        "decision": "Kupon Kategori Pemicu & Promo Terarah",
        "action": "Memiliki rasio diskon tertinggi pada transaksi. Gunakan kupon kategori pemicu yang bersyarat batas minimal belanja agar promo tetap menguntungkan secara margin.",
    }
    rem.remove(c_disc)

    c_dorm = list(rem)[0]
    persona_map[c_dorm] = {
        "key": "dormant",
        "name": "Pasif / Dormant",
        "tag": "PANTAUAN REAKTIVASI",
        "decision": "Kupon Pembuka Kunjungan (Reaktivasi)",
        "action": "Frekuensi rendah dan jeda kunjungan lebih panjang. Kirimkan voucher pembuka kunjungan dengan syarat ringan dan soroti produk kebutuhan harian agar kembali aktif bertransaksi.",
    }

    n_comp_85 = int(np.argmax(np.cumsum(pca_full.explained_variance_ratio_) >= 0.85) + 1)
    eval_metrics = {
        "k_range": k_range,
        "inertias": inertias,
        "sil_scores": sil_scores,
        "var_ratio": pca_full.explained_variance_ratio_.tolist(),
        "cum_var": np.cumsum(pca_full.explained_variance_ratio_).tolist(),
        "n_pca_85": n_comp_85,
        "raw_missing": raw_missing,
        "n_skewed": len(skewed_cols),
        "skew_map": skew_series.to_dict(),
        "top_loadings": top_loadings,
    }

    return out, skewed_cols, scaler, pca, model, persona_map, eval_metrics


sig = _file_signature()
hh_raw, tx_raw, coup_raw, source_label = load_dataset_bundle(sig)
df_view, skewed_cols, scaler, pca, model, persona_map, eval_metrics = build_household_model(hh_raw, sig)

df_view["Segment_Key"] = df_view["Cluster"].map(lambda c: persona_map[c]["key"])
df_view["Segment_Name"] = df_view["Cluster"].map(lambda c: persona_map[c]["name"])
df_view["Decision_Status"] = df_view["Cluster"].map(lambda c: persona_map[c]["decision"])

ordered_c_ids = sorted(persona_map.keys())
segment_options = [T["all_segments"]] + [persona_map[c]["name"] for c in ordered_c_ids]

if "active_segment" not in st.session_state:
    st.session_state.active_segment = T["all_segments"]

# ==============================================================================
# 3. INTERACTIVE MOTION HERO (3D TILT + CLICK TO FLIP)
# ==============================================================================
cards_payload = []
for idx, c_id in enumerate(ordered_c_ids):
    sub_c = df_view[df_view["Cluster"] == c_id]
    c_mon_med = float(sub_c["monetary"].median())
    c_cdisc_avg = float(sub_c["total_coupon_disc"].mean())
    c_red_pct = float(sub_c["is_redeemer"].mean() * 100.0)
    cards_payload.append(
        {
            "name": persona_map[c_id]["name"],
            "tag": persona_map[c_id]["tag"],
            "decision": persona_map[c_id]["decision"],
            "median_mon": f"${c_mon_med:,.2f}",
            "coupon_avg": f"${c_cdisc_avg:,.2f}",
            "redeem_rate": f"{c_red_pct:.1f}%",
            "share": f"{len(sub_c) / len(df_view) * 100:.1f}%",
            "pan": f"•••• •••• •••• {2026 + idx}",
            "cvv": f"{301 + idx * 19}",
        }
    )

hero_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: transparent;
    color: #F5F2EB;
    font-family: 'Plus Jakarta Sans', sans-serif;
    overflow: hidden;
  }}

  .nav {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 18px;
    background: #141310;
    border: 1px solid #26231D;
    border-radius: 999px;
    margin-bottom: 16px;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 13px;
    letter-spacing: 0.02em;
  }}
  .dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #C9A24D;
    box-shadow: 0 0 10px rgba(201, 162, 77, 0.75);
  }}
  .motion-btn {{
    display: flex;
    align-items: center;
    gap: 7px;
    background: #1C1912;
    border: 1px solid #4A3E24;
    color: #C9A24D;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    padding: 5px 13px;
    border-radius: 999px;
    cursor: pointer;
    transition: all 0.18s ease;
  }}
  .motion-btn:hover {{
    background: #2A2418;
  }}
  .pulse {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #C9A24D;
    animation: pulseAnim 1.6s infinite;
  }}
  .paused .pulse {{
    animation: none;
    opacity: 0.4;
  }}
  @keyframes pulseAnim {{
    0%, 100% {{ transform: scale(1); opacity: 1; }}
    50% {{ transform: scale(1.45); opacity: 0.45; }}
  }}

  .hero {{
    position: relative;
    border-radius: 16px;
    padding: 30px 34px;
    background:
      radial-gradient(circle at 78% 35%, rgba(201, 162, 77, 0.15), transparent 52%),
      #141310;
    border: 1px solid #26231D;
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 28px;
    align-items: center;
  }}
  .kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.12em;
    color: #C9A24D;
    margin-bottom: 10px;
  }}
  h1 {{
    font-size: 36px;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.12;
    margin-bottom: 12px;
  }}
  h1 span {{
    color: #C9A24D;
  }}
  .sub {{
    font-size: 13.5px;
    color: #9E978B;
    line-height: 1.6;
    max-width: 530px;
    margin-bottom: 18px;
  }}
  .cta-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .btn-gold {{
    background: #C9A24D;
    color: #0C0B09;
    border: none;
    border-radius: 999px;
    padding: 9px 16px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    transition: transform 0.15s ease;
  }}
  .btn-gold:hover {{
    transform: translateY(-2px);
  }}
  .btn-ghost {{
    background: #1C1912;
    color: #F5F2EB;
    border: 1px solid #4A3E24;
    border-radius: 999px;
    padding: 8px 15px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: border-color 0.15s ease;
  }}
  .btn-ghost:hover {{
    border-color: #C9A24D;
  }}

  .stage {{
    position: relative;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    perspective: 1100px;
    min-height: 270px;
  }}
  @keyframes floatCard {{
    0%, 100% {{ transform: translateY(0px) rotate(-1.5deg); }}
    50% {{ transform: translateY(-10px) rotate(1.2deg); }}
  }}
  @keyframes floatBadge {{
    0%, 100% {{ transform: translateY(0px) rotate(3deg); }}
    50% {{ transform: translateY(-6px) rotate(-2deg); }}
  }}
  .float-wrap {{
    animation: floatCard 4.6s ease-in-out infinite;
  }}
  .paused .float-wrap,
  .paused .orbit-tag {{
    animation: none !important;
  }}
  .orbit-tag {{
    position: absolute;
    top: 4px;
    right: 12px;
    background: #1C1912;
    border: 1px solid #4A3E24;
    color: #C9A24D;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    padding: 6px 11px;
    border-radius: 8px;
    box-shadow: 0 10px 24px rgba(0,0,0,0.45);
    animation: floatBadge 3.8s ease-in-out infinite;
    z-index: 5;
  }}
  .orbit-bottom {{
    position: absolute;
    bottom: 4px;
    left: 14px;
    background: #141310;
    border: 1px solid #26231D;
    color: #9E978B;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    padding: 5px 10px;
    border-radius: 6px;
    z-index: 5;
  }}

  .card-3d {{
    width: 370px;
    height: 224px;
    position: relative;
    transform-style: preserve-3d;
    transition: transform 0.65s cubic-bezier(0.22, 1, 0.36, 1);
    cursor: pointer;
  }}
  .card-3d.flipped {{
    transform: rotateY(180deg) !important;
  }}
  .face {{
    position: absolute;
    inset: 0;
    border-radius: 16px;
    padding: 20px 22px;
    backface-visibility: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    border: 1px solid #6B572B;
    box-shadow: 0 22px 44px rgba(0, 0, 0, 0.65);
    overflow: hidden;
  }}
  .front {{
    background: linear-gradient(135deg, #2D2414 0%, #14120E 52%, #261E11 100%);
  }}
  .back {{
    background: linear-gradient(135deg, #1E1A12 0%, #0F0E0B 100%);
    transform: rotateY(180deg);
  }}
  .glare {{
    position: absolute;
    inset: 0;
    pointer-events: none;
    background: radial-gradient(circle at 50% 50%, rgba(201, 162, 77, 0.24), transparent 60%);
    opacity: 0;
    transition: opacity 0.2s ease;
  }}
  .chip {{
    width: 36px;
    height: 26px;
    border-radius: 5px;
    border: 1px solid rgba(201, 162, 77, 0.7);
    background: linear-gradient(135deg, rgba(201, 162, 77, 0.36), rgba(201, 162, 77, 0.08));
  }}
  .tag-pill {{
    font-size: 10px;
    font-weight: 700;
    color: #C9A24D;
    background: rgba(28, 25, 18, 0.9);
    border: 1px solid #4A3E24;
    padding: 3px 9px;
    border-radius: 4px;
    letter-spacing: 0.06em;
  }}
  .pan {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 15.5px;
    letter-spacing: 0.17em;
    color: #F5F2EB;
    margin-bottom: 4px;
  }}
  .holder {{
    font-size: 14px;
    font-weight: 700;
    color: #C9A24D;
  }}
  .stats {{
    display: flex;
    justify-content: space-between;
    border-top: 1px solid rgba(245, 242, 235, 0.12);
    padding-top: 10px;
  }}
  .lbl {{
    font-size: 9px;
    letter-spacing: 0.08em;
    color: #9E978B;
    text-transform: uppercase;
  }}
  .val {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    font-weight: 600;
    color: #F5F2EB;
  }}
  .magstripe {{
    height: 36px;
    margin: 0 -22px;
    background: #080706;
    border-top: 1px solid #3A311D;
    border-bottom: 1px solid #3A311D;
  }}
  .cvv-strip {{
    background: #1C1912;
    border: 1px solid #3A311D;
    border-radius: 6px;
    padding: 8px 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
  }}
</style>
</head>
<body id="rootBody">
  <div class="nav">
    <div class="brand"><span class="dot"></span>INTELIJEN BELANJA &amp; KUPON &middot; 2.372 RT</div>
    <button class="motion-btn" id="motionToggle" onclick="toggleMotion()">
      <span class="pulse"></span>
      <span id="motionLabel">Motion on</span>
    </button>
  </div>

  <div class="hero">
    <div>
      <div class="kicker">SEGMENTASI RUMAH TANGGA &amp; EFEKTIVITAS KUPON</div>
      <h1>Baca Pola Belanja. <span>Targetkan Kupon Lebih Tepat.</span></h1>
      <div class="sub">
        Eksplorasi interaktif <strong>2.372 rumah tangga</strong> dan <strong>73.797 transaksi bersih</strong>
        berbasis <strong>log1p + StandardScaler + PCA + K-Means</strong> beserta analisis penukaran kupon.
        Klik kartu untuk membalik atau berpindah persona segmen.
      </div>
      <div class="cta-row">
        <button class="btn-gold" onclick="nextPersona()">Ganti Kartu Segmen &#8635;</button>
        <button class="btn-ghost" onclick="flipCard()">Balik Kartu &#8644;</button>
      </div>
    </div>

    <div class="stage" id="stage">
      <div class="orbit-tag" id="orbitShare">PORSI: 52.2%</div>
      <div class="float-wrap">
        <div class="card-3d" id="card3d" onclick="flipCard()">
          <div class="face front">
            <div class="glare" id="glare"></div>
            <div style="display:flex; justify-content:space-between; align-items:center;">
              <div class="chip"></div>
              <span class="tag-pill" id="cTag">SEGMEN UTAMA</span>
            </div>
            <div>
              <div class="pan" id="cPan">&bull;&bull;&bull;&bull; &bull;&bull;&bull;&bull; &bull;&bull;&bull;&bull; 2026</div>
              <div class="holder" id="cName">Nilai Tinggi &amp; Aktif</div>
            </div>
            <div class="stats">
              <div><div class="lbl">MEDIAN BELANJA</div><div class="val" style="color:#C9A24D;" id="cMon">$0.00</div></div>
              <div><div class="lbl">RATA KUPON</div><div class="val" id="cCoup">$0.00</div></div>
              <div style="text-align:right;"><div class="lbl">PENUKAR</div><div class="val" id="cRed">0.0%</div></div>
            </div>
          </div>

          <div class="face back">
            <div class="magstripe"></div>
            <div class="cvv-strip">
              <span style="color:#9E978B;">STRATEGI KUPON</span>
              <span style="color:#C9A24D; font-weight:700;" id="cCvv">KODE 301</span>
            </div>
            <div style="font-size:12px; color:#F5F2EB; font-weight:600;" id="cDecision">Kupon Bernilai Tinggi &amp; Eksklusif</div>
            <div style="font-size:10.5px; color:#9E978B;">Klik kartu untuk kembali ke tampilan depan</div>
          </div>
        </div>
      </div>
      <div class="orbit-bottom">HOVER 3D TILT &middot; KLIK UNTUK BALIK</div>
    </div>
  </div>

<script>
  const cards = {json.dumps(cards_payload)};
  let idx = 0;
  let motionOn = true;
  let isFlipped = false;

  const cardEl = document.getElementById('card3d');
  const stageEl = document.getElementById('stage');
  const glareEl = document.getElementById('glare');

  function renderCard() {{
    const c = cards[idx];
    document.getElementById('cTag').textContent = c.tag;
    document.getElementById('cPan').textContent = c.pan;
    document.getElementById('cName').textContent = c.name;
    document.getElementById('cMon').textContent = c.median_mon;
    document.getElementById('cCoup').textContent = c.coupon_avg;
    document.getElementById('cRed').textContent = c.redeem_rate;
    document.getElementById('cCvv').textContent = 'KODE ' + c.cvv;
    document.getElementById('cDecision').textContent = c.decision;
    document.getElementById('orbitShare').textContent = 'PORSI: ' + c.share;
  }}

  function nextPersona() {{
    idx = (idx + 1) % cards.length;
    renderCard();
  }}

  function flipCard() {{
    isFlipped = !isFlipped;
    cardEl.classList.toggle('flipped', isFlipped);
  }}

  function toggleMotion() {{
    motionOn = !motionOn;
    document.getElementById('rootBody').classList.toggle('paused', !motionOn);
    document.getElementById('motionLabel').textContent = motionOn ? 'Motion on' : 'Motion off';
    if (!motionOn) {{
      cardEl.style.transform = isFlipped ? 'rotateY(180deg)' : 'rotateX(0deg) rotateY(0deg)';
      glareEl.style.opacity = 0;
    }}
  }}

  stageEl.addEventListener('mousemove', (e) => {{
    if (!motionOn || isFlipped) return;
    const rect = stageEl.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width - 0.5;
    const y = (e.clientY - rect.top) / rect.height - 0.5;
    const rotY = x * 24;
    const rotX = -y * 20;
    cardEl.style.transform = `rotateX(${{rotX}}deg) rotateY(${{rotY}}deg)`;
    glareEl.style.opacity = 1;
    glareEl.style.background = `radial-gradient(circle at ${{(x + 0.5)*100}}% ${{(y + 0.5)*100}}%, rgba(201, 162, 77, 0.28), transparent 62%)`;
  }});

  stageEl.addEventListener('mouseleave', () => {{
    if (!isFlipped) {{
      cardEl.style.transform = 'rotateX(0deg) rotateY(0deg)';
    }}
    glareEl.style.opacity = 0;
  }});

  renderCard();
</script>
</body>
</html>
"""

components.html(hero_html, height=405, scrolling=False)

# ==============================================================================
# 4. NAVIGASI TAB UTAMA (3 TAB)
# ==============================================================================
main_tab1, main_tab2, main_tab3 = st.tabs([T["main_tab_1"], T["main_tab_2"], T["main_tab_3"]])

# ------------------------------------------------------------------------------
# TAB 1: RINGKASAN & KUPON
# ------------------------------------------------------------------------------
with main_tab1:
    sel_col1, sel_col2 = st.columns([2.4, 1.6])
    with sel_col1:
        st.markdown(
            '<div class="section-title" style="padding-top:8px;">PILIH SEGMEN UNTUK MENYARING KPI, GRAFIK KUPON &amp; DIREKTORI</div>',
            unsafe_allow_html=True,
        )
    with sel_col2:
        selected_segment = st.selectbox(
            "Segmen Rumah Tangga",
            segment_options,
            index=segment_options.index(st.session_state.active_segment),
            label_visibility="collapsed",
        )
        st.session_state.active_segment = selected_segment

    if selected_segment != T["all_segments"]:
        df_filtered = df_view[df_view["Segment_Name"] == selected_segment].copy()
        active_c = int(df_filtered["Cluster"].iloc[0])
        info = persona_map[active_c]
        box_cls = "advisory-box risk-mode" if info["key"] == "discount_hunter" else "advisory-box"
        st.markdown(
            f'<div class="{box_cls}">'
            f'<div class="advisory-tag">{info["tag"]} &middot; {T["rec_action_prefix"]}: {info["decision"]}</div>'
            f'<div class="advisory-title">{info["name"]} (<span class="mono-num">{len(df_filtered):,}</span> {T["accounts_label"]} &middot; <span class="mono-num">{len(df_filtered) / len(df_view) * 100:.1f}%</span> {T["of_portfolio"]})</div>'
            f'<div class="advisory-desc">{info["action"]}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        df_filtered = df_view.copy()

    redeem_pct = float(df_filtered["is_redeemer"].mean() * 100.0)
    avg_mon = float(df_filtered["monetary"].mean())
    tot_mon = float(df_filtered["monetary"].sum())
    avg_cdisc = float(df_filtered["total_coupon_disc"].mean())
    avg_freq = float(df_filtered["frequency"].mean())
    priv_pct = float(df_filtered["private_brand_share"].mean() * 100.0)
    n_coupons = int(coup_raw["coupon_upc"].nunique()) if (not coup_raw.empty and "coupon_upc" in coup_raw.columns) else 981

    red_status = T["redeem_high"] if redeem_pct >= 18.0 else T["redeem_low"]
    red_w, red_d = f"{redeem_pct:.1f}".split(".")
    priv_w, priv_d = f"{priv_pct:.1f}".split(".")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">{T["kpi_redeem"]}</div>'
            f'<div class="kpi-value">{red_w}<span class="curr-dec">.{red_d}</span><span class="curr-sym">%</span></div>'
            f'<div class="progress-track"><div class="progress-fill" style="width: {min(redeem_pct, 100.0):.1f}%;"></div></div>'
            f'<div class="kpi-sub">{red_status} (<span class="mono-num">{len(df_filtered):,}</span> {T["accts"]})</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">{T["kpi_mon"]}</div>'
            f'<div class="kpi-value">{fmt_curr(avg_mon)}</div>'
            f'<div class="kpi-sub">{T["total_rev_sub"]}: {fmt_curr(tot_mon, highlight_gold=True)}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">{T["kpi_disc"]}</div>'
            f'<div class="kpi-value">{fmt_curr(avg_cdisc)}</div>'
            f'<div class="kpi-sub">{T["mean_freq_sub"]}: <span class="mono-num" style="color:#F5F2EB;">{avg_freq:.1f}x</span></div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">{T["kpi_priv"]}</div>'
            f'<div class="kpi-value">{priv_w}<span class="curr-dec">.{priv_d}</span><span class="curr-sym">%</span></div>'
            f'<div class="kpi-sub">{T["coupon_catalog_sub"]}: <span class="mono-num" style="color:#C9A24D;">{n_coupons:,} Kupon</span></div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([2, 1])
    with col_left:
        chart_tab1, chart_tab2, chart_tab3 = st.tabs([T["tab_trend"], T["tab_map"], T["tab_coupon"]])

        with chart_tab1:
            if not tx_raw.empty and "week" in tx_raw.columns and "sales_value" in tx_raw.columns:
                if "household_id" in tx_raw.columns and selected_segment != T["all_segments"]:
                    sub_tx = tx_raw[tx_raw["household_id"].isin(df_filtered["household_id"])]
                else:
                    sub_tx = tx_raw
                wk_agg = sub_tx.groupby("week", as_index=False)["sales_value"].sum().sort_values("week").tail(12)
                x_lbls = [f"W{int(w)}" for w in wk_agg["week"]]
                y_vals = wk_agg["sales_value"].astype(float).tolist()
            else:
                x_lbls = [f"W{i}" for i in range(41, 53)]
                base_w = max(tot_mon / 12.0, 10.0)
                y_vals = [round(base_w * (0.85 + 0.04 * i), 2) for i in range(12)]

            peak_idx = int(np.argmax(y_vals)) if y_vals else 0
            bar_colors = ["#C9A24D" if i == peak_idx else "rgba(201, 162, 77, 0.34)" for i in range(len(y_vals))]

            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Bar(
                    x=x_lbls,
                    y=y_vals,
                    marker_color=bar_colors,
                    hovertemplate="<b>%{x}</b><br>Omzet: $%{y:,.2f}<extra></extra>",
                )
            )
            fig_trend.update_layout(
                paper_bgcolor="#141310",
                plot_bgcolor="#141310",
                margin=dict(l=16, r=16, t=18, b=16),
                height=310,
                bargap=0.38,
                xaxis=dict(showgrid=False, tickfont=dict(color="#9E978B", size=11, family="JetBrains Mono")),
                yaxis=dict(
                    showgrid=True,
                    gridcolor="#1F1D18",
                    zeroline=False,
                    tickprefix="$",
                    tickfont=dict(color="#9E978B", size=11, family="JetBrains Mono"),
                ),
                hoverlabel=dict(
                    bgcolor="#141310",
                    bordercolor="#4A3E24",
                    font=dict(color="#F5F2EB", family="JetBrains Mono", size=12),
                ),
            )
            st.markdown(
                f'<div class="section-header" style="padding: 4px 6px 0 6px;">'
                f'<span class="section-title">{T["vol_title"]}</span>'
                f'<span class="section-meta">{T["period_total"]}: {fmt_curr(sum(y_vals))}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(fig_trend, use_container_width=True, config={"displayModeBar": False})

        with chart_tab2:
            fig_map = go.Figure()
            for c_id in ordered_c_ids:
                sub = df_view[df_view["Cluster"] == c_id]
                sub_plot = sub.sample(min(len(sub), 450), random_state=42)
                s_key = persona_map[c_id]["key"]
                seg_label = persona_map[c_id]["name"]
                leg_label = SHORT_LEGEND.get(s_key, seg_label)
                fig_map.add_trace(
                    go.Scatter(
                        x=sub_plot["frequency"],
                        y=sub_plot["monetary"],
                        mode="markers",
                        name=leg_label,
                        marker=dict(size=5.5, color=KEY_COLORS[s_key], opacity=0.82),
                        customdata=sub_plot[["household_id", "total_redemptions"]],
                        hovertemplate=(
                            "<b>RT #%{customdata[0]}</b> (" + seg_label + ")<br>"
                            f"{T['th_freq']}: %{{x:,.0f}}x<br>"
                            f"{T['th_mon']}: $%{{y:,.2f}}<br>"
                            "Penukaran Kupon: %{customdata[1]:,.0f}<extra></extra>"
                        ),
                    )
                )
            fig_map.update_layout(
                paper_bgcolor="#141310",
                plot_bgcolor="#141310",
                margin=dict(l=16, r=120, t=22, b=16),
                height=345,
                legend=dict(
                    orientation="v",
                    yanchor="top",
                    y=0.98,
                    xanchor="left",
                    x=1.02,
                    font=dict(color="#9E978B", size=11, family="Plus Jakarta Sans"),
                ),
                xaxis=dict(
                    title=T["xaxis_freq"],
                    showgrid=True,
                    gridcolor="#1F1D18",
                    tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono"),
                ),
                yaxis=dict(
                    title=T["yaxis_mon"],
                    showgrid=True,
                    gridcolor="#1F1D18",
                    tickprefix="$",
                    tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono"),
                ),
                hoverlabel=dict(
                    bgcolor="#141310",
                    bordercolor="#4A3E24",
                    font=dict(color="#F5F2EB", family="JetBrains Mono", size=12),
                ),
            )
            st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar": False})

        with chart_tab3:
            camp_summary = pd.DataFrame(
                {
                    "Kampanye": ["Kampanye A", "Kampanye B", "Kampanye C"],
                    "Rata_Eksposur": [
                        float(df_filtered["camp_A_count"].mean()),
                        float(df_filtered["camp_B_count"].mean()),
                        float(df_filtered["camp_C_count"].mean()),
                    ],
                }
            )
            red_by_exp = (
                df_filtered.groupby("received_campaign", as_index=False)["is_redeemer"]
                .mean()
                .assign(Pct=lambda d: d["is_redeemer"] * 100.0)
            )
            fig_coup = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=("Rata-rata Eksposur Kampanye / RT", "Tingkat Penukar (%) per Status Kampanye"),
            )
            fig_coup.add_trace(
                go.Bar(
                    x=camp_summary["Kampanye"],
                    y=camp_summary["Rata_Eksposur"],
                    marker_color=["#C9A24D", "#2D6A73", "#E07A5F"],
                    hovertemplate="<b>%{x}</b><br>Rata-rata: %{y:.2f}x<extra></extra>",
                ),
                row=1,
                col=1,
            )
            lbl_map_exp = {0: "Tanpa Kampanye", 1: "Terima Kampanye"}
            x_exp = [lbl_map_exp.get(int(v), str(v)) for v in red_by_exp["received_campaign"]]
            fig_coup.add_trace(
                go.Bar(
                    x=x_exp,
                    y=red_by_exp["Pct"],
                    marker_color=["#6E6557", "#C9A24D"],
                    hovertemplate="<b>%{x}</b><br>Penukar: %{y:.1f}%<extra></extra>",
                ),
                row=1,
                col=2,
            )
            fig_coup.update_layout(
                paper_bgcolor="#141310",
                plot_bgcolor="#141310",
                showlegend=False,
                margin=dict(l=14, r=14, t=38, b=16),
                height=345,
                xaxis=dict(showgrid=False, tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
                yaxis=dict(showgrid=True, gridcolor="#1F1D18", tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
                xaxis2=dict(showgrid=False, tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
                yaxis2=dict(showgrid=True, gridcolor="#1F1D18", ticksuffix="%", tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
                hoverlabel=dict(
                    bgcolor="#141310",
                    bordercolor="#4A3E24",
                    font=dict(color="#F5F2EB", family="JetBrains Mono", size=12),
                ),
            )
            st.plotly_chart(fig_coup, use_container_width=True, config={"displayModeBar": False})

    with col_right:
        cat_rdisc = float(df_filtered["total_retail_disc"].mean())
        cat_cdisc = float(df_filtered["total_coupon_disc"].mean())
        cat_mdisc = float(df_filtered["total_coupon_match_disc"].mean())
        cat_mon = float(df_filtered["monetary"].mean())
        total_cat = max(cat_rdisc + cat_cdisc + cat_mdisc + cat_mon, 1.0)

        categories = [
            (T["cat_mon"], cat_mon, (cat_mon / total_cat) * 100.0),
            (T["cat_retail_disc"], cat_rdisc, (cat_rdisc / total_cat) * 100.0),
            (T["cat_coupon_disc"], cat_cdisc, (cat_cdisc / total_cat) * 100.0),
            (T["cat_match_disc"], cat_mdisc, (cat_mdisc / total_cat) * 100.0),
        ]
        rows_html = "".join(
            [
                f'<div class="mercury-row">'
                f'<div class="mercury-top"><span class="mercury-name">{name}</span>'
                f'<span><span class="mercury-val">{fmt_curr(val)}</span><span class="mercury-pct">{pct:.1f}%</span></span></div>'
                f'<div class="mercury-track"><div class="mercury-fill" style="width: {pct:.1f}%;"></div></div>'
                f"</div>"
                for name, val, pct in categories
            ]
        )
        seg_summary_html = "".join(
            [
                f'<div style="display:flex; justify-content:space-between; font-size:12px; padding:5px 0; border-top:1px solid #1F1D18;">'
                f'<span style="color:#9E978B;">{persona_map[c_id]["name"]}</span>'
                f'<span class="mono-num" style="color:#F5F2EB;">{int((df_view["Cluster"] == c_id).sum()):,} '
                f'<span style="color:#9E978B;">({(df_view["Cluster"] == c_id).mean() * 100:.1f}%)</span></span>'
                f"</div>"
                for c_id in ordered_c_ids
            ]
        )
        st.markdown(
            f'<div class="obsidian-card" style="height: 100%;">'
            f'<div class="section-header"><span class="section-title">{T["spend_breakdown"]}</span><span class="section-meta">{T["mean_per_acct"]}</span></div>'
            f"{rows_html}"
            f'<div style="margin-top: 18px; padding-top: 6px;">'
            f'<div class="section-title" style="margin-bottom: 6px;">{T["seg_share"]}</div>'
            f"{seg_summary_html}"
            f"</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
    port_left, port_right = st.columns([1.35, 1])

    seg_rows = []
    for c_id in ordered_c_ids:
        sub_c = df_view[df_view["Cluster"] == c_id]
        s_key = persona_map[c_id]["key"]
        seg_rows.append(
            {
                "key": s_key,
                "short": SHORT_LEGEND[s_key],
                "name": persona_map[c_id]["name"],
                "count": int(len(sub_c)),
                "share": len(sub_c) / len(df_view) * 100.0,
                "avg_mon": float(sub_c["monetary"].mean()),
                "avg_disc_pct": float(sub_c["discount_ratio"].mean() * 100.0),
                "red_pct": float(sub_c["is_redeemer"].mean() * 100.0),
                "color": KEY_COLORS[s_key],
            }
        )
    seg_stats_df = pd.DataFrame(seg_rows)

    with port_left:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["risk_map_title"]}</div>', unsafe_allow_html=True)
        fig_risk = go.Figure()
        fig_risk.add_vline(x=float(df_view["monetary"].mean()), line_width=1, line_dash="dash", line_color="#3A311D")
        fig_risk.add_hline(y=float(df_view["discount_ratio"].mean() * 100.0), line_width=1, line_dash="dash", line_color="#3A311D")

        for _, sr in seg_stats_df.iterrows():
            fig_risk.add_trace(
                go.Scatter(
                    x=[sr["avg_mon"]],
                    y=[sr["avg_disc_pct"]],
                    mode="markers",
                    name=sr["short"],
                    marker=dict(
                        size=max(26, sr["share"] * 0.9),
                        color=sr["color"],
                        opacity=0.92,
                        line=dict(width=1.5, color="#141310"),
                    ),
                    hovertemplate=(
                        f"<b>{sr['name']}</b><br>"
                        f"Porsi: {sr['share']:.2f}% ({sr['count']:,} RT)<br>"
                        f"Rata-rata Monetary: ${sr['avg_mon']:,.2f}<br>"
                        f"Rasio Diskon: {sr['avg_disc_pct']:.1f}%<br>"
                        f"Penukar Kupon: {sr['red_pct']:.1f}%<extra></extra>"
                    ),
                )
            )
            fig_risk.add_annotation(
                x=sr["avg_mon"],
                y=sr["avg_disc_pct"],
                text=f"<b>{sr['short']}</b><br>{sr['share']:.1f}% · Kupon {sr['red_pct']:.1f}%",
                showarrow=True,
                arrowhead=0,
                arrowwidth=1,
                arrowcolor=sr["color"],
                ax=-22 if sr["key"] == "dormant" else 18,
                ay=38 if sr["key"] == "dormant" else -36,
                bgcolor="#1C1912",
                bordercolor=sr["color"],
                borderwidth=1,
                borderpad=5,
                font=dict(color="#F5F2EB", size=10.5, family="Plus Jakarta Sans"),
            )

        fig_risk.update_layout(
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            showlegend=False,
            margin=dict(l=16, r=20, t=20, b=16),
            height=355,
            xaxis=dict(
                title="Rata-Rata Belanja Bersih / Monetary ($)",
                showgrid=True,
                gridcolor="#1F1D18",
                zeroline=False,
                tickprefix="$",
                tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono"),
            ),
            yaxis=dict(
                title="Rata-Rata Rasio Diskon (%)",
                showgrid=True,
                gridcolor="#1F1D18",
                zeroline=False,
                ticksuffix="%",
                tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono"),
            ),
            hoverlabel=dict(
                bgcolor="#141310",
                bordercolor="#4A3E24",
                font=dict(color="#F5F2EB", family="JetBrains Mono", size=12),
            ),
        )
        st.plotly_chart(fig_risk, use_container_width=True, config={"displayModeBar": False})

    with port_right:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["comp_title"]}</div>', unsafe_allow_html=True)
        donut_df = seg_stats_df.sort_values("count", ascending=False)
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=[f"{r['short']} ({r['count']:,})" for _, r in donut_df.iterrows()],
                    values=donut_df["count"].tolist(),
                    hole=0.60,
                    sort=False,
                    marker=dict(colors=donut_df["color"].tolist(), line=dict(color="#141310", width=2.5)),
                    textinfo="percent",
                    textposition="inside",
                    insidetextfont=dict(color="#F5F2EB", size=11.5, family="JetBrains Mono"),
                    hovertemplate="<b>%{label}</b><br>Proporsi: %{percent}<extra></extra>",
                )
            ]
        )
        fig_donut.add_annotation(
            text=f"<b style='font-size:24px; color:#F5F2EB;'>{len(df_view):,}</b><br><span style='font-size:10px; color:#8C8578;'>RUMAH TANGGA<br>4 SEGMEN</span>",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(family="JetBrains Mono"),
        )
        fig_donut.update_layout(
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            margin=dict(l=12, r=12, t=16, b=54),
            height=355,
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.04,
                xanchor="center",
                x=0.5,
                font=dict(color="#9E978B", size=10.5, family="Plus Jakarta Sans"),
            ),
            hoverlabel=dict(
                bgcolor="#141310",
                bordercolor="#4A3E24",
                font=dict(color="#F5F2EB", family="JetBrains Mono", size=12),
            ),
        )
        st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

# ------------------------------------------------------------------------------
# TAB 2: DIREKTORI & SIMULASI
# ------------------------------------------------------------------------------
with main_tab2:
    df_filtered_tab2 = (
        df_view[df_view["Segment_Name"] == st.session_state.active_segment].copy()
        if st.session_state.active_segment != T["all_segments"]
        else df_view.copy()
    )

    t_ledger, t_strategy, t_screen = st.tabs([T["tab_dir"], T["tab_strat"], T["tab_screen"]])

    with t_ledger:
        s_col1, s_col2, s_col3 = st.columns([2, 1.2, 1])
        with s_col1:
            search_id = st.text_input("Cari RT", placeholder=T["search_ph"], label_visibility="collapsed")
        with s_col2:
            risk_idx = st.selectbox(
                "Filter Status",
                range(len(T["filter_opts"])),
                format_func=lambda i: T["filter_opts"][i],
                label_visibility="collapsed",
            )
        with s_col3:
            export_cols = [
                "household_id",
                "Segment_Name",
                "Decision_Status",
                "frequency",
                "recency",
                "monetary",
                "discount_ratio",
                "total_coupon_disc",
                "is_redeemer",
            ]
            csv_bytes = df_filtered_tab2[export_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f'{T["export_btn"]} ({len(df_filtered_tab2):,})',
                data=csv_bytes,
                file_name="segmentasi_rumah_tangga_kupon.csv",
                mime="text/csv",
                use_container_width=True,
            )

        df_table = df_filtered_tab2.copy()
        if search_id.strip():
            df_table = df_table[df_table["household_id"].astype(str).str.contains(search_id.strip(), case=False, na=False)]
        if risk_idx == 1:
            df_table = df_table[df_table["is_redeemer"] == 1]
        elif risk_idx == 2:
            df_table = df_table[(df_table["received_campaign"] == 1) & (df_table["is_redeemer"] == 0)]
        elif risk_idx == 3:
            df_table = df_table[df_table["discount_ratio"] > 0.20]

        tbody_rows = ""
        for _, r in df_table.head(20).iterrows():
            seg, s_key = r["Segment_Name"], r["Segment_Key"]
            badge_html = (
                f'<span class="badge-risk">{seg}</span>'
                if s_key == "discount_hunter"
                else (f'<span class="badge-gold">{seg}</span>' if s_key == "high_value" else f'<span class="badge-neutral">{seg}</span>')
            )
            hid_str = str(int(r["household_id"]))
            tbody_rows += (
                f"<tr>"
                f'<td class="mono-num" style="font-weight:500;">RT #{hid_str}</td>'
                f"<td>{badge_html}</td>"
                f'<td style="color:#9E978B; font-size:12px;">{r["Decision_Status"]}</td>'
                f'<td class="num">{int(r["frequency"]):,}x</td>'
                f'<td class="num">{int(r["recency"]):,} hr</td>'
                f'<td class="num">{r["discount_ratio"] * 100:.1f}<span class="curr-dec">%</span></td>'
                f'<td class="num">{fmt_curr(r["total_coupon_disc"])}</td>'
                f'<td class="num" style="font-weight:500;">{fmt_curr(r["monetary"], highlight_gold=True)}</td>'
                f"</tr>"
            )
        if not tbody_rows:
            tbody_rows = f'<tr><td colspan="8" style="text-align:center; color:#9E978B; padding:24px;">{T["no_match"]}</td></tr>'

        st.markdown(
            f'<div class="table-wrapper"><table class="obsidian-table"><thead><tr>'
            f'<th>{T["th_id"]}</th><th>{T["th_seg"]}</th><th>{T["th_act"]}</th>'
            f'<th class="num">{T["th_freq"]}</th><th class="num">{T["th_rec"]}</th>'
            f'<th class="num">{T["th_disc"]}</th><th class="num">{T["th_coup"]}</th><th class="num">{T["th_mon"]}</th>'
            f"</tr></thead><tbody>{tbody_rows}</tbody></table></div>",
            unsafe_allow_html=True,
        )

    with t_strategy:
        prof_counts = df_view["Cluster"].value_counts()
        prof_rows = ""
        for c_id in ordered_c_ids:
            sub_c = df_view[df_view["Cluster"] == c_id]
            seg, dec, s_key = persona_map[c_id]["name"], persona_map[c_id]["decision"], persona_map[c_id]["key"]
            badge_cls = "badge-risk" if s_key == "discount_hunter" else ("badge-gold" if s_key == "high_value" else "badge-neutral")
            prof_rows += (
                f"<tr>"
                f'<td><span class="{badge_cls}">{seg}</span></td>'
                f'<td style="color:#F5F2EB; font-size:12px;">{dec}</td>'
                f'<td class="num">{int(prof_counts[c_id]):,}</td>'
                f'<td class="num">{fmt_curr(sub_c["monetary"].median())}</td>'
                f'<td class="num">{fmt_curr(sub_c["monetary"].mean())}</td>'
                f'<td class="num">{sub_c["discount_ratio"].mean() * 100:.1f}<span class="curr-dec">%</span></td>'
                f'<td class="num">{sub_c["private_brand_share"].mean() * 100:.1f}<span class="curr-dec">%</span></td>'
                f'<td class="num">{sub_c["is_redeemer"].mean() * 100:.1f}<span class="curr-dec">%</span></td>'
                f"</tr>"
            )
        st.markdown(
            f'<div class="table-wrapper"><table class="obsidian-table"><thead><tr>'
            f'<th>{T["th_persona"]}</th><th>{T["th_policy"]}</th><th class="num">{T["th_accts"]}</th>'
            f'<th class="num">{T["th_medmon"]}</th><th class="num">{T["th_avgmon"]}</th>'
            f'<th class="num">{T["th_avgdisc"]}</th><th class="num">{T["th_avgpriv"]}</th><th class="num">{T["th_redrate"]}</th>'
            f"</tr></thead><tbody>{prof_rows}</tbody></table></div>",
            unsafe_allow_html=True,
        )

    with t_screen:
        st.markdown(f'<div style="font-size:13px; color:#9E978B; margin-bottom:14px;">{T["screen_desc"]}</div>', unsafe_allow_html=True)
        wib_now = lambda: datetime.now(timezone(timedelta(hours=7))).strftime("%H:%M:%S WIB")
        if "sim_hh_state" not in st.session_state:
            st.session_state.sim_hh_state = {
                "name": "Rumah Tangga Sampel",
                "hh_id": "2501",
                "freq": 24,
                "recency": 8,
                "monetary": 115.0,
                "disc_pct": 16.0,
                "priv_pct": 30.0,
                "camp_cnt": 4,
                "timestamp": wib_now(),
            }

        scr_left, scr_right = st.columns([1.35, 1])
        with scr_left:
            with st.form("hh_sim_form", clear_on_submit=False):
                st.markdown(f'<div class="section-title" style="margin-bottom:12px;">{T["single_title"]}</div>', unsafe_allow_html=True)
                id_c1, id_c2 = st.columns([1.4, 1])
                with id_c1:
                    f_name = st.text_input(T["in_name"], value=st.session_state.sim_hh_state["name"])
                with id_c2:
                    f_hhid = st.text_input(T["in_custid"], value=st.session_state.sim_hh_state["hh_id"])
                in1, in2, in3 = st.columns(3)
                with in1:
                    f_freq = st.number_input(T["in_freq"], min_value=1, max_value=200, value=int(st.session_state.sim_hh_state["freq"]), step=1)
                    f_rec = st.number_input(T["in_rec"], min_value=0, max_value=400, value=int(st.session_state.sim_hh_state["recency"]), step=1)
                with in2:
                    f_mon = st.number_input(T["in_mon"], min_value=0.0, max_value=5000.0, value=float(st.session_state.sim_hh_state["monetary"]), step=5.0)
                    f_disc = st.slider(T["in_disc"], min_value=0.0, max_value=80.0, value=float(st.session_state.sim_hh_state["disc_pct"]), step=0.5)
                with in3:
                    f_priv = st.slider(T["in_priv"], min_value=0.0, max_value=100.0, value=float(st.session_state.sim_hh_state["priv_pct"]), step=1.0)
                    f_camp = st.number_input(T["in_camp"], min_value=0, max_value=25, value=int(st.session_state.sim_hh_state["camp_cnt"]), step=1)

                if st.form_submit_button(T["btn_analyze"], use_container_width=True):
                    st.session_state.sim_hh_state = {
                        "name": f_name.strip() or "Rumah Tangga",
                        "hh_id": f_hhid.strip() or "2501",
                        "freq": int(f_freq),
                        "recency": int(f_rec),
                        "monetary": float(f_mon),
                        "disc_pct": float(f_disc),
                        "priv_pct": float(f_priv),
                        "camp_cnt": int(f_camp),
                        "timestamp": wib_now(),
                    }

        st_d = st.session_state.sim_hh_state
        in_row = pd.DataFrame(
            [
                {
                    "recency": float(st_d["recency"]),
                    "frequency": float(st_d["freq"]),
                    "monetary": float(st_d["monetary"]),
                    "discount_ratio": float(st_d["disc_pct"]) / 100.0,
                    "private_brand_share": float(st_d["priv_pct"]) / 100.0,
                }
            ]
        )
        for col in skewed_cols:
            in_row[col] = np.log1p(in_row[col].clip(lower=0.0))
        pred_c = int(model.predict(scaler.transform(in_row))[0])
        pred_info = persona_map[pred_c]
        est_coupon_val = float(st_d["monetary"]) * (float(st_d["disc_pct"]) / 100.0) * min(0.15 + 0.03 * int(st_d["camp_cnt"]), 0.45)

        with scr_right:
            scr_box_cls = "advisory-box risk-mode" if pred_info["key"] == "discount_hunter" else "advisory-box"
            dec_color = "#E07A5F" if pred_info["key"] == "discount_hunter" else "#C9A24D"
            st.markdown(
                f'<div class="{scr_box_cls}" style="height: 100%; margin-bottom:0;">'
                f'<div class="advisory-tag">{T["screen_res_tag"]} &middot; {pred_info["tag"]}</div>'
                f'<div style="font-size:13px; color:#F5F2EB; font-weight:500;">{st_d["name"]} <span class="mono-num" style="color:#9E978B;">(RT #{st_d["hh_id"]})</span></div>'
                f'<div class="advisory-title" style="font-size:18px; margin-top:4px;">{pred_info["name"]}</div>'
                f'<div style="font-size:13px; color:{dec_color}; font-weight:600; margin-bottom:10px;">{T["policy_dec"]}: {pred_info["decision"]}</div>'
                f'<div class="advisory-desc" style="margin-bottom:14px;">{pred_info["action"]}</div>'
                f'<div style="border-top:1px solid #26231D; padding-top:10px; font-size:12px; color:#9E978B; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px;">'
                f'<span>{T["sim_coup_est"]}: {fmt_curr(est_coupon_val, highlight_gold=True)}</span>'
                f'<span>{T["tot_mon"]}: {fmt_curr(st_d["monetary"])}</span>'
                f'<span>{T["assessed_at"]} <strong class="mono-num" style="color:#F5F2EB;">{st_d["timestamp"]}</strong></span>'
                f"</div></div>",
                unsafe_allow_html=True,
            )

        st.markdown(f'<div class="section-title" style="margin: 16px 0 8px 2px;">{T["batch_title"]}</div>', unsafe_allow_html=True)
        uploaded_batch = st.file_uploader("Unggah file data rumah tangga", type=["csv", "xlsx"], label_visibility="collapsed")
        if uploaded_batch is not None:
            try:
                new_df = pd.read_csv(uploaded_batch) if uploaded_batch.name.lower().endswith(".csv") else pd.read_excel(uploaded_batch)
                missing_cols = [c for c in CLUSTER_FEATURES if c not in new_df.columns]
                if missing_cols:
                    st.error(f"{T['missing_cols']}: {', '.join(missing_cols)}")
                else:
                    proc_b = new_df[CLUSTER_FEATURES].fillna(0.0).copy()
                    for col in skewed_cols:
                        proc_b[col] = np.log1p(proc_b[col].clip(lower=0.0))
                    b_preds = model.predict(scaler.transform(proc_b))
                    new_df["Segmen_Perilaku"] = [persona_map[int(c)]["name"] for c in b_preds]
                    new_df["Strategi_Kupon"] = [persona_map[int(c)]["decision"] for c in b_preds]
                    st.success(f"{T['batch_success']} {len(new_df):,} {T['accts']}.")
                    st.download_button(
                        label=T["batch_dl"],
                        data=new_df.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_segmentasi_kupon.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Terjadi kesalahan saat memproses file: {exc}")

# ------------------------------------------------------------------------------
# TAB 3: ANALISIS & METODOLOGI
# ------------------------------------------------------------------------------
with main_tab3:
    st.markdown(f'<div class="section-title" style="margin-bottom:10px;">{T["eda_sec_title"]}</div>', unsafe_allow_html=True)
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">RUMAH TANGGA &amp; TRANSAKSI</div>'
            f'<div class="kpi-value"><span class="mono-num">{len(df_view):,}</span> <span style="font-size:15px; color:#9E978B;">RT</span></div>'
            f'<div class="kpi-sub"><span class="mono-num" style="color:#C9A24D;">{len(tx_raw):,}</span> baris transaksi bersih</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with e2:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">MISSING FITUR KLASTER</div>'
            f'<div class="kpi-value"><span class="mono-num">{eval_metrics["raw_missing"]:,}</span></div>'
            f'<div class="kpi-sub">{source_label}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with e3:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">FITUR LOG1P</div>'
            f'<div class="kpi-value"><span class="mono-num">{eval_metrics["n_skewed"]}</span> <span style="font-size:15px; color:#9E978B;">/ {len(CLUSTER_FEATURES)} fitur</span></div>'
            f'<div class="kpi-sub">Recency, frequency &amp; monetary</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with e4:
        st.markdown(
            f'<div class="obsidian-card">'
            f'<div class="kpi-label">KOMPONEN PCA (&ge;85% VAR)</div>'
            f'<div class="kpi-value"><span class="mono-num">{eval_metrics["n_pca_85"]}</span> <span style="font-size:15px; color:#9E978B;">komponen</span></div>'
            f'<div class="kpi-sub">Klaster terpilih: <span class="mono-num" style="color:#C9A24D;">K = 4</span></div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    eda_left, eda_right = st.columns([1.1, 1.15])
    with eda_left:
        eda_t1, eda_t2 = st.tabs([T["eda_tab_dist"], T["eda_tab_corr"]])
        with eda_t1:
            eda_col_sel, eda_scale_sel = st.columns([1.4, 1])
            with eda_col_sel:
                pick_feat = st.selectbox("Pilih Fitur EDA", CLUSTER_FEATURES, label_visibility="collapsed")
            with eda_scale_sel:
                use_log_eda = st.selectbox("Skala", ["Transformasi log1p", "Nilai Asli"], label_visibility="collapsed")

            s_raw = df_view[pick_feat].dropna().clip(lower=0.0)
            s_plot = np.log1p(s_raw) if use_log_eda == "Transformasi log1p" else s_raw
            sk_val = eval_metrics["skew_map"].get(pick_feat, 0.0)

            fig_hist = go.Figure()
            fig_hist.add_trace(
                go.Histogram(
                    x=s_plot,
                    nbinsx=35,
                    marker_color="#C9A24D",
                    opacity=0.85,
                    hovertemplate="Rentang: %{x}<br>Jumlah RT: %{y}<extra></extra>",
                )
            )
            fig_hist.update_layout(
                paper_bgcolor="#141310",
                plot_bgcolor="#141310",
                margin=dict(l=16, r=16, t=16, b=16),
                height=280,
                xaxis=dict(
                    title=f"{pick_feat} ({use_log_eda}) · Skew: {sk_val:.2f}",
                    showgrid=False,
                    tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono"),
                ),
                yaxis=dict(
                    title="Frekuensi RT",
                    showgrid=True,
                    gridcolor="#1F1D18",
                    tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono"),
                ),
                hoverlabel=dict(
                    bgcolor="#141310",
                    bordercolor="#4A3E24",
                    font=dict(color="#F5F2EB", family="JetBrains Mono", size=12),
                ),
            )
            st.plotly_chart(fig_hist, use_container_width=True, config={"displayModeBar": False})

        with eda_t2:
            if not tx_raw.empty and "product_category" in tx_raw.columns and "coupon_disc" in tx_raw.columns:
                tx_c = tx_raw[tx_raw["coupon_disc"] > 0].dropna(subset=["product_category"])
                top_cats = tx_c["product_category"].value_counts().head(7).iloc[::-1]
                cat_x = top_cats.values.tolist()
                cat_y = top_cats.index.tolist()
            else:
                cat_y = [
                    "BATH TISSUES",
                    "FRZN MEAT/MEAT DINNERS",
                    "YOGURT",
                    "REFRGRATD DOUGH PRODUCTS",
                    "COLD CEREAL",
                    "FROZEN PIZZA",
                    "SOFT DRINKS",
                ]
                cat_x = [27, 27, 28, 31, 33, 34, 42]

            fig_cat_c = go.Figure(
                go.Bar(
                    x=cat_x,
                    y=cat_y,
                    orientation="h",
                    marker_color="#C9A24D",
                    hovertemplate="<b>%{y}</b><br>Baris Diskon Kupon: %{x}<extra></extra>",
                )
            )
            fig_cat_c.update_layout(
                paper_bgcolor="#141310",
                plot_bgcolor="#141310",
                margin=dict(l=16, r=16, t=16, b=16),
                height=330,
                xaxis=dict(
                    title="Jumlah Baris Transaksi Ber-Diskon Kupon",
                    showgrid=True,
                    gridcolor="#1F1D18",
                    tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono"),
                ),
                yaxis=dict(tickfont=dict(color="#F5F2EB", size=9.5, family="JetBrains Mono")),
                hoverlabel=dict(
                    bgcolor="#141310",
                    bordercolor="#4A3E24",
                    font=dict(color="#F5F2EB", family="JetBrains Mono", size=12),
                ),
            )
            st.plotly_chart(fig_cat_c, use_container_width=True, config={"displayModeBar": False})

    with eda_right:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["an_chart_pca"]}</div>', unsafe_allow_html=True)
        pc1_v = eval_metrics["var_ratio"][0] * 100.0
        pc2_v = eval_metrics["var_ratio"][1] * 100.0

        fig_pca = go.Figure()
        for c_id in ordered_c_ids:
            sub = df_view[df_view["Cluster"] == c_id]
            sub_plot = sub.sample(min(len(sub), 500), random_state=42)
            s_key = persona_map[c_id]["key"]
            seg_label = persona_map[c_id]["name"]
            leg_label = SHORT_LEGEND.get(s_key, seg_label)
            fig_pca.add_trace(
                go.Scatter(
                    x=sub_plot["PC1"],
                    y=sub_plot["PC2"],
                    mode="markers",
                    name=leg_label,
                    marker=dict(size=5, color=KEY_COLORS[s_key], opacity=0.82),
                    customdata=sub_plot[["household_id", "monetary", "discount_ratio"]],
                    hovertemplate=(
                        "<b>RT #%{customdata[0]}</b> (" + seg_label + ")<br>"
                        "PC1: %{x:.2f} | PC2: %{y:.2f}<br>"
                        f"{T['th_mon']}: $%{{customdata[1]:,.2f}}<extra></extra>"
                    ),
                )
            )
        fig_pca.update_layout(
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            margin=dict(l=16, r=120, t=22, b=16),
            height=345,
            legend=dict(
                orientation="v",
                yanchor="top",
                y=0.98,
                xanchor="left",
                x=1.02,
                font=dict(color="#9E978B", size=11, family="Plus Jakarta Sans"),
            ),
            xaxis=dict(
                title=f"PC1 ({pc1_v:.1f}% Varians)",
                showgrid=True,
                gridcolor="#1F1D18",
                tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono"),
            ),
            yaxis=dict(
                title=f"PC2 ({pc2_v:.1f}% Varians)",
                showgrid=True,
                gridcolor="#1F1D18",
                tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono"),
            ),
            hoverlabel=dict(
                bgcolor="#141310",
                bordercolor="#4A3E24",
                font=dict(color="#F5F2EB", family="JetBrains Mono", size=12),
            ),
        )
        st.plotly_chart(fig_pca, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    ev_col1, ev_col2, ev_col3 = st.columns([1, 1, 1.15])
    with ev_col1:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["an_chart_eval"]}</div>', unsafe_allow_html=True)
        fig_eval = make_subplots(specs=[[{"secondary_y": True}]])
        fig_eval.add_trace(
            go.Scatter(
                x=eval_metrics["k_range"],
                y=eval_metrics["inertias"],
                name="Inertia (WCSS)",
                mode="lines+markers",
                line=dict(color="#C9A24D", width=2.5),
                marker=dict(size=6, color="#C9A24D"),
            ),
            secondary_y=False,
        )
        fig_eval.add_trace(
            go.Scatter(
                x=eval_metrics["k_range"],
                y=eval_metrics["sil_scores"],
                name="Silhouette",
                mode="lines+markers",
                line=dict(color="#E07A5F", width=2, dash="dot"),
                marker=dict(size=5, color="#E07A5F"),
            ),
            secondary_y=True,
        )
        fig_eval.add_vline(x=4, line_width=1.5, line_dash="dash", line_color="#C9A24D")
        fig_eval.update_layout(
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            margin=dict(l=14, r=14, t=42, b=16),
            height=330,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color="#9E978B", size=10)),
            xaxis=dict(title="Jumlah Klaster (K)", dtick=1, showgrid=False, tickfont=dict(color="#9E978B", size=10, family="JetBrains Mono")),
            yaxis=dict(
                title="Inertia",
                title_font=dict(color="#C9A24D", size=10.5),
                showgrid=True,
                gridcolor="#1F1D18",
                tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono"),
            ),
            yaxis2=dict(
                title="Silhouette",
                title_font=dict(color="#E07A5F", size=10.5),
                showgrid=False,
                tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono"),
            ),
            hoverlabel=dict(
                bgcolor="#141310",
                bordercolor="#4A3E24",
                font=dict(color="#F5F2EB", family="JetBrains Mono", size=12),
            ),
        )
        st.plotly_chart(fig_eval, use_container_width=True, config={"displayModeBar": False})

    with ev_col2:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["an_chart_var"]}</div>', unsafe_allow_html=True)
        n_comp_plot = len(eval_metrics["var_ratio"])
        comp_labels = [f"PC{i + 1}" for i in range(n_comp_plot)]
        ind_var = [v * 100.0 for v in eval_metrics["var_ratio"]]
        cum_var = [v * 100.0 for v in eval_metrics["cum_var"]]
        bar_cols_var = ["#C9A24D" if i < eval_metrics["n_pca_85"] else "rgba(201, 162, 77, 0.25)" for i in range(n_comp_plot)]

        fig_var = go.Figure()
        fig_var.add_trace(go.Bar(x=comp_labels, y=ind_var, name="Individu (%)", marker_color=bar_cols_var))
        fig_var.add_trace(
            go.Scatter(
                x=comp_labels,
                y=cum_var,
                name="Kumulatif (%)",
                mode="lines+markers",
                line=dict(color="#F5F2EB", width=2),
                marker=dict(size=5, color="#F5F2EB"),
            )
        )
        fig_var.add_hline(y=85, line_width=1.2, line_dash="dash", line_color="#E07A5F")
        fig_var.update_layout(
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            margin=dict(l=14, r=14, t=42, b=16),
            height=330,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color="#9E978B", size=10)),
            xaxis=dict(showgrid=False, tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono")),
            yaxis=dict(
                title="Varians (%)",
                showgrid=True,
                gridcolor="#1F1D18",
                range=[0, 105],
                tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono"),
            ),
            hoverlabel=dict(
                bgcolor="#141310",
                bordercolor="#4A3E24",
                font=dict(color="#F5F2EB", family="JetBrains Mono", size=12),
            ),
        )
        st.plotly_chart(fig_var, use_container_width=True, config={"displayModeBar": False})

    with ev_col3:
        st.markdown(f'<div class="section-title" style="margin-bottom:8px;">{T["an_chart_load"]}</div>', unsafe_allow_html=True)
        top_ld = eval_metrics["top_loadings"]
        fig_load = go.Figure()
        fig_load.add_trace(
            go.Bar(
                y=top_ld["feature"],
                x=top_ld["PC1"],
                name="PC1",
                orientation="h",
                marker_color="#C9A24D",
                hovertemplate="<b>%{y}</b><br>PC1 Loading: %{x:.3f}<extra></extra>",
            )
        )
        fig_load.add_trace(
            go.Bar(
                y=top_ld["feature"],
                x=top_ld["PC2"],
                name="PC2",
                orientation="h",
                marker_color="#E07A5F",
                hovertemplate="<b>%{y}</b><br>PC2 Loading: %{x:.3f}<extra></extra>",
            )
        )
        fig_load.add_vline(x=0, line_width=1.2, line_color="#5C5343")
        fig_load.update_layout(
            barmode="group",
            paper_bgcolor="#141310",
            plot_bgcolor="#141310",
            margin=dict(l=14, r=14, t=42, b=16),
            height=330,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color="#9E978B", size=10)),
            xaxis=dict(
                title="Loading Factor",
                showgrid=True,
                gridcolor="#1F1D18",
                zeroline=False,
                tickfont=dict(color="#9E978B", size=9.5, family="JetBrains Mono"),
            ),
            yaxis=dict(showgrid=False, tickfont=dict(color="#F5F2EB", size=9.5, family="JetBrains Mono")),
            hoverlabel=dict(
                bgcolor="#141310",
                bordercolor="#4A3E24",
                font=dict(color="#F5F2EB", family="JetBrains Mono", size=12),
            ),
        )
        st.plotly_chart(fig_load, use_container_width=True, config={"displayModeBar": False})

    st.markdown(
        f'<div class="analysis-grid">'
        f'<div class="analysis-step"><div class="analysis-step-num">{T["an_s1_num"]}</div><div class="analysis-step-title">{T["an_s1_title"]}</div><div class="analysis-step-body">{T["an_s1_body"]}</div></div>'
        f'<div class="analysis-step"><div class="analysis-step-num">{T["an_s2_num"]}</div><div class="analysis-step-title">{T["an_s2_title"]}</div><div class="analysis-step-body">{T["an_s2_body"]}</div></div>'
        f'<div class="analysis-step"><div class="analysis-step-num">{T["an_s3_num"]}</div><div class="analysis-step-title">{T["an_s3_title"]}</div><div class="analysis-step-body">{T["an_s3_body"]}</div></div>'
        f'<div class="analysis-step"><div class="analysis-step-num">{T["an_s4_num"]}</div><div class="analysis-step-title">{T["an_s4_title"]}</div><div class="analysis-step-body">{T["an_s4_body"]}</div></div>'
        f"</div>",
        unsafe_allow_html=True,
    )
