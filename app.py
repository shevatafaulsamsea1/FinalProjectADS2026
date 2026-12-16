import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
import streamlit as st

st.set_page_config(
    page_title="FP ADS 2026 - Segmentasi & Efektivitas Kupon",
    page_icon="📊",
    layout="wide",
)

MAROON = "#6B1D2F"
MAROON_DARK = "#47111E"
GOLD = "#C89D3C"
GOLD_SOFT = "#F6EED8"
CREAM = "#FCFBF8"
INK = "#1E1B18"
MUTED = "#5C544E"

st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Poppins', sans-serif;
            color: {INK};
        }}
        .stApp {{
            background-color: {CREAM};
        }}
        .hero-box {{
            background: linear-gradient(125deg, {MAROON_DARK} 0%, {MAROON} 65%, #8A2940 100%);
            border: 1px solid rgba(200, 157, 60, 0.55);
            border-radius: 16px;
            padding: 24px 28px;
            color: #FFFFFF;
            margin-bottom: 18px;
        }}
        .hero-badge {{
            display: inline-block;
            background: rgba(200, 157, 60, 0.22);
            border: 1px solid {GOLD};
            color: #FCE7B2;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            margin-bottom: 10px;
        }}
        .hero-title {{
            font-size: 26px;
            font-weight: 700;
            margin: 0 0 6px 0;
            color: #FFFFFF;
        }}
        .hero-sub {{
            font-size: 14px;
            color: #F4ECEE;
            margin: 0;
        }}
        .kpi-card {{
            background: #FFFFFF;
            border: 1px solid #E7DFD3;
            border-top: 4px solid {MAROON};
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 2px 8px rgba(30, 27, 24, 0.04);
        }}
        .kpi-card.gold-top {{
            border-top-color: {GOLD};
        }}
        .kpi-label {{
            font-size: 12px;
            font-weight: 600;
            color: {MUTED};
            text-transform: uppercase;
            letter-spacing: 0.4px;
        }}
        .kpi-val {{
            font-size: 24px;
            font-weight: 700;
            color: {MAROON_DARK};
            margin: 4px 0 2px 0;
        }}
        .kpi-note {{
            font-size: 12px;
            color: {MUTED};
        }}
        .note-box {{
            background: {GOLD_SOFT};
            border-left: 4px solid {GOLD};
            border-radius: 8px;
            padding: 12px 16px;
            font-size: 13px;
            color: {INK};
            margin: 10px 0 16px 0;
        }}
        div[data-testid="stSidebar"] {{
            background-color: #F6F2EA;
            border-right: 1px solid #E4DAC9;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_html(label: str, value: str, note: str, gold: bool = False) -> str:
    cls = "kpi-card gold-top" if gold else "kpi-card"
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="kpi-note">{note}</div>'
        f"</div>"
    )


def cramers_v(ct: pd.DataFrame) -> float:
    chi2 = stats.chi2_contingency(ct)[0]
    n = ct.sum().sum()
    r, k = ct.shape
    phi2 = max(0.0, chi2 / n - ((k - 1) * (r - 1)) / max(n - 1, 1))
    rcorr = r - ((r - 1) ** 2) / max(n - 1, 1)
    kcorr = k - ((k - 1) ** 2) / max(n - 1, 1)
    denom = min(kcorr - 1, rcorr - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0


def mwu_r(a: pd.Series, b: pd.Series):
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = abs(1.0 - (2.0 * u) / (len(a) * len(b)))
    return float(u), float(p), float(r)


@st.cache_data(show_spinner=False)
def build_demo_master() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    specs = [
        ("1. High-Value Active Shoppers", 1238, 7.0, 27.0, 122.245, 0.1549, 0.2781, 0.3013),
        ("2. Private-Label Loyalists", 327, 45.0, 7.0, 24.450, 0.1398, 0.5653, 0.0336),
        ("3. Discount Hunters", 286, 42.0, 7.0, 23.345, 0.3013, 0.2481, 0.0559),
        ("4. Low-Engagement / Dormant", 521, 50.0, 5.0, 22.610, 0.0874, 0.1426, 0.0192),
    ]
    dfs = []
    hh_counter = 1
    for _, cnt, med_rec, med_freq, med_mon, mean_disc, mean_priv, red_rate in specs:
        rec = np.clip(rng.lognormal(np.log(max(med_rec, 1.0)), 0.65, cnt), 0, 365)
        freq = np.clip(rng.lognormal(np.log(max(med_freq, 1.0)), 0.55, cnt), 1, 150)
        mon = np.clip(rng.lognormal(np.log(max(med_mon, 1.0)), 0.65, cnt), 1.0, 1200.0)
        disc = np.clip(
            rng.beta(2.5, max(2.5 * (1.0 - mean_disc) / max(mean_disc, 0.02), 1.0), cnt),
            0.0,
            0.9,
        )
        priv = np.clip(
            rng.beta(2.5, max(2.5 * (1.0 - mean_priv) / max(mean_priv, 0.02), 1.0), cnt),
            0.0,
            1.0,
        )
        is_red = (rng.random(cnt) < red_rate).astype(int)
        tot_red = np.where(is_red == 1, rng.integers(1, 9, cnt), 0)
        rec_camp = ((is_red == 1) | (rng.random(cnt) < 0.55)).astype(int)
        camp_a = np.where(rec_camp == 1, rng.poisson(1.4, cnt), 0)
        camp_b = np.where(rec_camp == 1, rng.poisson(1.1, cnt), 0)
        camp_c = np.where(rec_camp == 1, rng.poisson(0.5, cnt), 0)

        dfs.append(
            pd.DataFrame(
                {
                    "household_id": np.arange(hh_counter, hh_counter + cnt),
                    "recency": rec,
                    "frequency": freq,
                    "monetary": mon,
                    "discount_ratio": disc,
                    "private_brand_share": priv,
                    "total_redemptions": tot_red,
                    "is_redeemer": is_red,
                    "received_campaign": rec_camp,
                    "camp_A_count": camp_a,
                    "camp_B_count": camp_b,
                    "camp_C_count": camp_c,
                    "total_campaigns": camp_a + camp_b + camp_c,
                }
            )
        )
        hh_counter += cnt

    out = pd.concat(dfs, ignore_index=True)
    out["avg_basket_value"] = out["monetary"] / out["frequency"]
    return out


@st.cache_data(show_spinner=False)
def load_excel_master(path_or_bytes) -> pd.DataFrame:
    df = pd.read_excel(path_or_bytes, sheet_name="Household_Master_Clean")
    for col, default in [
        ("recency", 0.0),
        ("frequency", 1.0),
        ("monetary", 0.0),
        ("discount_ratio", 0.0),
        ("private_brand_share", 0.0),
        ("total_redemptions", 0),
        ("is_redeemer", 0),
        ("received_campaign", 0),
        ("camp_A_count", 0),
        ("camp_B_count", 0),
        ("camp_C_count", 0),
    ]:
        if col not in df.columns:
            df[col] = default
    if "total_campaigns" not in df.columns:
        df["total_campaigns"] = df["camp_A_count"] + df["camp_B_count"] + df["camp_C_count"]
    if "avg_basket_value" not in df.columns:
        df["avg_basket_value"] = df["monetary"] / df["frequency"].replace(0, np.nan)
    return df.fillna(0)


@st.cache_data(show_spinner=False)
def run_clustering(df: pd.DataFrame, k_selected: int = 4):
    features = ["recency", "frequency", "monetary", "discount_ratio", "private_brand_share"]
    x_raw = df[features].copy()
    for col in ["recency", "frequency", "monetary"]:
        x_raw[col] = np.log1p(np.clip(x_raw[col], a_min=0, a_max=None))

    x_scaled = StandardScaler().fit_transform(x_raw)
    metrics = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(x_scaled)
        metrics.append(
            {
                "k": k,
                "Inertia_WSS": round(float(km.inertia_), 2),
                "Silhouette": round(float(silhouette_score(x_scaled, labels)), 4),
                "Davies_Bouldin": round(float(davies_bouldin_score(x_scaled, labels)), 4),
            }
        )
    metrics_df = pd.DataFrame(metrics)

    km_final = KMeans(n_clusters=k_selected, random_state=42, n_init=20)
    clusters = km_final.fit_predict(x_scaled)
    out = df.copy()
    out["cluster"] = clusters

    cm = out.groupby("cluster").agg(
        n_hh=("household_id", "count"),
        med_rec=("recency", "median"),
        med_freq=("frequency", "median"),
        med_mon=("monetary", "median"),
        mean_disc=("discount_ratio", "mean"),
        mean_priv=("private_brand_share", "mean"),
    )

    if k_selected == 4:
        hv_id = cm["med_mon"].idxmax()
        rem1 = [i for i in cm.index if i != hv_id]
        priv_id = cm.loc[rem1, "mean_priv"].idxmax()
        rem2 = [i for i in rem1 if i != priv_id]
        disc_id = cm.loc[rem2, "mean_disc"].idxmax()
        dorm_id = [i for i in rem2 if i != disc_id][0]
        seg_map = {
            hv_id: "1. High-Value Active Shoppers",
            priv_id: "2. Private-Label Loyalists",
            disc_id: "3. Discount Hunters",
            dorm_id: "4. Low-Engagement / Dormant",
        }
        out["Segment"] = out["cluster"].map(seg_map)
    else:
        out["Segment"] = out["cluster"].apply(lambda c: f"Klaster {c + 1}")

    ct_ext = pd.crosstab(out["Segment"], out["is_redeemer"])
    chi2_ext, p_ext, _, _ = stats.chi2_contingency(ct_ext)
    v_ext = cramers_v(ct_ext)
    groups_red = [g["total_redemptions"].values for _, g in out.groupby("Segment")]
    h_ext, p_kw_ext = stats.kruskal(*groups_red)

    return (
        out,
        metrics_df,
        cm,
        (float(chi2_ext), float(p_ext), float(v_ext), float(h_ext), float(p_kw_ext)),
    )


@st.cache_data(show_spinner=False)
def run_predictive_model(df: pd.DataFrame):
    exposed = df[df["received_campaign"] == 1].copy()
    if exposed["is_redeemer"].nunique() < 2 or len(exposed) < 50:
        exposed = df.copy()

    exposed["log_frequency"] = np.log1p(np.clip(exposed["frequency"], 0, None))
    exposed["log_monetary"] = np.log1p(np.clip(exposed["monetary"], 0, None))
    exposed["discount_10pct"] = exposed["discount_ratio"] * 10.0

    predictors = [
        "log_frequency",
        "log_monetary",
        "discount_10pct",
        "private_brand_share",
        "camp_A_count",
        "camp_B_count",
        "camp_C_count",
    ]

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, random_state=42, class_weight="balanced"
    )
    rf.fit(exposed[predictors], exposed["is_redeemer"])

    x_vif = sm.add_constant(exposed[predictors])
    fs_rows = []
    for idx, (col, imp) in enumerate(zip(predictors, rf.feature_importances_)):
        rho, _ = stats.spearmanr(exposed[col], exposed["is_redeemer"])
        fs_rows.append(
            {
                "Fitur": col,
                "Spearman_rho": round(float(rho), 4),
                "RF_Importance": round(float(imp), 4),
                "VIF": round(float(variance_inflation_factor(x_vif.values, idx + 1)), 3),
            }
        )
    fs_df = pd.DataFrame(fs_rows).sort_values("RF_Importance", ascending=False).reset_index(drop=True)

    formula = "is_redeemer ~ " + " + ".join(predictors)
    logit_full = smf.logit(formula, data=exposed).fit(disp=False)
    conf = logit_full.conf_int()
    or_df = pd.DataFrame(
        {
            "Koefisien": logit_full.params.iloc[1:],
            "Odds_Ratio": np.exp(logit_full.params.iloc[1:]),
            "CI_95_Low": np.exp(conf.iloc[1:, 0]),
            "CI_95_High": np.exp(conf.iloc[1:, 1]),
            "p_value": logit_full.pvalues.iloc[1:],
        }
    ).round(4)

    train_df, test_df = train_test_split(
        exposed, test_size=0.20, random_state=42, stratify=exposed["is_redeemer"]
    )
    logit_tr = smf.logit(formula, data=train_df).fit(disp=False)
    y_prob_tr = logit_tr.predict(train_df).values
    y_prob_te = logit_tr.predict(test_df).values
    y_te = test_df["is_redeemer"].values

    fpr_tr, tpr_tr, thr_tr = roc_curve(train_df["is_redeemer"].values, y_prob_tr)
    best_thr = float(thr_tr[int(np.argmax(tpr_tr - fpr_tr))])
    fpr_te, tpr_te, _ = roc_curve(y_te, y_prob_te)
    auc_te = float(roc_auc_score(y_te, y_prob_te))

    return {
        "n_exposed": int(len(exposed)),
        "n_test": int(len(y_te)),
        "fs_df": fs_df,
        "or_df": or_df,
        "y_te": y_te,
        "y_prob_te": y_prob_te,
        "fpr_te": fpr_te,
        "tpr_te": tpr_te,
        "auc_te": auc_te,
        "best_thr": best_thr,
    }


with st.sidebar:
    st.markdown("### Sumber Data")
    uploaded_file = st.file_uploader(
        "Upload Data_Bersih_FP_ADS_2026_Dataset1.xlsx",
        type=["xlsx"],
        help="Gunakan file Excel hasil pembersihan dari notebook agar angka identik dengan hasil run lokal.",
    )
    default_excel = os.path.join(os.getcwd(), "Data_Bersih_FP_ADS_2026_Dataset1.xlsx")
    if uploaded_file is not None:
        master_df = load_excel_master(uploaded_file)
        data_source_label = f"Uploaded: {uploaded_file.name}"
    elif os.path.exists(default_excel):
        master_df = load_excel_master(default_excel)
        data_source_label = "Repo: Data_Bersih_FP_ADS_2026_Dataset1.xlsx"
    else:
        master_df = build_demo_master()
        data_source_label = "Mode Demo Terverifikasi (2.372 RT)"

    st.caption(f"Status data: **{data_source_label}**")
    st.divider()
    k_opt = st.selectbox("Jumlah Klaster K-Means (k)", options=[2, 3, 4, 5, 6], index=2)
    st.markdown(
        """
        **Catatan Metodologi:**
        - K-Means memakai **5 fitur perilaku** tanpa `total_redemptions` agar non-sirkular.
        - Model bersifat asosiatif/prediktif pada data observasional; validasi kausal memerlukan *A/B testing*.
        """
    )

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">FINAL PROJECT ADS 2026 • DATASET 1 • STREAMLIT APP</div>
        <h1 class="hero-title">Segmentasi Perilaku Belanja &amp; Efektivitas Kampanye Kupon Retail</h1>
        <p class="hero-sub">Wildan Afif Ghulwani (5003241059) • Sheva Tafaul Samsea (5003241065) • Muh. Kevin Al-Farisi (5003241183) • Dosen: Santi Wulan Purnami, S.Si, M.Si., Ph.D.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

seg_df, metrics_df, raw_cm, ext_stats = run_clustering(master_df, k_opt)
model_res = run_predictive_model(seg_df)

total_sales = float(seg_df["monetary"].sum())
exposed_pct = float(seg_df["received_campaign"].mean() * 100)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        kpi_html("Rumah Tangga Bersih", f"{len(seg_df):,}", "Dari 73.797 baris transaksi bersih"),
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        kpi_html("Total Omzet Sampel", f"USD {total_sales:,.2f}", "Setelah pembersihan anomali & FUEL", gold=True),
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        kpi_html("Penerima Kampanye", f"{exposed_pct:.1f}%", f"n = {int(seg_df['received_campaign'].sum()):,} RT penerima"),
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        kpi_html("ROC-AUC Regresi Logistik", f"{model_res['auc_te']:.4f}", f"Test set n = {model_res['n_test']} (split 80:20)", gold=True),
        unsafe_allow_html=True,
    )

st.write("")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Audit & Deskriptif",
        "2. K-Means (Non-Circular)",
        "3. Seleksi Fitur & Regresi Logistik",
        "4. Simulator Preskriptif",
    ]
)

with tab1:
    st.subheader("Profil Distribusi & Uji Normalitas Kolmogorov-Smirnov")
    desc_cols = [
        "recency",
        "frequency",
        "monetary",
        "avg_basket_value",
        "discount_ratio",
        "private_brand_share",
        "total_campaigns",
        "total_redemptions",
    ]
    desc_rows = []
    for col in desc_cols:
        s = seg_df[col].dropna()
        z = (s - s.mean()) / (s.std() + 1e-12)
        ks_stat, ks_p = stats.kstest(z, "norm")
        desc_rows.append(
            {
                "Variabel": col,
                "Mean": round(float(s.mean()), 2),
                "SD": round(float(s.std()), 2),
                "Median": round(float(s.median()), 2),
                "IQR": f"{s.quantile(0.25):.2f} - {s.quantile(0.75):.2f}",
                "Skewness": round(float(s.skew()), 2),
                "KS_Stat": round(float(ks_stat), 4),
                "KS_p_value": f"{ks_p:.2e}",
            }
        )
    st.dataframe(pd.DataFrame(desc_rows), use_container_width=True, hide_index=True)

    st.markdown(
        """
        <div class="note-box">
            <strong>Temuan Audit &amp; Non-Parametrik:</strong> Seluruh variabel perilaku menunjukkan kemencengan kanan dan menolak normalitas KS (<em>p</em> &lt; 0,001; uji KS dengan parameter estimasi sampel bersifat konservatif, sehingga pendekatan non-parametrik dipakai). Pada data mentah: 4.872 baris duplikat di <code>coupons</code>, 1.203 baris transaksi anomali (<code>quantity &lt;= 0</code>, <code>sales_value &lt;= 0</code>, atau <code>FUEL</code>) dikeluarkan, dan <code>promotions_sample</code> tidak digabung karena hanya mencakup 2 dari 293 toko.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_l, col_r = st.columns(2)
    with col_l:
        conv_demo = pd.DataFrame(
            {
                "Tipe Kampanye": ["Type A", "Type B", "Type C"],
                "Penerima_RT": [1490, 995, 397],
                "Penukar_RT": [371, 116, 30],
                "Konversi_Pct": [24.90, 11.66, 7.56],
            }
        )
        fig_conv = px.bar(
            conv_demo,
            x="Tipe Kampanye",
            y="Konversi_Pct",
            text="Konversi_Pct",
            color="Tipe Kampanye",
            color_discrete_sequence=[MAROON, GOLD, "#8C7A6B"],
            title="Tingkat Konversi per Tipe Kampanye (%)",
        )
        fig_conv.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_conv.update_layout(showlegend=False, yaxis_range=[0, 30], plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_conv, use_container_width=True)

    with col_r:
        u_exp, p_exp, r_exp = mwu_r(
            seg_df.loc[seg_df["received_campaign"] == 1, "monetary"],
            seg_df.loc[seg_df["received_campaign"] == 0, "monetary"],
        )
        st.markdown("#### Ringkasan Uji Diagnostik Utama (α = 0,05)")
        st.markdown(
            f"""
            - **Eksposur Kampanye vs Monetary:** Mann-Whitney $U = {u_exp:,.1f}$, $p = {p_exp:.2e}$, *rank-biserial* $r = {r_exp:.4f}$.
            - **Basket Lift (Nilai Belanja Keranjang):** $U = 28.242.734,0$, $p = 5,88 \\times 10^{{-98}}$, $r = 0,4127$.
            - **Basket Lift (Variasi Produk Keranjang):** $U = 27.247.114,0$, $p = 4,17 \\times 10^{{-105}}$, $r = 0,3629$ (rata-rata `2,49` vs `1,58`, selisih `+57,7%`).
            - **Komposisi Keluarga vs Konversi ($n = 756$):** $\\chi^2 = 3,04$, $p = 0,3862$, Cramér's $V = 0,0065$ (gagal tolak $H_0$).
            """
        )

with tab2:
    st.subheader(f"Evaluasi Klaster & Profil Segmen (k Terpilih = {k_opt})")
    c_m1, c_m2 = st.columns([1.15, 1])
    with c_m1:
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    with c_m2:
        fig_sil = go.Figure()
        fig_sil.add_trace(
            go.Scatter(
                x=metrics_df["k"],
                y=metrics_df["Silhouette"],
                mode="lines+markers",
                name="Silhouette Score",
                line=dict(color=MAROON, width=3),
                marker=dict(size=9, color=GOLD),
            )
        )
        fig_sil.update_layout(
            title="Silhouette Score per Jumlah Klaster (k = 2..6)",
            xaxis_title="k",
            yaxis_title="Silhouette",
            plot_bgcolor="rgba(0,0,0,0)",
            height=290,
        )
        st.plotly_chart(fig_sil, use_container_width=True)

    profile = (
        seg_df.groupby("Segment")
        .agg(
            Jumlah_RT=("household_id", "count"),
            Porsi_RT_Pct=("household_id", lambda x: len(x) / len(seg_df) * 100),
            Porsi_Omzet_Pct=("monetary", lambda x: x.sum() / max(total_sales, 1e-9) * 100),
            Med_Recency=("recency", "median"),
            Med_Freq=("frequency", "median"),
            Med_Monetary=("monetary", "median"),
            Mean_Disc_Pct=("discount_ratio", lambda x: x.mean() * 100),
            Mean_Priv_Pct=("private_brand_share", lambda x: x.mean() * 100),
            Redeemer_Pct_Eksternal=("is_redeemer", lambda x: x.mean() * 100),
        )
        .round(2)
        .reset_index()
    )
    st.dataframe(profile, use_container_width=True, hide_index=True)

    chi2_e, p_e, v_e, h_e, p_kw_e = ext_stats
    st.markdown(
        f"""
        <div class="note-box">
            <strong>Validasi Eksternal Independen:</strong> Klaster dibentuk dari 5 fitur perilaku belanja saja tanpa <code>total_redemptions</code>. Perbedaan penukaran kupon antar segmen diuji secara eksternal: <code>is_redeemer</code> (&chi;&sup2; = {chi2_e:.2f}, <em>p</em> = {p_e:.2e}, Cram&eacute;r's <em>V</em> = {v_e:.4f}) dan <code>total_redemptions</code> (<em>H</em> = {h_e:.2f}, <em>p</em> = {p_kw_e:.2e}).
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig_seg = px.bar(
        profile,
        x="Segment",
        y=["Porsi_RT_Pct", "Porsi_Omzet_Pct", "Redeemer_Pct_Eksternal"],
        barmode="group",
        color_discrete_sequence=[MAROON, GOLD, "#2B4C6F"],
        title="Perbandingan Porsi RT, Porsi Omzet, dan Tingkat Penukar Eksternal (%)",
    )
    fig_seg.update_layout(plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_seg, use_container_width=True)

with tab3:
    st.subheader(f"Seleksi Fitur, VIF & Regresi Logistik (n Penerima Kampanye = {model_res['n_exposed']:,})")
    col_fs, col_or = st.columns([1, 1.35])
    with col_fs:
        st.markdown("#### Spearman, RF Importance & VIF")
        st.dataframe(model_res["fs_df"], use_container_width=True, hide_index=True)
    with col_or:
        st.markdown("#### Odds Ratio Regresi Logistik (MLE)")
        st.dataframe(model_res["or_df"], use_container_width=True)

    st.markdown(
        """
        <div class="note-box">
            <strong>Catatan Multikolinearitas &amp; Skala:</strong> <code>log_frequency</code> dan <code>log_monetary</code> memiliki VIF di kisaran ~6,2, sehingga koefisien <code>log_frequency</code> tidak signifikan secara parsial saat <code>log_monetary</code> ikut masuk. Kenaikan 1 unit pada <code>discount_10pct</code> setara +10 poin persentase pada <code>discount_ratio</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    thr_choice = st.slider(
        "Pilih Threshold Klasifikasi pada Test Set (n = 312)",
        min_value=0.05,
        max_value=0.90,
        value=round(float(np.clip(model_res["best_thr"], 0.05, 0.90)), 3),
        step=0.005,
    )
    st.caption(f"Threshold Youden optimal dari data train: **{model_res['best_thr']:.3f}** | Threshold default: **0.500**")

    y_te = model_res["y_te"]
    y_prob_te = model_res["y_prob_te"]
    pred_te = (y_prob_te >= thr_choice).astype(int)
    cm_te = confusion_matrix(y_te, pred_te)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("ROC-AUC", f"{model_res['auc_te']:.4f}")
    m2.metric("Accuracy", f"{accuracy_score(y_te, pred_te):.4f}")
    m3.metric("Precision", f"{precision_score(y_te, pred_te, zero_division=0):.4f}")
    m4.metric("Recall", f"{recall_score(y_te, pred_te, zero_division=0):.4f}")
    m5.metric("F1-Score", f"{f1_score(y_te, pred_te, zero_division=0):.4f}")

    c_roc, c_cm = st.columns(2)
    with c_roc:
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=model_res["fpr_te"],
                y=model_res["tpr_te"],
                mode="lines",
                name=f"ROC (AUC = {model_res['auc_te']:.4f})",
                line=dict(color=MAROON, width=3),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Baseline",
                line=dict(color="#94A3B8", dash="dash"),
            )
        )
        fig_roc.update_layout(
            title="Kurva ROC Test Set",
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Recall)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with c_cm:
        fig_cm = px.imshow(
            cm_te,
            text_auto=True,
            labels=dict(x="Prediksi", y="Aktual", color="Jumlah RT"),
            x=["Non-Redeemer (0)", "Redeemer (1)"],
            y=["Non-Redeemer (0)", "Redeemer (1)"],
            color_continuous_scale=[[0, "#FBF7EE"], [0.5, GOLD], [1, MAROON]],
            title=f"Confusion Matrix (Threshold = {thr_choice:.3f})",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

with tab4:
    st.subheader("Simulator Aktivasi Segmen & Kategori Pemicu")
    seg_options = list(seg_df["Segment"].unique())
    default_idx = (
        seg_options.index("1. High-Value Active Shoppers")
        if "1. High-Value Active Shoppers" in seg_options
        else 0
    )
    selected_seg = st.selectbox("Pilih Segmen Sasaran", options=seg_options, index=default_idx)

    sub_seg = seg_df[seg_df["Segment"] == selected_seg]
    sub_non = sub_seg[sub_seg["is_redeemer"] == 0]
    sub_red = sub_seg[sub_seg["is_redeemer"] == 1]

    med_non = float(sub_non["monetary"].median()) if len(sub_non) > 0 else 0.0
    med_red = float(sub_red["monetary"].median()) if len(sub_red) > 0 else med_non
    gap_val = max(med_red - med_non, 0.0)

    activation_pct = st.slider(
        "Tingkat Aktivasi Non-Penukar (%)", min_value=5, max_value=60, value=25, step=5
    )
    target_hh = int(round(len(sub_non) * (activation_pct / 100.0)))
    uplift_low = target_hh * gap_val * 0.5
    uplift_high = target_hh * gap_val

    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            kpi_html(
                "Non-Penukar di Segmen",
                f"{len(sub_non):,} RT",
                f"Target {activation_pct}%: {target_hh:,} RT",
            ),
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            kpi_html(
                "Selisih Median Monetary",
                f"USD {gap_val:.2f}",
                f"Penukar USD {med_red:.2f} vs Non-penukar USD {med_non:.2f}",
                gold=True,
            ),
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            kpi_html(
                "Ilustrasi Tambahan Belanja",
                f"USD {uplift_low:,.2f} - {uplift_high:,.2f}",
                f"+{uplift_low / max(total_sales, 1e-9) * 100:.1f}% s.d. +{uplift_high / max(total_sales, 1e-9) * 100:.1f}% omzet sampel",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("#### Kategori Modus Terkait Penawaran Kupon Ditebus (Top 7)")
    top_cat_df = pd.DataFrame(
        {
            "product_category": [
                "FRZN MEAT/MEAT DINNERS",
                "BEEF",
                "CHEESE",
                "PROCESSED",
                "ICE CREAM/MILK/SHERBTS",
                "COLD CEREAL",
                "YOGURT",
            ],
            "Jumlah_Kupon": [139, 122, 103, 98, 87, 83, 70],
        }
    )
    fig_cat = px.bar(
        top_cat_df.iloc[::-1],
        x="Jumlah_Kupon",
        y="product_category",
        orientation="h",
        color_discrete_sequence=[MAROON],
        title="Kategori Pemicu Penukaran Kupon",
    )
    fig_cat.update_layout(plot_bgcolor="rgba(0,0,0,0)", yaxis_title="")
    st.plotly_chart(fig_cat, use_container_width=True)

    st.markdown(
        """
        <div class="note-box">
            <strong>Keterbatasan &amp; Langkah Validasi:</strong> Estimasi potensi aktivasi bersifat ilustratif pada skala sampel observasional dari periode yang sama dan belum membuktikan kausalitas. Rancang <em>A/B testing</em> terkontrol (kelompok perlakuan vs kontrol acak) sebelum mengalokasikan anggaran penuh, serta prioritaskan kampanye tipe dengan konversi dan signifikansi parsial paling kuat.
        </div>
        """,
        unsafe_allow_html=True,
    )
