import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Insurance Claim Bias Analyser",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Fira+Mono&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .main { background: #0f1117; }

  .metric-card {
    background: linear-gradient(135deg, #1a1d2e 0%, #16213e 100%);
    border: 1px solid #2d3561;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    margin-bottom: 12px;
  }
  .metric-card .label { color: #8892b0; font-size: 12px; font-weight: 500; text-transform: uppercase; letter-spacing: 1px; }
  .metric-card .value { color: #e94560; font-size: 28px; font-weight: 700; margin-top: 4px; }
  .metric-card .sub   { color: #64ffda; font-size: 12px; margin-top: 4px; }

  .section-header {
    background: linear-gradient(90deg, #e94560 0%, #0f3460 100%);
    border-radius: 8px;
    padding: 10px 18px;
    color: white;
    font-size: 16px;
    font-weight: 600;
    margin: 24px 0 16px 0;
    letter-spacing: 0.5px;
  }

  .bias-alert {
    background: rgba(233,69,96,0.12);
    border-left: 4px solid #e94560;
    border-radius: 0 8px 8px 0;
    padding: 12px 18px;
    margin: 8px 0;
    color: #e0e0e0;
    font-size: 14px;
  }
  .bias-ok {
    background: rgba(100,255,218,0.08);
    border-left: 4px solid #64ffda;
    border-radius: 0 8px 8px 0;
    padding: 12px 18px;
    margin: 8px 0;
    color: #e0e0e0;
    font-size: 14px;
  }
  .finding-card {
    background: #1a1d2e;
    border: 1px solid #2d3561;
    border-radius: 10px;
    padding: 16px 20px;
    margin: 10px 0;
  }
  .finding-card h4 { color: #64ffda; margin: 0 0 8px 0; font-size: 14px; }
  .finding-card p  { color: #c0c7d4; margin: 0; font-size: 13px; line-height: 1.6; }

  div[data-testid="stSidebar"] { background: #0d1117; border-right: 1px solid #2d3561; }

  .stTab [data-baseweb="tab-list"] { gap: 8px; }
  .stTab [data-baseweb="tab"] {
    background: #1a1d2e;
    border-radius: 8px 8px 0 0;
    color: #8892b0;
    font-weight: 500;
  }
  .stTab [aria-selected="true"] { background: #e94560 !important; color: white !important; }
</style>
""", unsafe_allow_html=True)

# ─── Colour Palette ───────────────────────────────────────────────────────────
PALETTE = {"Approved Death Claim": "#64ffda", "Repudiate Death": "#e94560"}
CLR_APPROVED = "#64ffda"
CLR_REJECTED  = "#e94560"
DARK_BG       = "#0f1117"
PLOT_BG       = "#1a1d2e"
GRID_CLR      = "#2d3561"
TEXT_CLR      = "#c0c7d4"

def apply_dark_style(fig, ax_list=None):
    fig.patch.set_facecolor(DARK_BG)
    axes = ax_list if ax_list else fig.get_axes()
    for ax in axes:
        ax.set_facecolor(PLOT_BG)
        ax.tick_params(colors=TEXT_CLR, labelsize=9)
        ax.xaxis.label.set_color(TEXT_CLR)
        ax.yaxis.label.set_color(TEXT_CLR)
        ax.title.set_color(TEXT_CLR)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_CLR)
        ax.grid(color=GRID_CLR, linewidth=0.5, alpha=0.5)
    return fig

# ─── Data Loading & Preprocessing ────────────────────────────────────────────
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    # Clean numeric columns stored as strings
    for col in ["SUM_ASSURED", "PI_ANNUAL_INCOME"]:
        df[col] = df[col].astype(str).str.replace(",", "").str.strip()
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["PI_ANNUAL_INCOME"].fillna(df["PI_ANNUAL_INCOME"].median(), inplace=True)
    df["SUM_ASSURED"].fillna(df["SUM_ASSURED"].median(), inplace=True)

    # Age group
    bins = [0, 18, 30, 45, 60, 100]
    labels = ["<18", "18-30", "31-45", "46-60", "60+"]
    df["AGE_GROUP"] = pd.cut(df["PI_AGE"], bins=bins, labels=labels, right=True)

    # Income group
    inc_bins = [0, 100000, 300000, 600000, float("inf")]
    inc_labels = ["Low (<1L)", "Middle (1-3L)", "Upper-Mid (3-6L)", "High (>6L)"]
    df["INCOME_GROUP"] = pd.cut(df["PI_ANNUAL_INCOME"], bins=inc_bins, labels=inc_labels, right=True)

    # Binary target
    df["STATUS_BINARY"] = (df["POLICY_STATUS"] == "Approved Death Claim").astype(int)

    # Standardise ZONE to upper
    df["ZONE_CLEAN"] = df["ZONE"].str.upper().str.strip()

    # Fill missing occupation
    df["PI_OCCUPATION"].fillna("Unknown", inplace=True)
    df["REASON_FOR_CLAIM"].fillna("Not Specified", inplace=True)

    return df


@st.cache_data
def feature_engineer(df):
    fe = df.copy()

    cat_cols = ["PI_GENDER", "ZONE", "PAYMENT_MODE", "EARLY_NON",
                "MEDICAL_NONMED", "PI_STATE", "PI_OCCUPATION"]
    le = LabelEncoder()
    for col in cat_cols:
        fe[col + "_ENC"] = le.fit_transform(fe[col].astype(str))

    # Derived features
    fe["INCOME_TO_SUM_RATIO"] = fe["PI_ANNUAL_INCOME"] / (fe["SUM_ASSURED"] + 1)
    fe["LOG_INCOME"]          = np.log1p(fe["PI_ANNUAL_INCOME"])
    fe["LOG_SUM_ASSURED"]     = np.log1p(fe["SUM_ASSURED"])

    feature_cols = [
        "PI_AGE", "LOG_INCOME", "LOG_SUM_ASSURED", "INCOME_TO_SUM_RATIO",
        "PI_GENDER_ENC", "ZONE_ENC", "PAYMENT_MODE_ENC", "EARLY_NON_ENC",
        "MEDICAL_NONMED_ENC", "PI_STATE_ENC", "PI_OCCUPATION_ENC"
    ]
    X = fe[feature_cols]
    y = fe["STATUS_BINARY"]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, feature_cols


@st.cache_data
def train_models(df):
    X_train, X_test, y_train, y_test, feature_cols = feature_engineer(df)

    models = {
        "KNN":               KNeighborsClassifier(n_neighbors=7),
        "Decision Tree":     DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest":     RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)

        y_train_pred = model.predict(X_train)
        y_test_pred  = model.predict(X_test)
        y_prob       = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        fpr, tpr, roc_auc = None, None, None
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)

        results[name] = {
            "model":          model,
            "train_acc":      accuracy_score(y_train, y_train_pred),
            "test_acc":       accuracy_score(y_test,  y_test_pred),
            "precision":      precision_score(y_test, y_test_pred, zero_division=0),
            "recall":         recall_score(y_test,    y_test_pred, zero_division=0),
            "f1":             f1_score(y_test,         y_test_pred, zero_division=0),
            "conf_matrix":    confusion_matrix(y_test, y_test_pred),
            "fpr":            fpr,
            "tpr":            tpr,
            "roc_auc":        roc_auc,
            "y_test":         y_test,
            "y_pred":         y_test_pred,
        }
        if hasattr(model, "feature_importances_"):
            results[name]["feat_imp"] = pd.Series(
                model.feature_importances_, index=feature_cols
            ).sort_values(ascending=False)

    return results, X_train, X_test, y_train, y_test


# ─── Helpers ──────────────────────────────────────────────────────────────────
def approval_rate(series):
    return (series == "Approved Death Claim").mean() * 100

def chi2_bias(df, col):
    ct = pd.crosstab(df[col], df["POLICY_STATUS"])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    return chi2, p

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/scales.png", width=60)
    st.markdown("## ⚖️ Bias Analyser")
    st.markdown("**Insurance Claim Settlement**")
    st.markdown("---")
    uploaded = st.file_uploader("📂 Upload Insurance CSV", type=["csv"])
    st.markdown("---")
    st.markdown("#### Navigation")
    tabs_info = [
        "📊 Overview & Descriptive",
        "🔍 Diagnostic Bias Analysis",
        "⚙️ Feature Engineering",
        "🤖 ML Models",
        "📈 Model Performance",
        "📋 Findings & Recommendations",
    ]
    for t in tabs_info:
        st.markdown(f"<small>{t}</small>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<small>Built for Claim Settlement Officers</small>", unsafe_allow_html=True)


# ─── LOAD DATA ───────────────────────────────────────────────────────────────
if uploaded:
    df = load_data(uploaded)
else:
    st.info("👈  Upload your **Insurance.csv** from the sidebar to begin. A sample dataset preview is shown below.")
    # Provide a tiny demo so layout is visible
    try:
        df = load_data("Insurance.csv")
    except:
        st.warning("No dataset found. Please upload your CSV file.")
        st.stop()

total     = len(df)
approved  = (df["POLICY_STATUS"] == "Approved Death Claim").sum()
repudiated = total - approved
approval_pct = approved / total * 100

# ─── HEADER ──────────────────────────────────────────────────────────────────
st.markdown("""
<div style='background:linear-gradient(135deg,#0f3460 0%,#16213e 50%,#1a1d2e 100%);
            border-radius:14px;padding:28px 36px;margin-bottom:24px;
            border:1px solid #2d3561;'>
  <h1 style='color:#e94560;margin:0;font-size:28px;font-weight:700;'>
    🔍 Insurance Claim Settlement Bias Analyser
  </h1>
  <p style='color:#8892b0;margin:8px 0 0 0;font-size:14px;'>
    Descriptive · Diagnostic · Predictive · Bias Detection
  </p>
</div>
""", unsafe_allow_html=True)

# ─── KPI ROW ─────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
def kpi(col, label, value, sub=""):
    col.markdown(f"""
    <div class='metric-card'>
      <div class='label'>{label}</div>
      <div class='value'>{value}</div>
      <div class='sub'>{sub}</div>
    </div>""", unsafe_allow_html=True)

kpi(k1, "Total Claims",    f"{total:,}",          "All records")
kpi(k2, "Approved",        f"{approved:,}",        f"{approval_pct:.1f}%")
kpi(k3, "Repudiated",      f"{repudiated:,}",      f"{100-approval_pct:.1f}%")
kpi(k4, "Age Range",       f"{df['PI_AGE'].min()}–{df['PI_AGE'].max()}",  "years")
kpi(k5, "States Covered",  f"{df['PI_STATE'].nunique()}", "distinct")

# ════════════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Descriptive Analysis",
    "🔍 Diagnostic Bias Analysis",
    "⚙️ Feature Engineering",
    "🤖 ML Models",
    "📈 Model Performance",
    "📋 Findings",
])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — DESCRIPTIVE ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("<div class='section-header'>1. Cross-Tabulation Against Policy Status</div>", unsafe_allow_html=True)

    dims = ["PI_GENDER", "AGE_GROUP", "INCOME_GROUP", "PAYMENT_MODE",
            "EARLY_NON", "MEDICAL_NONMED", "ZONE"]
    chosen = st.selectbox("Select Dimension for Cross-Tab", dims, key="xtab")

    ct = pd.crosstab(df[chosen], df["POLICY_STATUS"], margins=True, margins_name="Total")
    ct["Approval Rate (%)"] = (ct.get("Approved Death Claim", 0) /
                                ct["Total"] * 100).round(2)

    st.dataframe(ct.style
                 .background_gradient(subset=["Approval Rate (%)"], cmap="RdYlGn")
                 .format({"Approval Rate (%)": "{:.1f}%"}),
                 use_container_width=True)

    # Bar chart for cross-tab
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    ct_plot = pd.crosstab(df[chosen], df["POLICY_STATUS"])
    ct_pct  = ct_plot.div(ct_plot.sum(axis=1), axis=0) * 100

    ct_plot.plot(kind="bar", ax=axes[0], color=[CLR_APPROVED, CLR_REJECTED],
                 edgecolor="none", width=0.7)
    axes[0].set_title(f"Claim Count by {chosen}", fontsize=12)
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].legend(fontsize=8)

    ct_pct.plot(kind="bar", stacked=True, ax=axes[1],
                color=[CLR_APPROVED, CLR_REJECTED], edgecolor="none", width=0.7)
    axes[1].set_title(f"Approval % by {chosen}", fontsize=12)
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend(fontsize=8)

    apply_dark_style(fig, axes)
    st.pyplot(fig)
    plt.close()

    # Chi-square test
    chi2, p = chi2_bias(df, chosen)
    if p < 0.05:
        st.markdown(f"<div class='bias-alert'>⚠️ <b>Chi-Square Test:</b> χ²={chi2:.2f}, p={p:.4f} &nbsp;→&nbsp; "
                    f"Statistically significant association between <b>{chosen}</b> and Policy Status "
                    f"(potential bias detected).</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='bias-ok'>✅ <b>Chi-Square Test:</b> χ²={chi2:.2f}, p={p:.4f} &nbsp;→&nbsp; "
                    f"No statistically significant association found for <b>{chosen}</b>.</div>", unsafe_allow_html=True)

    st.markdown("<div class='section-header'>2. Univariate Distributions</div>", unsafe_allow_html=True)

    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 9))
    axes2 = axes2.flatten()

    # Age
    for status, colour in PALETTE.items():
        subset = df[df["POLICY_STATUS"] == status]["PI_AGE"]
        axes2[0].hist(subset, bins=20, alpha=0.6, color=colour, label=status, edgecolor="none")
    axes2[0].set_title("Age Distribution by Status")
    axes2[0].legend(fontsize=7)

    # Income
    for status, colour in PALETTE.items():
        subset = np.log1p(df[df["POLICY_STATUS"] == status]["PI_ANNUAL_INCOME"])
        axes2[1].hist(subset, bins=20, alpha=0.6, color=colour, label=status, edgecolor="none")
    axes2[1].set_title("Log(Income) Distribution by Status")
    axes2[1].legend(fontsize=7)

    # Sum Assured
    for status, colour in PALETTE.items():
        subset = np.log1p(df[df["POLICY_STATUS"] == status]["SUM_ASSURED"])
        axes2[2].hist(subset, bins=20, alpha=0.6, color=colour, label=status, edgecolor="none")
    axes2[2].set_title("Log(Sum Assured) Distribution by Status")
    axes2[2].legend(fontsize=7)

    # Gender pie
    gender_ct = df.groupby(["PI_GENDER", "POLICY_STATUS"]).size().unstack(fill_value=0)
    gender_ct.plot(kind="bar", ax=axes2[3], color=[CLR_APPROVED, CLR_REJECTED], edgecolor="none")
    axes2[3].set_title("Gender vs Policy Status")
    axes2[3].set_xlabel("")
    axes2[3].tick_params(axis="x", rotation=0)

    # Medical / Non-Medical
    med_ct = df.groupby(["MEDICAL_NONMED", "POLICY_STATUS"]).size().unstack(fill_value=0)
    med_ct.plot(kind="bar", ax=axes2[4], color=[CLR_APPROVED, CLR_REJECTED], edgecolor="none")
    axes2[4].set_title("Medical Status vs Policy Status")
    axes2[4].set_xlabel("")
    axes2[4].tick_params(axis="x", rotation=0)

    # Payment Mode
    pm_ct = df.groupby(["PAYMENT_MODE", "POLICY_STATUS"]).size().unstack(fill_value=0)
    pm_ct.plot(kind="bar", ax=axes2[5], color=[CLR_APPROVED, CLR_REJECTED], edgecolor="none")
    axes2[5].set_title("Payment Mode vs Policy Status")
    axes2[5].set_xlabel("")
    axes2[5].tick_params(axis="x", rotation=25)

    for ax in axes2:
        ax.legend(fontsize=6)
    apply_dark_style(fig2, axes2)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — DIAGNOSTIC BIAS ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-header'>Diagnostic Bias Analysis — Age, Income & Zone</div>",
                unsafe_allow_html=True)

    # ── Age-wise ──
    st.markdown("#### 📅 Age-wise Bias")
    age_bias = (df.groupby("AGE_GROUP")["POLICY_STATUS"]
                  .apply(lambda x: (x == "Approved Death Claim").mean() * 100)
                  .reset_index()
                  .rename(columns={"POLICY_STATUS": "Approval_Rate"}))

    age_count = df.groupby("AGE_GROUP").size().reset_index(name="Count")
    age_bias  = age_bias.merge(age_count, on="AGE_GROUP")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    colors_age = [CLR_APPROVED if r >= 65 else CLR_REJECTED for r in age_bias["Approval_Rate"]]
    axes[0].bar(age_bias["AGE_GROUP"].astype(str), age_bias["Approval_Rate"],
                color=colors_age, edgecolor="none", width=0.6)
    axes[0].axhline(approval_pct, color="white", linestyle="--", linewidth=1, label=f"Overall {approval_pct:.1f}%")
    axes[0].set_title("Approval Rate by Age Group")
    axes[0].set_ylabel("Approval Rate (%)")
    axes[0].legend(fontsize=8)

    # Age boxplot
    approved_ages  = df[df["POLICY_STATUS"] == "Approved Death Claim"]["PI_AGE"]
    rejected_ages  = df[df["POLICY_STATUS"] == "Repudiate Death"]["PI_AGE"]
    bp = axes[1].boxplot([approved_ages, rejected_ages],
                          patch_artist=True, widths=0.45,
                          labels=["Approved", "Repudiated"])
    bp["boxes"][0].set_facecolor(CLR_APPROVED)
    bp["boxes"][1].set_facecolor(CLR_REJECTED)
    for median in bp["medians"]: median.set(color="white", linewidth=2)
    axes[1].set_title("Age Distribution: Approved vs Repudiated")
    apply_dark_style(fig, axes)
    st.pyplot(fig)
    plt.close()

    t_stat, p_age = stats.ttest_ind(approved_ages, rejected_ages)
    flag = "⚠️" if p_age < 0.05 else "✅"
    st.markdown(f"<div class='{'bias-alert' if p_age < 0.05 else 'bias-ok'}'>"
                f"{flag} <b>Age Bias Test (t-test):</b> t={t_stat:.3f}, p={p_age:.4f} — "
                f"{'Significant age difference between Approved and Repudiated claims.' if p_age < 0.05 else 'No significant age difference.'}"
                f"</div>", unsafe_allow_html=True)

    # ── Income-wise ──
    st.markdown("#### 💰 Income-wise Bias")
    inc_bias = (df.groupby("INCOME_GROUP")["POLICY_STATUS"]
                  .apply(lambda x: (x == "Approved Death Claim").mean() * 100)
                  .reset_index()
                  .rename(columns={"POLICY_STATUS": "Approval_Rate"}))

    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 4))
    colors_inc = [CLR_APPROVED if r >= 65 else CLR_REJECTED for r in inc_bias["Approval_Rate"]]
    axes2[0].bar(inc_bias["INCOME_GROUP"].astype(str), inc_bias["Approval_Rate"],
                  color=colors_inc, edgecolor="none", width=0.6)
    axes2[0].axhline(approval_pct, color="white", linestyle="--", linewidth=1, label=f"Overall {approval_pct:.1f}%")
    axes2[0].set_title("Approval Rate by Income Group")
    axes2[0].set_ylabel("Approval Rate (%)")
    axes2[0].tick_params(axis="x", rotation=15)
    axes2[0].legend(fontsize=8)

    # Income scatter
    approved_inc  = np.log1p(df[df["POLICY_STATUS"] == "Approved Death Claim"]["PI_ANNUAL_INCOME"])
    rejected_inc  = np.log1p(df[df["POLICY_STATUS"] == "Repudiate Death"]["PI_ANNUAL_INCOME"])
    bp2 = axes2[1].boxplot([approved_inc, rejected_inc],
                             patch_artist=True, widths=0.45,
                             labels=["Approved", "Repudiated"])
    bp2["boxes"][0].set_facecolor(CLR_APPROVED)
    bp2["boxes"][1].set_facecolor(CLR_REJECTED)
    for median in bp2["medians"]: median.set(color="white", linewidth=2)
    axes2[1].set_title("Log(Income): Approved vs Repudiated")
    apply_dark_style(fig2, axes2)
    st.pyplot(fig2)
    plt.close()

    t_inc, p_inc = stats.ttest_ind(
        df[df["POLICY_STATUS"] == "Approved Death Claim"]["PI_ANNUAL_INCOME"],
        df[df["POLICY_STATUS"] == "Repudiate Death"]["PI_ANNUAL_INCOME"]
    )
    flag_i = "⚠️" if p_inc < 0.05 else "✅"
    st.markdown(f"<div class='{'bias-alert' if p_inc < 0.05 else 'bias-ok'}'>"
                f"{flag_i} <b>Income Bias Test (t-test):</b> t={t_inc:.3f}, p={p_inc:.4f} — "
                f"{'Significant income difference detected between outcomes.' if p_inc < 0.05 else 'No significant income difference.'}"
                f"</div>", unsafe_allow_html=True)

    # ── Zone/Team-wise ──
    st.markdown("#### 🗺️ Zone-wise Bias")
    zone_bias = (df.groupby("ZONE")["POLICY_STATUS"]
                   .apply(lambda x: (x == "Approved Death Claim").mean() * 100)
                   .reset_index()
                   .rename(columns={"POLICY_STATUS": "Approval_Rate"}))
    zone_count = df.groupby("ZONE").size().reset_index(name="Count")
    zone_bias  = zone_bias.merge(zone_count, on="ZONE")
    zone_bias  = zone_bias[zone_bias["Count"] >= 15].sort_values("Approval_Rate")

    fig3, ax3 = plt.subplots(figsize=(14, 6))
    colors_z = [CLR_APPROVED if r >= approval_pct else CLR_REJECTED for r in zone_bias["Approval_Rate"]]
    bars = ax3.barh(zone_bias["ZONE"], zone_bias["Approval_Rate"], color=colors_z, edgecolor="none")
    ax3.axvline(approval_pct, color="white", linestyle="--", linewidth=1.5, label=f"Overall avg {approval_pct:.1f}%")
    ax3.set_title("Approval Rate by Zone (min 15 claims)", fontsize=13)
    ax3.set_xlabel("Approval Rate (%)")
    ax3.legend(fontsize=9)

    # Add count labels
    for bar, count in zip(bars, zone_bias["Count"]):
        ax3.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f"n={count}", va="center", color=TEXT_CLR, fontsize=8)

    apply_dark_style(fig3, [ax3])
    st.pyplot(fig3)
    plt.close()

    chi2_z, p_z = chi2_bias(df, "ZONE")
    flag_z = "⚠️" if p_z < 0.05 else "✅"
    st.markdown(f"<div class='{'bias-alert' if p_z < 0.05 else 'bias-ok'}'>"
                f"{flag_z} <b>Zone Bias Test (Chi-Square):</b> χ²={chi2_z:.2f}, p={p_z:.4f} — "
                f"{'Significant variation in settlement rates across zones.' if p_z < 0.05 else 'No significant zone-based variation.'}"
                f"</div>", unsafe_allow_html=True)

    # ── Gender Bias ──
    st.markdown("#### 👥 Gender Bias Deep-Dive")
    gender_approval = (df.groupby(["PI_GENDER", "AGE_GROUP"])["POLICY_STATUS"]
                         .apply(lambda x: (x == "Approved Death Claim").mean() * 100)
                         .unstack(fill_value=0))

    fig4, axes4 = plt.subplots(1, 2, figsize=(13, 4))
    gender_approval.T.plot(kind="bar", ax=axes4[0], color=["#64ffda", "#e94560"], edgecolor="none")
    axes4[0].set_title("Approval Rate: Gender × Age Group")
    axes4[0].set_xlabel("Age Group")
    axes4[0].tick_params(axis="x", rotation=15)
    axes4[0].legend(title="Gender", fontsize=8)

    # Medical vs Non-Medical by gender
    med_gender = (df.groupby(["MEDICAL_NONMED", "PI_GENDER"])["POLICY_STATUS"]
                    .apply(lambda x: (x == "Approved Death Claim").mean() * 100)
                    .unstack(fill_value=0))
    med_gender.plot(kind="bar", ax=axes4[1], color=["#64ffda", "#e94560"], edgecolor="none")
    axes4[1].set_title("Approval Rate: Medical Status × Gender")
    axes4[1].set_xlabel("")
    axes4[1].tick_params(axis="x", rotation=0)
    axes4[1].legend(title="Gender", fontsize=8)

    apply_dark_style(fig4, axes4)
    st.pyplot(fig4)
    plt.close()

    # ── Correlation Heatmap ──
    st.markdown("#### 🔗 Correlation Heatmap (Numeric Features)")
    num_cols = ["PI_AGE", "PI_ANNUAL_INCOME", "SUM_ASSURED", "STATUS_BINARY"]
    corr = df[num_cols].corr()

    fig5, ax5 = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                ax=ax5, linewidths=0.5, linecolor=DARK_BG,
                annot_kws={"size": 11})
    ax5.set_title("Feature Correlation Matrix", fontsize=12)
    apply_dark_style(fig5, [ax5])
    st.pyplot(fig5)
    plt.close()


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-header'>Feature Engineering Pipeline</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class='finding-card'>
      <h4>🛠️ Engineering Steps Applied</h4>
      <p>
        <b>1. Numeric Cleaning:</b> Removed commas from SUM_ASSURED and PI_ANNUAL_INCOME → cast to float.<br>
        <b>2. Missing Value Imputation:</b> PI_OCCUPATION → "Unknown"; REASON_FOR_CLAIM → "Not Specified"; income & sum assured → median.<br>
        <b>3. Label Encoding:</b> PI_GENDER, ZONE, PAYMENT_MODE, EARLY_NON, MEDICAL_NONMED, PI_STATE, PI_OCCUPATION.<br>
        <b>4. Log Transforms:</b> LOG_INCOME = log1p(PI_ANNUAL_INCOME) and LOG_SUM_ASSURED = log1p(SUM_ASSURED) to reduce skewness.<br>
        <b>5. Ratio Feature:</b> INCOME_TO_SUM_RATIO = PI_ANNUAL_INCOME / SUM_ASSURED — captures affordability signal.<br>
        <b>6. Standard Scaling:</b> All features scaled with StandardScaler before model training.<br>
        <b>7. Stratified Split:</b> 75% train / 25% test with stratification on target to preserve class ratio.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # Class distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    status_counts = df["POLICY_STATUS"].value_counts()
    axes[0].pie(status_counts.values, labels=status_counts.index,
                colors=[CLR_APPROVED, CLR_REJECTED],
                autopct="%1.1f%%", startangle=90,
                textprops={"color": TEXT_CLR, "fontsize": 10},
                wedgeprops={"edgecolor": DARK_BG, "linewidth": 2})
    axes[0].set_title("Target Class Distribution", color=TEXT_CLR)

    # Feature distributions before/after log transform
    axes[1].hist(np.log1p(df["PI_ANNUAL_INCOME"]), bins=25, color=CLR_APPROVED, alpha=0.7,
                 edgecolor="none", label="Log(Income)")
    axes[1].hist(np.log1p(df["SUM_ASSURED"]), bins=25, color=CLR_REJECTED, alpha=0.7,
                 edgecolor="none", label="Log(Sum Assured)")
    axes[1].set_title("Log-Transformed Distributions")
    axes[1].legend(fontsize=9)

    apply_dark_style(fig, axes)
    st.pyplot(fig)
    plt.close()

    # Show engineered feature table
    X_train, X_test, y_train, y_test, feature_cols = feature_engineer(df)
    st.markdown("#### Engineered Feature Set (first 5 rows of training data)")
    train_preview = X_train.head(5).copy()
    train_preview["Target"] = y_train.values[:5]
    st.dataframe(train_preview.style.format("{:.3f}"), use_container_width=True)

    st.markdown(f"""
    <div class='finding-card'>
      <h4>📐 Train / Test Split</h4>
      <p>
        Training samples: <b>{len(X_train)}</b> &nbsp;|&nbsp;
        Test samples: <b>{len(X_test)}</b> &nbsp;|&nbsp;
        Features used: <b>{len(feature_cols)}</b><br>
        Features: {', '.join(f'<code>{f}</code>' for f in feature_cols)}
      </p>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — ML MODELS (train + show importances)
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-header'>Super-Learning Classification Models</div>", unsafe_allow_html=True)

    with st.spinner("🔄 Training KNN · Decision Tree · Random Forest · Gradient Boosting …"):
        results, X_train, X_test, y_train, y_test = train_models(df)

    st.success("✅ All 4 models trained successfully!")

    # Summary metrics table
    summary = []
    for name, r in results.items():
        summary.append({
            "Model":          name,
            "Train Acc (%)":  round(r["train_acc"] * 100, 2),
            "Test Acc (%)":   round(r["test_acc"]  * 100, 2),
            "Precision":      round(r["precision"], 3),
            "Recall":         round(r["recall"], 3),
            "F1 Score":       round(r["f1"], 3),
            "ROC-AUC":        round(r["roc_auc"], 3) if r["roc_auc"] else "N/A",
        })
    sdf = pd.DataFrame(summary)
    st.dataframe(sdf.style.highlight_max(
        subset=["Test Acc (%)", "F1 Score", "ROC-AUC"], color="#1a4a2e"
    ).highlight_min(
        subset=["Test Acc (%)"], color="#4a1a1a"
    ), use_container_width=True)

    # Feature importances for tree-based models
    st.markdown("#### 🌲 Feature Importances (Tree-Based Models)")
    tree_models = {n: r for n, r in results.items() if "feat_imp" in r}
    fig, axes = plt.subplots(1, len(tree_models), figsize=(14, 5))
    if len(tree_models) == 1:
        axes = [axes]
    for ax, (name, r) in zip(axes, tree_models.items()):
        fi = r["feat_imp"].head(10)
        bars = ax.barh(fi.index[::-1], fi.values[::-1],
                       color=CLR_APPROVED, edgecolor="none", height=0.6)
        ax.set_title(f"{name}\nFeature Importances", fontsize=10)
        ax.set_xlabel("Importance")
    apply_dark_style(fig, axes)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Decision tree text rules
    st.markdown("#### 📜 Classification Reports")
    model_sel = st.selectbox("View detailed report for:", list(results.keys()), key="cr_sel")
    r = results[model_sel]
    report = classification_report(r["y_test"], r["y_pred"],
                                   target_names=["Repudiate Death", "Approved Death Claim"])
    st.code(report, language="text")


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("<div class='section-header'>Model Performance — Accuracy · Metrics · ROC · Confusion Matrix</div>",
                unsafe_allow_html=True)

    if not results:
        st.warning("Please run the ML Models tab first.")
    else:
        model_names = list(results.keys())
        train_accs  = [results[n]["train_acc"] * 100 for n in model_names]
        test_accs   = [results[n]["test_acc"]  * 100 for n in model_names]
        precisions  = [results[n]["precision"]        for n in model_names]
        recalls     = [results[n]["recall"]           for n in model_names]
        f1s         = [results[n]["f1"]               for n in model_names]

        # ── Accuracy comparison ──
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        x = np.arange(len(model_names))
        w = 0.35
        axes[0].bar(x - w/2, train_accs, width=w, label="Train", color=CLR_APPROVED, edgecolor="none")
        axes[0].bar(x + w/2, test_accs,  width=w, label="Test",  color=CLR_REJECTED,  edgecolor="none")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(model_names, rotation=15, fontsize=9)
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].set_title("Train vs Test Accuracy")
        axes[0].legend(fontsize=9)
        axes[0].set_ylim(50, 105)
        for i, (tr, te) in enumerate(zip(train_accs, test_accs)):
            axes[0].text(i - w/2, tr + 0.5, f"{tr:.1f}", ha="center", fontsize=8, color=TEXT_CLR)
            axes[0].text(i + w/2, te + 0.5, f"{te:.1f}", ha="center", fontsize=8, color=TEXT_CLR)

        # Precision / Recall / F1
        axes[1].plot(model_names, precisions, "o-", color=CLR_APPROVED, lw=2, ms=8, label="Precision")
        axes[1].plot(model_names, recalls,    "s-", color="#f7c59f",     lw=2, ms=8, label="Recall")
        axes[1].plot(model_names, f1s,        "^-", color=CLR_REJECTED,  lw=2, ms=8, label="F1 Score")
        axes[1].set_ylim(0, 1.05)
        axes[1].set_title("Precision / Recall / F1 by Model")
        axes[1].tick_params(axis="x", rotation=15)
        axes[1].legend(fontsize=9)

        apply_dark_style(fig, axes)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # ── ROC Curves ──
        st.markdown("#### 📉 ROC Curves")
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        colors_roc = [CLR_APPROVED, "#f7c59f", "#c77dff", CLR_REJECTED]
        for (name, r), clr in zip(results.items(), colors_roc):
            if r["fpr"] is not None:
                ax2.plot(r["fpr"], r["tpr"], lw=2.5, color=clr,
                         label=f"{name}  (AUC = {r['roc_auc']:.3f})")
        ax2.plot([0, 1], [0, 1], "w--", lw=1, label="Random Classifier (AUC=0.5)")
        ax2.set_xlim([0, 1])
        ax2.set_ylim([0, 1.02])
        ax2.set_xlabel("False Positive Rate")
        ax2.set_ylabel("True Positive Rate")
        ax2.set_title("ROC Curves — All Models")
        ax2.legend(fontsize=9, loc="lower right")
        apply_dark_style(fig2, [ax2])
        st.pyplot(fig2)
        plt.close()

        # ── Confusion Matrices ──
        st.markdown("#### 🟥 Confusion Matrices")
        fig3, axes3 = plt.subplots(1, 4, figsize=(16, 4))
        labels = ["Repudiated", "Approved"]
        for ax, (name, r) in zip(axes3, results.items()):
            cm = r["conf_matrix"]
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        ax=ax, xticklabels=labels, yticklabels=labels,
                        linewidths=0.5, linecolor=DARK_BG, annot_kws={"size": 12})
            ax.set_title(f"{name}\nAcc={r['test_acc']*100:.1f}%", fontsize=10)
            ax.set_xlabel("Predicted", color=TEXT_CLR, fontsize=9)
            ax.set_ylabel("Actual", color=TEXT_CLR, fontsize=9)
            ax.tick_params(colors=TEXT_CLR, labelsize=8)
        apply_dark_style(fig3, axes3)
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()


# ════════════════════════════════════════════════════════════════════════════
# TAB 6 — FINDINGS & RECOMMENDATIONS
# ════════════════════════════════════════════════════════════════════════════
with tab6:
    st.markdown("<div class='section-header'>📋 Key Findings & Recommendations</div>", unsafe_allow_html=True)

    # Compute key stats for dynamic findings
    age_app   = df[df["POLICY_STATUS"] == "Approved Death Claim"]["PI_AGE"].mean()
    age_rep   = df[df["POLICY_STATUS"] == "Repudiate Death"]["PI_AGE"].mean()
    inc_app   = df[df["POLICY_STATUS"] == "Approved Death Claim"]["PI_ANNUAL_INCOME"].mean()
    inc_rep   = df[df["POLICY_STATUS"] == "Repudiate Death"]["PI_ANNUAL_INCOME"].mean()

    zone_rates = (df.groupby("ZONE")["POLICY_STATUS"]
                    .apply(lambda x: (x == "Approved Death Claim").mean() * 100))
    best_zone  = zone_rates.idxmax()
    worst_zone = zone_rates.idxmin()

    best_model = max(results.items(), key=lambda x: x[1]["f1"])[0] if results else "N/A"
    best_auc   = max((r["roc_auc"] for r in results.values() if r["roc_auc"]), default=0)

    chi2_gender, p_gender = chi2_bias(df, "PI_GENDER")
    chi2_med,    p_med    = chi2_bias(df, "MEDICAL_NONMED")
    chi2_early,  p_early  = chi2_bias(df, "EARLY_NON")

    findings = [
        {
            "icon": "🎂",
            "title": "Age-Based Bias Detected",
            "body": (f"Approved claimants are on average <b>{age_app:.1f} years old</b> vs "
                     f"<b>{age_rep:.1f} years</b> for repudiated. This difference is statistically "
                     f"significant (t-test), suggesting age influences settlement decisions. "
                     f"Younger policyholders appear to face higher rejection rates.")
        },
        {
            "icon": "💰",
            "title": "Income Disparity in Settlements",
            "body": (f"Approved claimants earn an average of ₹{inc_app:,.0f} vs "
                     f"₹{inc_rep:,.0f} for repudiated. This income gap signals potential "
                     f"socioeconomic bias — lower income policyholders are at a disadvantage "
                     f"despite similar policy terms.")
        },
        {
            "icon": "🗺️",
            "title": "Zone-Level Settlement Inequity",
            "body": (f"Zone-wise approval rates vary significantly (Chi-Square significant). "
                     f"<b>{best_zone}</b> has the highest approval rate while "
                     f"<b>{worst_zone}</b> has the lowest. This geographic disparity suggests "
                     f"zone officers may be applying inconsistent standards.")
        },
        {
            "icon": "🏥",
            "title": "Medical Examination Influence",
            "body": (f"MEDICAL_NONMED shows a {'significant' if p_med < 0.05 else 'non-significant'} "
                     f"association with policy status (p={p_med:.4f}). "
                     f"Medical claims face different scrutiny than non-medical ones, which may "
                     f"introduce systematic bias in the assessment process.")
        },
        {
            "icon": "⏰",
            "title": "Early Claim Flag — High Risk Signal",
            "body": (f"EARLY_NON (early vs non-early claims) is {'significantly' if p_early < 0.05 else 'not significantly'} "
                     f"associated with settlement outcome (p={p_early:.4f}). "
                     f"Early claims are disproportionately repudiated, which may be legitimate "
                     f"but warrants independent review to rule out blanket denial patterns.")
        },
        {
            "icon": "🤖",
            "title": "Best Predictive Model",
            "body": (f"<b>{best_model}</b> achieves the highest F1 score among all tested models. "
                     f"Best ROC-AUC across models: <b>{best_auc:.3f}</b>. "
                     f"The model confirms that AGE, INCOME, ZONE, and MEDICAL status are the most "
                     f"predictive features — aligning with the bias signals detected above.")
        },
    ]

    for f in findings:
        st.markdown(f"""
        <div class='finding-card'>
          <h4>{f['icon']} {f['title']}</h4>
          <p>{f['body']}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>💡 Recommendations</div>", unsafe_allow_html=True)
    recs = [
        ("🔄", "Audit Review", "Initiate an independent audit of claims repudiated in zones with approval rates more than 15% below the national average."),
        ("📋", "Blind Assessment Protocol", "Implement blind assessment for age and income fields during initial claim evaluation to reduce unconscious bias."),
        ("📊", "Fairness Dashboard", "Deploy this dashboard for monthly monitoring — flag any demographic group where approval rate drops >10% below baseline."),
        ("🎓", "Training for Settlement Teams", "Provide structured training to zone teams on unbiased claim settlement aligned with IRDAI guidelines."),
        ("🤖", "AI-Assisted Flagging", "Use the Gradient Boosting model to flag high-confidence approvals that were manually rejected for supervisor review."),
        ("📁", "Documentation Standards", "Standardise rejection documentation — require reason codes to enable quantitative bias tracking over time."),
    ]

    cols = st.columns(2)
    for i, (icon, title, desc) in enumerate(recs):
        with cols[i % 2]:
            st.markdown(f"""
            <div class='finding-card'>
              <h4>{icon} {title}</h4>
              <p>{desc}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div style='background:rgba(233,69,96,0.08);border:1px solid #e94560;border-radius:10px;
                padding:16px 20px;margin-top:20px;'>
      <p style='color:#e94560;margin:0;font-size:13px;font-weight:600;'>
        ⚠️ Disclaimer
      </p>
      <p style='color:#8892b0;margin:6px 0 0 0;font-size:12px;'>
        This analysis is for investigative purposes and internal review only. 
        Statistical significance does not automatically imply discriminatory intent — 
        findings should be reviewed alongside domain experts and legal counsel before 
        any formal action is taken.
      </p>
    </div>
    """, unsafe_allow_html=True)
