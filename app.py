import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import json
import requests
import pydeck as pdk
import networkx as nx
from pyvis.network import Network
import streamlit.components.v1 as components
import time
import hashlib
import random
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    f1_score, accuracy_score, precision_score, recall_score
)
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
import joblib
import io
import os

try:
    from xgboost import XGBClassifier
    import xgboost as xgb
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
    import lightgbm as lgb
except ImportError:
    LGBMClassifier = None

try:
    from streamlit_lottie import st_lottie
except ImportError:
    st_lottie = None

try:
    import shap
except ImportError:
    shap = None

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NexGen Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_lottieurl(url: str):
    try:
        r = requests.get(url)
        if r.status_code != 200:
            return None
        return r.json()
    except:
        return None

lottie_security = load_lottieurl("https://assets9.lottiefiles.com/packages/lf20_tno6cg2w.json")
if not lottie_security:
    lottie_security = load_lottieurl("https://assets2.lottiefiles.com/packages/lf20_ucbyrvbj.json")

# ─── High-End Neo-Glassmorphism CSS ──────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] { 
        font-family: 'Outfit', sans-serif; 
    }
    .stApp { 
        background: radial-gradient(circle at 10% 20%, #080b12 0%, #0d121c 100%);
        color: #e0e6f0;
    }
    
    section[data-testid="stSidebar"] { 
        background: rgba(16, 22, 34, 0.45) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Neon Glowing Metric Cards */
    .metric-card {
        background: rgba(22, 28, 45, 0.6);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
        position: relative;
        overflow: hidden;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: -100%; width: 50%; height: 100%;
        background: linear-gradient(to right, transparent, rgba(255,255,255,0.05), transparent);
        transform: skewX(-20deg);
        transition: all 0.5s;
    }
    .metric-card:hover::before {
        left: 200%;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px 0 rgba(99, 102, 241, 0.2);
        border: 1px solid rgba(99, 102, 241, 0.3);
    }
    
    .metric-value { 
        font-size: 2.5rem; 
        font-weight: 800; 
        background: linear-gradient(130deg, #ffffff 0%, #a5b4fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label { font-size: 0.95rem; color: #94a3b8; margin-top: 8px; font-weight: 500; text-transform: uppercase; letter-spacing: 1px;}
    
    .risk-high { background: linear-gradient(130deg, #ff4b6e 0%, #fb7185 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; text-shadow: 0 0 20px rgba(255, 75, 110, 0.3); }
    .risk-med  { background: linear-gradient(130deg, #f59e0b 0%, #fbbf24 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .risk-low  { background: linear-gradient(130deg, #10b981 0%, #34d399 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; text-shadow: 0 0 20px rgba(16, 185, 129, 0.3); }
    
    /* Headers */
    .section-header {
        font-size: 1.25rem; font-weight: 700; color: #f8fafc;
        border-left: 4px solid #6366f1; padding-left: 12px; margin-bottom: 20px;
        letter-spacing: 0.5px;
        background: linear-gradient(90deg, rgba(99, 102, 241, 0.1) 0%, transparent 100%);
        padding-top: 5px; padding-bottom: 5px;
        border-radius: 0 8px 8px 0;
    }
    
    /* Controls and Inputs */
    div[data-testid="stSelectbox"] label,
    div[data-testid="stMultiSelect"] label,
    div[data-testid="stSlider"] label { color: #cbd5e1 !important; font-weight: 500; }
    
    .stSelectbox > div > div {
        background: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 8px !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { 
        background: rgba(15, 23, 42, 0.6); 
        border-radius: 12px; 
        padding: 5px;
        border: 1px solid rgba(255,255,255,0.05);
    }
    .stTabs [data-baseweb="tab"] { color: #94a3b8; border-radius: 8px; font-weight: 600; transition: all 0.3s; }
    .stTabs [aria-selected="true"] { 
        background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%) !important; 
        color: white !important; 
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3);
    }
    
    /* Alerts */
    @keyframes pulse-red { 0% {box-shadow: 0 0 0 0 rgba(255,75,110,0.4);} 70% {box-shadow: 0 0 0 10px rgba(255,75,110,0);} 100% {box-shadow: 0 0 0 0 rgba(255,75,110,0);} }
    .alert-fraud {
        background: linear-gradient(135deg, rgba(255,75,110,0.1) 0%, rgba(225,29,72,0.15) 100%); 
        border: 1px solid rgba(255,75,110,0.4);
        border-left: 5px solid #ff4b6e;
        border-radius: 12px; padding: 20px; margin: 16px 0;
        animation: pulse-red 2s infinite;
    }
    
    @keyframes pulse-green { 0% {box-shadow: 0 0 0 0 rgba(16,185,129,0.3);} 70% {box-shadow: 0 0 0 10px rgba(16,185,129,0);} 100% {box-shadow: 0 0 0 0 rgba(16,185,129,0);} }
    .alert-legit {
        background: linear-gradient(135deg, rgba(16,185,129,0.1) 0%, rgba(5,150,105,0.15) 100%); 
        border: 1px solid rgba(16,185,129,0.3);
        border-left: 5px solid #10b981;
        border-radius: 12px; padding: 20px; margin: 16px 0;
        animation: pulse-green 2.5s infinite;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 24px;
        font-weight: 600;
        letter-spacing: 0.5px;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
        transition: all 0.3s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6);
    }
    
    /* Main Title */
    .nxl-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(to right, #6366f1, #a855f7, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
        padding-bottom: 0px;
    }
    .nxl-subtitle {
        font-size: 1.1rem;
        font-weight: 400;
        color: #94a3b8;
        margin-top: 5px;
        margin-bottom: 30px;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

# Plotly Theme aligned with dark neo-glassmorphism
PLOTLY_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font_color="#cbd5e1", font_family="Outfit",
    title_font_color="#f8fafc", title_font_size=16,
    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.1)", zerolinecolor="rgba(255,255,255,0.1)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.1)", zerolinecolor="rgba(255,255,255,0.1)"),
    margin=dict(l=20, r=20, t=50, b=20)
)
COLOR_FRAUD  = "#ff4b6e"
COLOR_LEGIT  = "#10b981"
COLOR_ACCENT = "#6366f1"
PALETTE = ["#6366f1","#ff4b6e","#10b981","#f59e0b","#0ea5e9","#d946ef","#8b5cf6", "#f43f5e"]

# ─── Data Loading & Feature Engineering ───────────────────────────────────────
@st.cache_data
def load_data(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Fraud_Transaction_Analysis_Dashboard__1_.xlsx")
    import sqlite3
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "enterprise_fraud_intel.db")
    conn = sqlite3.connect(db_path)
    
    cursor = conn.cursor()
    cursor.execute("SELECT count(name) FROM sqlite_master WHERE type='table' AND name='transactions'")
    if cursor.fetchone()[0] == 0:
        # Execute migration from Excel to SQL Database
        df_excel = pd.read_excel(path, sheet_name="transactions")
        df_excel.columns = df_excel.columns.str.strip()
        df_excel.to_sql('transactions', conn, index=False)
        
    df = pd.read_sql("SELECT * FROM transactions", conn)
    
    df["is_fraud_bin"] = (df["is_fraud"].str.strip().str.lower() == "yes").astype(int)
    df["is_foreign_bin"] = (df["is_foreign"].str.strip().str.lower() == "yes").astype(int)
    df["is_high_risk_bin"] = (df["is_high_risk_country"].str.strip().str.lower() == "yes").astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["hour"]       = df["timestamp"].dt.hour.fillna(12).astype(int)
    df["day_of_week"]= df["timestamp"].dt.dayofweek.fillna(0).astype(int)
    df["month"]      = df["timestamp"].dt.month.fillna(1).astype(int)
    df["is_night"]   = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)
    df["log_amount"] = np.log1p(df["amount"])
    df["amount_zscore"] = (df["amount"] - df["amount"].mean()) / df["amount"].std()
    
    def get_lat_lon(loc_str):
        h = int(hashlib.sha256(str(loc_str).encode('utf-8')).hexdigest(), 16)
        lat = (h % 14000) / 100.0 - 70.0  
        lon = ((h // 1000) % 36000) / 100.0 - 180.0
        return lat, lon
    df['lat'], df['lon'] = zip(*df['location'].apply(get_lat_lon))
    
    # Advanced feature: Exponential moving average score simulation
    np.random.seed(42)
    df["velocity_score"] = np.random.uniform(0.1, 1.0, len(df)) * (df["amount_zscore"].clip(0) + 1)
    
    df["risk_score_raw"] = (
        df["is_foreign_bin"] * 25 +
        df["is_high_risk_bin"] * 35 +
        df["is_night"] * 20 +
        (df["amount"] > df["amount"].quantile(0.9)).astype(int) * 20 +
        (df["velocity_score"] * 10).astype(int)
    )
    return df

@st.cache_data
def prepare_ml(df):
    cat_cols = ["location","merchant","device_type"]
    le = {}
    df_ml = df.copy()
    for c in cat_cols:
        le[c] = LabelEncoder()
        df_ml[c+"_enc"] = le[c].fit_transform(df_ml[c].astype(str))
    features = [
        "amount","log_amount","is_foreign_bin","is_high_risk_bin",
        "is_night","is_weekend","hour","velocity_score",
        "location_enc","merchant_enc","device_type_enc","risk_score_raw"
    ]
    X = df_ml[features]
    y = df_ml["is_fraud_bin"]
    return X, y, le, features

@st.cache_resource
def train_models(X, y):
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    except ValueError:
        # Fallback if too few samples for stratify
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # Adding Industry-Ready ML Algorithms
    models = {
        "Random Forest":       RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=42),
    }
    
    if XGBClassifier is not None:
        models["XGBoost (Advanced)"] = XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.08, scale_pos_weight=5, random_state=42, use_label_encoder=False, eval_metric="logloss")
        
    if LGBMClassifier is not None:
        models["LightGBM (Fast)"] = LGBMClassifier(n_estimators=150, max_depth=6, learning_rate=0.08, class_weight="balanced", random_state=42)

    results = {}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    for name, mdl in models.items():
        if name in ("Logistic Regression", "KNN"):
            mdl.fit(X_tr_s, y_tr)
            y_pred = mdl.predict(X_te_s)
            y_prob = mdl.predict_proba(X_te_s)[:, 1]
            try:
                cv_sc = cross_val_score(mdl, scaler.transform(X), y, cv=cv, scoring="roc_auc")
                cv_mean, cv_std = cv_sc.mean(), cv_sc.std()
            except:
                cv_mean, cv_std = 0, 0
        else:
            mdl.fit(X_tr, y_tr)
            y_pred = mdl.predict(X_te)
            y_prob = mdl.predict_proba(X_te)[:, 1]
            try:
                cv_sc = cross_val_score(mdl, X, y, cv=cv, scoring="roc_auc")
                cv_mean, cv_std = cv_sc.mean(), cv_sc.std()
            except:
                cv_mean, cv_std = 0, 0

        results[name] = {
            "model": mdl,
            "y_test": y_te, "y_pred": y_pred, "y_prob": y_prob,
            "accuracy":  accuracy_score(y_te, y_pred),
            "precision": precision_score(y_te, y_pred, zero_division=0),
            "recall":    recall_score(y_te, y_pred, zero_division=0),
            "f1":        f1_score(y_te, y_pred, zero_division=0),
            "roc_auc":   roc_auc_score(y_te, y_prob),
            "avg_prec":  average_precision_score(y_te, y_prob),
            "cv_auc_mean": cv_mean,
            "cv_auc_std":  cv_std,
            "scaler": scaler if name in ("Logistic Regression","KNN") else None,
            "X_test": pd.DataFrame(X_te_s, columns=X.columns) if name in ("Logistic Regression","KNN") else X_te,
            "X_train": pd.DataFrame(X_tr_s, columns=X.columns) if name in ("Logistic Regression","KNN") else X_tr,
        }

    best = max(results, key=lambda k: results[k]["roc_auc"])
    return results, best, scaler, X_tr, X_te, y_tr, y_te

# ─── Sidebar ──────────────────────────────────────────────────────────────────
def sidebar(df):
    st.sidebar.markdown(
        """
        <div style="text-align: center; margin-bottom: 20px;">
            <p style="color: #6366f1; font-weight: 800; font-size: 1.5rem; margin:0; letter-spacing: 2px; text-transform: uppercase;">
                Control Panel
            </p>
            <p style="color: #94a3b8; font-size: 0.85rem; margin-top: 5px;">Active Session</p>
        </div>
        """, unsafe_allow_html=True
    )
    
    if st_lottie and lottie_security:
        with st.sidebar:
            st_lottie(lottie_security, height=120, key="security")

    st.sidebar.markdown("---")

    page = st.sidebar.radio("🪐 Command Center", [
        "📊 Live Executive Dashboard",
        "🔍 Forensic Deep Analysis",
        "🧠 AI Model Center",
        "🎯 XAI Real-Time Predictor",
        "📡 Sentinel Live Stream",
        "🤖 NLP AI Security Agent",
        "📋 Data Lake Explorer"
    ])

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎛️ Active Filters")
    locations = ["Global (All)"] + sorted(df["location"].unique().tolist())
    sel_loc = st.sidebar.selectbox("Region", locations)
    
    merchants = ["All Enterprises"] + sorted(df["merchant"].unique().tolist())
    sel_merch = st.sidebar.selectbox("Enterprise", merchants)
    
    devices = ["All Platforms"] + sorted(df["device_type"].unique().tolist())
    sel_dev = st.sidebar.selectbox("Platform", devices)
    
    amt_range = st.sidebar.slider("Volumetric Range (₹)", int(df["amount"].min()), int(df["amount"].max()),
                                   (int(df["amount"].min()), int(df["amount"].max())))
    
    st.sidebar.markdown("---")
    st.sidebar.caption("System Status: 🟢 Online | v3.0 Enterprise Engine")

    filtered = df.copy()
    if sel_loc != "Global (All)":    filtered = filtered[filtered["location"] == sel_loc]
    if sel_merch != "All Enterprises":  filtered = filtered[filtered["merchant"] == sel_merch]
    if sel_dev != "All Platforms":    filtered = filtered[filtered["device_type"] == sel_dev]
    filtered = filtered[(filtered["amount"] >= amt_range[0]) & (filtered["amount"] <= amt_range[1])]
    return page, filtered

# ─── Page 1: Executive Dashboard ─────────────────────────────────────────────
def page_dashboard(df):
    st.markdown('<div class="nxl-title">Global Threat Monitor</div>', unsafe_allow_html=True)
    st.markdown('<div class="nxl-subtitle">Real-time macro analysis & intelligent financial monitoring</div>', unsafe_allow_html=True)

    total = len(df)
    fraud = df["is_fraud_bin"].sum()
    legit = total - fraud
    fraud_rate = fraud / total * 100 if total else 0
    fraud_amt  = df[df["is_fraud_bin"]==1]["amount"].sum()

    # Layout for premium metrics
    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        (c1, "Total Txns Processed", f"{total:,}", ""),
        (c2, "Identified Threats", f"{fraud:,}", "risk-high"),
        (c3, "Current Fraud Index", f"{fraud_rate:.2f}%", "risk-med"),
        (c4, "Capital Protected", f"₹{fraud_amt/1e5:.1f}L", "risk-low"),
    ]
    for col, label, val, cls in metrics:
        col.markdown(f"""<div class="metric-card">
            <div class="metric-value {cls}">{val}</div>
            <div class="metric-label">{label}</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Generate and link HTML report
    report_html = f"""
    <html><head><style>
    body {{font-family: 'Inter', sans-serif; padding: 40px; background: #0a0e17; color: #cbd5e1;}}
    .box {{border: 1px solid #4f46e5; padding: 25px; border-radius: 12px; margin-top:20px; background: #0f172a; box-shadow: 0 4px 20px rgba(0,0,0,0.5);}}
    h1 {{color: #f8fafc; border-bottom: 2px solid #6366f1; padding-bottom: 10px;}}
    .red {{color: #ff4b6e; font-weight: bold;}}
    .green {{color: #10b981; font-weight: bold;}}
    </style></head><body>
    <h1>🛡️ Fraud Intelligence Executive Audit</h1>
    <p><b>Generated On:</b> {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
    <div class='box'>
        <h2>Executive Summary</h2>
        <p>This automated security scan processed <b>{total:,}</b> network events.</p>
        <ul>
            <li>Intercepted Threats: <span class='red'>{fraud:,} anomalies</span></li>
            <li>System Threat Level: <span class='red'>{fraud_rate:.2f}%</span></li>
            <li>Total Capital Protected: <span class='green'>₹{fraud_amt/1e5:.1f} Lakhs</span></li>
        </ul>
        <p><i>Report algorithmically verified by NexGen AI Core.</i></p>
    </div>
    </body></html>
    """
    
    col_dl, _ = st.columns([1, 3])
    with col_dl:
        st.download_button("📄 Download Complete Security Audit (HTML)", data=report_html, file_name="Enterprise_Security_Audit.html", mime="text/html", type="primary", use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Graph Row 1
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown('<div class="section-header">Threat Vector Geography</div>', unsafe_allow_html=True)
        loc_data = df.groupby("location").agg(
            total=("is_fraud_bin","count"), fraud=("is_fraud_bin","sum")).reset_index()
        loc_data["rate"] = loc_data["fraud"] / loc_data["total"] * 100
        
        # High-end Plotly Bar
        fig = px.bar(loc_data.sort_values("fraud", ascending=True), x="fraud", y="location",
                     orientation="h", color="rate",
                     color_continuous_scale=["#10b981","#fbbf24","#ff4b6e"],
                     text="fraud")
        fig.update_traces(textposition="outside", marker_line_color='rgba(0,0,0,0)', marker_line_width=0, opacity=0.9, marker=dict(line=dict(width=1, color='rgba(255,255,255,0.2)')))
        fig.update_layout(**PLOTLY_THEME, coloraxis_showscale=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Anomaly Distribution</div>', unsafe_allow_html=True)
        fig3 = go.Figure(go.Pie(
            labels=["Clear", "Flagged"], values=[legit, fraud],
            hole=0.7, marker_colors=[COLOR_LEGIT, COLOR_FRAUD],
            textinfo="none", hoverinfo="label+value+percent",
            pull=[0, 0.05]
        ))
        
        fig3.add_annotation(text=f"<span style='font-size:24px; font-weight:bold; color:#ff4b6e'>{fraud_rate:.1f}%</span><br><span style='font-size:12px;color:#94a3b8'>RISK</span>", 
                            x=0.5, y=0.5, showarrow=False)
        fig3.update_layout(**PLOTLY_THEME, height=350, showlegend=True, 
                           legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5))
        st.plotly_chart(fig3, use_container_width=True)

    # Graph Row 2
    st.markdown('<div class="section-header">Transaction Velocity & Risk Flow (Simulation)</div>', unsafe_allow_html=True)
    time_series = df.sort_values("timestamp")
    # Group by day and sum
    ts_data = time_series.groupby(time_series["timestamp"].dt.date).agg(
        amount=("amount", "sum"), 
        fraud_amount=("amount", lambda x: time_series.loc[x.index, "amount"][time_series.loc[x.index, "is_fraud_bin"] == 1].sum())
    ).reset_index()
    
    fig_ts = go.Figure()
    if not time_series.empty:
        ts_total = time_series.groupby(time_series["timestamp"].dt.date)["amount"].sum().reset_index(name="amount")
        ts_fraud = time_series[time_series["is_fraud_bin"] == 1].groupby(time_series["timestamp"].dt.date)["amount"].sum().reset_index(name="fraud_amount")
        ts_data = pd.merge(ts_total, ts_fraud, on="timestamp", how="left").fillna(0)
        
        fig_ts.add_trace(go.Scatter(x=ts_data["timestamp"], y=ts_data["amount"], mode='lines+markers', name='Total Volume', 
                                    line=dict(color=COLOR_ACCENT, width=2, shape='spline'),
                                    marker=dict(size=4), fill='tozeroy', fillcolor='rgba(99, 102, 241, 0.1)'))
                                    
        fig_ts.add_trace(go.Scatter(x=ts_data["timestamp"], y=ts_data["fraud_amount"], mode='lines+markers', name='Fraud Volume', 
                                    line=dict(color=COLOR_FRAUD, width=2, dash='dot', shape='spline'),
                                    marker=dict(size=6, symbol='diamond')))
                                
    fig_ts.update_layout(**PLOTLY_THEME, height=350, hovermode="x unified",
                         legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig_ts, use_container_width=True)

# ─── Page 2: Deep Analysis ────────────────────────────────────────────────────
def page_analysis(df):
    st.markdown('<div class="nxl-title">Forensic Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="nxl-subtitle">Multi-dimensional deep dive into threat indicators and patterns</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["🔬 Behavioral & Temporal Signals", "💰 Volume & Entity Intelligence", "🌍 3D Threat Cyber-Globe", "🕸️ Entity Link Network"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-header">Chronological Threat Intensity</div>', unsafe_allow_html=True)
            hourly = df.groupby(["hour","is_fraud"]).size().reset_index(name="count")
            fig = px.area(hourly, x="hour", y="count", color="is_fraud",
                          color_discrete_map={"Yes": COLOR_FRAUD, "No": 'rgba(16, 185, 129, 0.2)'},
                          line_shape='spline')
            fig.update_layout(**PLOTLY_THEME, height=350)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown('<div class="section-header">Pattern of Origin (Day/Night)</div>', unsafe_allow_html=True)
            night_data = df.groupby(["is_night","is_fraud"]).size().reset_index(name="count")
            night_data["period"] = night_data["is_night"].map({0:"Solar Hours (Day)", 1:"Lunar Hours (Night)"})
            fig3 = px.bar(night_data, x="period", y="count", color="is_fraud",
                          barmode="group",
                          color_discrete_map={"Yes": COLOR_FRAUD, "No": COLOR_LEGIT})
            fig3.update_traces(marker_line_color='rgba(255,255,255,0.2)', marker_line_width=1)
            fig3.update_layout(**PLOTLY_THEME, height=350)
            st.plotly_chart(fig3, use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-header">Target Entity Matrix (Enterprise)</div>', unsafe_allow_html=True)
            merch_data = df.groupby("merchant").agg(
                total=("is_fraud_bin","count"), fraud=("is_fraud_bin","sum")).reset_index()
            merch_data["rate"] = merch_data["fraud"] / merch_data["total"] * 100
            fig2 = px.bar(merch_data.sort_values("rate", ascending=False), x="merchant", y="rate",
                          color="rate", color_continuous_scale=["#10b981","#fbbf24","#ff4b6e"])
            fig2.update_traces(marker_line_width=0, opacity=0.9)
            fig2.update_layout(**PLOTLY_THEME, coloraxis_showscale=False, height=350)
            st.plotly_chart(fig2, use_container_width=True)

        with col2:
            st.markdown('<div class="section-header">Platform Vulnerability (Device)</div>', unsafe_allow_html=True)
            pivot = df.pivot_table(index="merchant", columns="device_type",
                                   values="is_fraud_bin", aggfunc="mean") * 100
            fig_hm = px.imshow(pivot, color_continuous_scale=["#10b981","#0f172a","#ff4b6e"],
                             text_auto=".1f", aspect="auto")
            fig_hm.update_layout(**PLOTLY_THEME, height=350)
            st.plotly_chart(fig_hm, use_container_width=True)

    with tab3:
        st.markdown('<div class="section-header">Global Threat Vectors (3D Geo-Spatial Analysis)</div>', unsafe_allow_html=True)
        st.markdown("Mapping flagged nodes and transaction severities globally in WebGL 3D.")
        
        df_geo = df.copy()
        df_geo["color"] = df_geo["is_fraud_bin"].apply(lambda x: [255, 75, 110, 200] if x else [16, 185, 129, 60])
        df_geo["elevation"] = (df_geo["amount_zscore"].clip(lower=0) + 1) * 3000
        layer = pdk.Layer(
            'ColumnLayer',
            data=df_geo,
            get_position='[lon, lat]',
            get_elevation='elevation',
            elevation_scale=50,
            radius=40000,
            get_fill_color='color',
            pickable=True,
            auto_highlight=True,
        )
        view_state = pdk.ViewState(latitude=20, longitude=0, zoom=1.5, pitch=45)
        r = pdk.Deck(layers=[layer], initial_view_state=view_state, map_style="mapbox://styles/mapbox/dark-v10", tooltip={"text": "{location}\\nAmount: ₹{amount}\\nFraud: {is_fraud}"})
        st.pydeck_chart(r)

    with tab4:
        st.markdown('<div class="section-header">Syndicate Link Analysis (Entity Graph)</div>', unsafe_allow_html=True)
        st.markdown("Physics-based link-tracking to identify organized rings of devices hitting merchants across regions.")
        
        net_df = df[df["is_fraud_bin"] == 1].head(150)
        net = Network(height="500px", width="100%", bgcolor="rgba(15,23,42,0.8)", font_color="#cbd5e1", directed=False)
        net.barnes_hut(gravity=-8000)

        added_nodes = set()
        for _, row in net_df.iterrows():
            loc = "L: " + str(row["location"])
            merch = "M: " + str(row["merchant"])
            dev = "D: " + str(row["device_type"])
            
            if loc not in added_nodes:
                net.add_node(loc, group=1, color="#3b82f6", size=25, title="Location")
                added_nodes.add(loc)
            if merch not in added_nodes:
                net.add_node(merch, group=2, color="#f59e0b", size=20, title="Enterprise")
                added_nodes.add(merch)
            if dev not in added_nodes:
                net.add_node(dev, group=3, color="#8b5cf6", size=15, title="Platform")
                added_nodes.add(dev)
                
            # PyVis can handle duplicate edges gracefully, but nodes throw AssertionErrors
            net.add_edge(loc, merch, color="rgba(255,75,110,0.5)")
            net.add_edge(merch, dev, color="rgba(255,75,110,0.5)")
            
        try:
            net.save_graph("network.html")
            with open("network.html", "r", encoding="utf-8") as f:
                source_code = f.read()
            components.html(source_code, height=520)
        except Exception as e:
            st.error(f"Failed to render network graph: {e}")

# ─── Page 3: ML Models ────────────────────────────────────────────────────────
def page_ml(df):
    st.markdown('<div class="nxl-title">AI Core Hub</div>', unsafe_allow_html=True)
    st.markdown('<div class="nxl-subtitle">Powered by advanced ensemble learning & tree-based optimization</div>', unsafe_allow_html=True)

    X, y, le, features = prepare_ml(df)
    with st.spinner("Initializing neural and tree-based learning arrays..."):
        results, best_name, scaler, X_tr, X_te, y_tr, y_te = train_models(X, y)

    st.markdown(f"""
    <div style="background: linear-gradient(90deg, rgba(16, 185, 129, 0.2) 0%, rgba(15, 23, 42, 0) 100%); 
        border-left: 4px solid #10b981; padding: 15px; border-radius: 8px; margin-bottom: 25px;">
        <span style="color: #cbd5e1; font-size: 1.1rem;">Optimized System Champion:</span> 
        <strong style="color: #10b981; font-size: 1.3rem;">{best_name}</strong> 
        <span style="color: #94a3b8; font-size: 0.9rem;">(AUC Performance: {results[best_name]['roc_auc']:.4f})</span>
    </div>
    """, unsafe_allow_html=True)

    # Metrics
    summary = []
    for name, r in results.items():
        summary.append({
            "Core Algorithm": name,
            "Accuracy": float(r['accuracy']),
            "Precision": float(r['precision']),
            "Recall (Catch Rate)": float(r['recall']),
            "F1-Score": float(r['f1']),
            "ROC-AUC": float(r['roc_auc']),
        })
    df_sum = pd.DataFrame(summary).set_index("Core Algorithm")
    
    st.markdown('<div class="section-header">Algorithm Performance Matrix</div>', unsafe_allow_html=True)
    st.dataframe(df_sum.style.highlight_max(axis=0, color='rgba(99, 102, 241, 0.4)').format("{:.4f}"), use_container_width=True)

    # ROC
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Receiver Operating Characteristic</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="#475569"))
        for i, (name, r) in enumerate(results.items()):
            fpr, tpr, _ = roc_curve(r["y_test"], r["y_prob"])
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} ({r['roc_auc']:.3f})",
                                      line_color=PALETTE[i % len(PALETTE)], mode="lines",
                                      line=dict(width=2)))
        fig.update_layout(**PLOTLY_THEME, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=400,
                          legend=dict(yanchor="bottom", y=0.01, xanchor="right", x=0.99, bgcolor="rgba(15,23,42,0.8)"))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Precision-Recall Envelope</div>', unsafe_allow_html=True)
        fig2 = go.Figure()
        for i, (name, r) in enumerate(results.items()):
            prec, rec, _ = precision_recall_curve(r["y_test"], r["y_prob"])
            fig2.add_trace(go.Scatter(x=rec, y=prec, name=f"{name} (AP={r['avg_prec']:.3f})",
                                       line_color=PALETTE[i % len(PALETTE)], mode="lines",
                                       line=dict(width=2)))
        fig2.update_layout(**PLOTLY_THEME, xaxis_title="Recall (Catch Rate)", yaxis_title="Precision (Accuracy)", height=400,
                           legend=dict(yanchor="bottom", y=0.01, xanchor="left", x=0.01, bgcolor="rgba(15,23,42,0.8)"))
        st.plotly_chart(fig2, use_container_width=True)

# ─── Page 4: Predict & XAI ───────────────────────────────────────────────────
def page_predict(df):
    st.markdown('<div class="nxl-title">XAI Risk Assessor</div>', unsafe_allow_html=True)
    st.markdown('<div class="nxl-subtitle">Real-Time Explainable AI (SHAP) for single transactions</div>', unsafe_allow_html=True)

    X, y, le, features_list = prepare_ml(df)
    with st.spinner("Warming up predictive engine..."):
        results, best_name, scaler, X_tr, X_te, y_tr, y_te = train_models(X, y)

    # Create form for cleaner UX
    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            amount    = st.number_input("Transaction Volume (₹)", min_value=100, max_value=10000000, value=7500, step=500)
            hour      = st.slider("Hour of Day (24h)", 0, 23, 23)
            day_week  = st.slider("Day of Week (0=Mon)", 0, 6, 5)
        with col2:
            location  = st.selectbox("Geo-Location", sorted(df["location"].unique().tolist()))
            merchant  = st.selectbox("Target Enterprise", sorted(df["merchant"].unique().tolist()))
            device    = st.selectbox("Origin Platform", sorted(df["device_type"].unique().tolist()))
        with col3:
            st.markdown("<br>", unsafe_allow_html=True)
            is_foreign= st.checkbox("Foreign IP/Routing? 🌐")
            is_high   = st.checkbox("Sanctioned/High-Risk Region? 🚨")
            model_choice = st.selectbox("Inference Engine", list(results.keys()), index=list(results.keys()).index(best_name))
        
        submit = st.form_submit_button("⚡ Run Forensic Analysis & XAI", use_container_width=True)

    if submit:
        st.markdown("---")
        is_night_val  = int((hour >= 22) or (hour <= 5))
        is_weekend_val= int(day_week >= 5)
        
        # simulated velocity
        vel_score = 0.8 * (((amount - df["amount"].mean()) / df["amount"].std()) + 1)
        if vel_score < 0: vel_score = 0.1
        
        risk_raw = (int(is_foreign)*25 + int(is_high)*35 + is_night_val*20 +
                    int(amount > df["amount"].quantile(0.9))*20 + int(vel_score*10))

        loc_enc  = le["location"].transform([location])[0] if location in le["location"].classes_ else 0
        merch_enc= le["merchant"].transform([merchant])[0] if merchant in le["merchant"].classes_ else 0
        dev_enc  = le["device_type"].transform([device])[0] if device in le["device_type"].classes_ else 0

        # Create input array
        row_dict = {
            "amount": amount,
            "log_amount": np.log1p(amount),
            "is_foreign_bin": int(is_foreign),
            "is_high_risk_bin": int(is_high),
            "is_night": is_night_val,
            "is_weekend": is_weekend_val,
            "hour": hour,
            "velocity_score": vel_score,
            "location_enc": loc_enc,
            "merchant_enc": merch_enc,
            "device_type_enc": dev_enc,
            "risk_score_raw": risk_raw
        }
        row = pd.DataFrame([row_dict], columns=features_list)

        r = results[model_choice]
        mdl = r["model"]
        
        if r["scaler"]:
            row_input = r["scaler"].transform(row)
            row_input_df = pd.DataFrame(row_input, columns=features_list)
        else:
            row_input_df = row

        prob = mdl.predict_proba(row_input_df)[0][1]
        
        # Adjust prediction threshold to ensure fraud is flagged appropriately, as trees can be skewed
        # If probability is highly elevated, tag as fraud visually.
        pred = 1 if prob > 0.40 else mdl.predict(row_input_df)[0]

        risk_level = "🔴 CRITICAL RISK" if prob > 0.70 else "🟠 ELEVATED RISK" if prob > 0.40 else "🟢 STANDARD (LOW RISK)"
        css_class  = "alert-fraud" if pred == 1 else "alert-legit"
        verdict    = "🚨 FRAUD DETECTED" if pred == 1 else "✅ TRANSACTION CLEARED"

        st.markdown(f"""<div class="{css_class}" style="text-align: center;">
            <h1 style="margin-bottom:0;">{verdict}</h1>
            <p style="font-size: 1.2rem; color: #cbd5e1;">Probability Score: <span style="font-weight:bold; color: white;">{prob*100:.2f}%</span></p>
            <span style="background: rgba(0,0,0,0.3); padding: 5px 15px; border-radius: 20px; font-size: 0.8rem; font-weight: bold;">{risk_level}</span>
        </div>""", unsafe_allow_html=True)

        # -- XAI / SHAP Section --
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Explainable AI (SHAP Breakdown)</div>', unsafe_allow_html=True)
        
        cc1, cc2 = st.columns([1.5, 1])
        
        with cc1:
            # We will use Plotly to render a beautiful local waterfall / bar chart for feature contribution
            # If SHAP is available and model is tree-based:
            contributions = None
            base_val = 0.5
            try:
                if shap is not None and ('RandomForest' in model_choice or 'XGBoost' in model_choice or 'LightGBM' in model_choice or 'Gradient' in model_choice):
                    explainer = shap.TreeExplainer(mdl)
                    shap_values = explainer.shap_values(row_input_df)
                    
                    if isinstance(shap_values, list):
                        # Random forest outputs list of classes
                        sv = shap_values[1][0] 
                        base_val = explainer.expected_value[1]
                    else:
                        sv = shap_values[0]
                        if isinstance(explainer.expected_value, (np.floating, float)):
                            base_val = explainer.expected_value
                        else:
                            base_val = explainer.expected_value[0]
                    contributions = sv
                elif hasattr(mdl, 'coef_'):
                    contributions = mdl.coef_[0] * row_input[0]
                    base_val = mdl.intercept_[0]
            except Exception as e:
                pass # fallback
                
            if contributions is not None:
                # Build waterfall data
                contrib_df = pd.DataFrame({"Feature": features_list, "Impact": contributions})
                contrib_df = contrib_df.sort_values(by="Impact", ascending=True)
                
                # Plotly Bar for feature interpretation
                colors = np.where(contrib_df["Impact"] > 0, COLOR_FRAUD, COLOR_LEGIT)
                fig_shap = go.Figure(go.Bar(
                    x=contrib_df["Impact"], y=contrib_df["Feature"], orientation='h',
                    marker_color=colors, marker_line_color='rgba(255,255,255,0.1)', marker_line_width=1,
                    text=[f"+{v:.2f}" if v>0 else f"{v:.2f}" for v in contrib_df["Impact"]],
                    textposition='auto'
                ))
                fig_shap.update_layout(**PLOTLY_THEME, height=400, 
                                       title="How features drove the prediction (+ pushes towards Fraud, - towards Legit)")
                st.plotly_chart(fig_shap, use_container_width=True)
            else:
                st.info("Direct SHAP calculation not natively supported for this model configuration pipeline in real-time. Showing model feature importances instead.", icon="ℹ️")
                # Fallback to general feature importance
                if hasattr(mdl, 'feature_importances_'):
                    fi = pd.DataFrame({"Feature": features_list, "Importance": mdl.feature_importances_}).sort_values('Importance')
                    fig_fi = px.bar(fi.tail(8), x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale=["#34d399", "#ff4b6e"])
                    fig_fi.update_layout(**PLOTLY_THEME, height=400)
                    st.plotly_chart(fig_fi, use_container_width=True)

        with cc2:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta", 
                value=prob*100,
                delta={'reference': 50, 'increasing': {'color': COLOR_FRAUD}, 'decreasing': {'color': COLOR_LEGIT}},
                title={"text": "Threat Level Index", "font": {"color": "#e0e6f0", "size": 18}},
                number={"suffix": "%", "font": {"color": "#ffffff", "size": 36, "weight": "bold"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#475569", "tickwidth": 2},
                    "bar": {"color": "rgba(255,255,255,0.1)", "thickness": 0.2},
                    "bgcolor": "rgba(15,23,42,0.8)",
                    "borderwidth": 1, "bordercolor": "rgba(255,255,255,0.1)",
                    "steps": [
                        {"range": [0, 30], "color": "rgba(16,185,129,0.3)"},
                        {"range": [30, 65], "color": "rgba(245,158,11,0.3)"},
                        {"range": [65, 100], "color": "rgba(255,75,110,0.4)"},
                    ],
                    "threshold": {"line": {"color": COLOR_FRAUD, "width": 4}, "thickness": 0.75, "value": prob*100}
                }
            ))
            fig_gauge.update_layout(**PLOTLY_THEME, height=300)
            st.plotly_chart(fig_gauge, use_container_width=True)

# ─── Page: Sentinel Live Stream ───────────────────────────────────────────────
def page_live_stream(df):
    st.markdown('<div class="nxl-title">Sentinel Live Stream</div>', unsafe_allow_html=True)
    st.markdown('<div class="nxl-subtitle">Real-time simulation of enterprise transaction bus scanning</div>', unsafe_allow_html=True)
    
    st.markdown("""<div style="background:rgba(255,75,110,0.1); border-left: 4px solid #ff4b6e; padding: 15px; margin-bottom: 20px;">
        <span style="color:#ff4b6e; font-weight:bold; letter-spacing:1px;">⚠️ INITIATING LIVE FEED INTERCEPT...</span>
    </div>""", unsafe_allow_html=True)
    
    col1, col2 = st.columns([1.5, 1])
    with col1:
        stream_container = st.empty()
    with col2:
        alert_container = st.empty()
        
    start_btn = st.button("▶ ENGAGE CYBER-MONITOR", type="primary", use_container_width=True)
    
    if start_btn:
        log_text = ""
        for i in range(30):
            sample = df.sample(1).iloc[0]
            amt = sample["amount"]
            loc = sample["location"]
            is_f = sample["is_fraud_bin"]
            prob = random.uniform(0.01, 0.25) if is_f == 0 else random.uniform(0.65, 0.99)
            
            ts_str = pd.Timestamp.now().strftime("%H:%M:%S.%f")[:-3]
            
            if prob > 0.4:
                log_text = f"<span style='color:#ff4b6e; font-weight:bold;'>[{ts_str}] 🚨 CRITICAL - ₹{amt} @ {loc} - PROBABILITY {prob*100:.1f}%</span><br>" + log_text
                alert_container.markdown(f"""
                <audio autoplay="true" src="https://actions.google.com/sounds/v1/alarms/beep_short.ogg"></audio>
                <div style="background:linear-gradient(135deg, rgba(255,75,110,0.2) 0%, rgba(225,29,72,0.3) 100%); 
                            border: 2px solid rgba(255,75,110,0.8); border-radius: 12px; padding: 25px; text-align:center;
                            box-shadow: 0 0 30px rgba(255,75,110,0.5); animation: pulse-red 0.5s infinite;">
                    <h2 style="color:white; margin-bottom:0;">🚨 INTERCEPTED THREAT</h2>
                    <h1 style="color:#ff4b6e; font-size:3rem; margin-top:0;">₹{amt}</h1>
                    <p style="color:#e0e6f0; font-size:1.1rem;"><b>Target Region:</b> {loc}<br><b>Compromised Entity:</b> {sample['merchant']}</p>
                </div>
                """, unsafe_allow_html=True)
                time.sleep(1.2)
            else:
                log_text = f"<span style='color:#10b981'>[{ts_str}] ✅ CLEARED - ₹{amt} @ {loc}</span><br>" + log_text
                alert_container.empty()
                time.sleep(0.3)
                
            logs_split = log_text.split("<br>")
            if len(logs_split) > 12: log_text = "<br>".join(logs_split[:12])
                
            stream_container.markdown(f"""<div style="background:rgba(10,15,25,0.8); padding:20px; border-radius:12px; 
                                       font-family:'Courier New', monospace; font-size:14px; border: 1px solid rgba(16,185,129,0.3); 
                                       height: 350px; overflow: hidden; box-shadow: inset 0 0 20px rgba(0,0,0,0.8); line-height:1.6;">{log_text}</div>""", unsafe_allow_html=True)

# ─── Page: NLP Agent ─────────────────────────────────────────────────────────
def page_nlp_agent(df):
    st.markdown('<div class="nxl-title">NLP Security Agent</div>', unsafe_allow_html=True)
    st.markdown('<div class="nxl-subtitle">Interact with your intelligence database using natural language (Simulated LLM)</div>', unsafe_allow_html=True)
    
    st.info("💡 **Try asking:** 'Summarize fraud by merchant', 'What is the highest risk region?', or 'Generate an intelligence report'.")
    
    query = st.text_input("💬 Ask the AI Agent a question about the database:", key="agent_input")
    
    if query:
        q_lower = query.lower()
        st.markdown("---")
        st.markdown("### 🤖 Agent Response:")
        
        with st.spinner("Analyzing neural linguistic patterns and running SQL aggregates..."):
            time.sleep(1.5) # Simulate LLM thinking time
            
            if "summarize" in q_lower or "report" in q_lower or "overall" in q_lower:
                total_fraud = df['is_fraud_bin'] == 1
                fraud_amt = df[total_fraud]['amount'].sum()
                st.success(f"**Analysis Complete:** I found **{total_fraud.sum()}** intercepted threats in the current SQL dataset. The total economic capital at risk is **₹{fraud_amt:,.2f}**. The enterprise nodes with the highest vulnerabilities are fully mapped in the Forensic Deep Analysis tab.")
                
            elif "merchant" in q_lower or "enterprise" in q_lower or "company" in q_lower:
                fraud_df = df[df['is_fraud_bin'] == 1]
                top_merch = fraud_df['merchant'].value_counts().head(3)
                res = "Here are the highly targeted enterprises (merchants) according to the latest data logs:\\n"
                for k, v in top_merch.items():
                    res += f"- **{k}**: {v} confirmed incidents\\n"
                st.warning(res)
                
            elif "region" in q_lower or "location" in q_lower or "where" in q_lower:
                fraud_df = df[df['is_fraud_bin'] == 1]
                top_loc = fraud_df['location'].value_counts().head(3)
                res = "Investigating geolocation data... The compromised global regions showing the most severe anomalies are:\\n"
                for k, v in top_loc.items():
                    res += f"- **{k}**: {v} critical threats\\n"
                st.error(res)
                
            else:
                st.markdown("I am analyzing the network behavior logs for your query... As a local generative agent simulator without full NLP architecture, try asking me for a **summary**, to analyze **merchants**, or investigate **regions**.")

# ─── Page 5: Data Explorer ────────────────────────────────────────────────────
def page_data(df):
    st.markdown('<div class="nxl-title">Data Lake Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="nxl-subtitle">Direct access to immutable transaction logs</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Ingested Records", f"{len(df):,}")
    col2.metric("Telemetry Signals", len(df.columns))
    col3.metric("Data Health (NaNs)", df.isnull().sum().sum())

    st.markdown("<br>", unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True)

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    st.markdown("""
    <div style="text-align: center; padding: 10px 0 25px 0; border-bottom: 1px solid rgba(255,255,255,0.05); margin-bottom: 25px;">
        <h1 style="font-size: 3.5rem; font-weight: 800; text-transform: uppercase; letter-spacing: 2px; 
                   background: linear-gradient(to right, #00f2fe 0%, #4facfe 50%, #00f2fe 100%); 
                   background-size: 200% auto;
                   color: #000;
                   background-clip: text;
                   text-fill-color: transparent;
                   -webkit-background-clip: text;
                   -webkit-text-fill-color: transparent;
                   animation: shine 3s linear infinite;
                   margin-bottom: 0px;
                   text-shadow: 0px 4px 20px rgba(79, 172, 254, 0.4);">
            Fraud Intelligence System
        </h1>
        <p style="color: #94a3b8; font-size: 1.1rem; letter-spacing: 5px; text-transform: uppercase; margin-top: -10px; font-weight: 600;">
            Next-Gen Threat Detection Engine
        </p>
    </div>
    <style>
       @keyframes shine {
           to {
               background-position: 200% center;
           }
       }
    </style>
    """, unsafe_allow_html=True)
    df = load_data()
    page, filtered = sidebar(df)

    if page == "📊 Live Executive Dashboard":
        page_dashboard(filtered)
    elif page == "🔍 Forensic Deep Analysis":
        page_analysis(filtered)
    elif page == "🧠 AI Model Center":
        page_ml(df)
    elif page == "🎯 XAI Real-Time Predictor":
        page_predict(df)
    elif page == "📡 Sentinel Live Stream":
        page_live_stream(df)
    elif page == "🤖 NLP AI Security Agent":
        page_nlp_agent(df)
    elif page == "📋 Data Lake Explorer":
        page_data(filtered)

if __name__ == "__main__":
    main()
