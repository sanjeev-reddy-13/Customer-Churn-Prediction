"""
app.py — Customer Churn Prediction Dashboard
Run with: streamlit run dashboard/app.py
"""

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card {
    background: #f0f4ff; border-radius: 10px;
    padding: 16px 20px; margin-bottom: 10px;
  }
  .churn-high   { background: #ffe5e5; border-left: 5px solid #e05c3a; padding: 16px; border-radius: 8px; }
  .churn-low    { background: #e5f5ec; border-left: 5px solid #2eaa6e; padding: 16px; border-radius: 8px; }
  .section-title { font-size: 1.1rem; font-weight: 600; color: #1a3660; margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)

BASE = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE / 'outputs' / 'best_model.pkl'
SCALER_PATH = BASE / 'outputs' / 'scaler.pkl'
FEATURE_PATH = BASE / 'outputs' / 'feature_names.pkl'
METRICS_PATH = BASE / 'outputs' / 'model_metrics.csv'
DATA_PATH = BASE / 'data' / 'telco_churn.csv'

@st.cache_resource
def load_artifacts():
    required_files = [MODEL_PATH, SCALER_PATH, FEATURE_PATH, METRICS_PATH, DATA_PATH]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            'Missing required files. Run the pipeline first to generate artifacts.\n'
            + '\n'.join(missing)
        )

    model         = joblib.load(MODEL_PATH)
    scaler        = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURE_PATH)
    metrics       = pd.read_csv(METRICS_PATH)
    df            = pd.read_csv(DATA_PATH)
    return model, scaler, feature_names, metrics, df

model, scaler, feature_names, metrics_df, df_raw = load_artifacts()
category_cols = df_raw.select_dtypes(include='object').columns.tolist()
category_maps = {
    col: {val: idx for idx, val in enumerate(sorted(df_raw[col].astype(str).unique()))}
    for col in category_cols
}
# ── Sidebar — Customer Input ────────────────────────────────────────────────
st.sidebar.header("🧑 Customer Profile")
st.sidebar.markdown("---")

gender         = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior         = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
partner        = st.sidebar.selectbox("Partner", ["Yes", "No"])
dependents     = st.sidebar.selectbox("Dependents", ["Yes", "No"])
tenure         = st.sidebar.slider("Tenure (months)", 0, 72, 12)
phone_service  = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = st.sidebar.selectbox("Multiple Lines",
    ["No phone service", "Yes", "No"])
internet       = st.sidebar.selectbox("Internet Service",
    ["Fiber optic", "DSL", "No"])
online_sec     = st.sidebar.selectbox("Online Security",
    ["No internet service", "Yes", "No"])
online_bk      = st.sidebar.selectbox("Online Backup",
    ["No internet service", "Yes", "No"])
dev_prot       = st.sidebar.selectbox("Device Protection",
    ["No internet service", "Yes", "No"])
tech_sup       = st.sidebar.selectbox("Tech Support",
    ["No internet service", "Yes", "No"])
stream_tv      = st.sidebar.selectbox("Streaming TV",
    ["No internet service", "Yes", "No"])
stream_mv      = st.sidebar.selectbox("Streaming Movies",
    ["No internet service", "Yes", "No"])
contract       = st.sidebar.selectbox("Contract",
    ["Month-to-month", "One year", "Two year"])
paperless      = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
payment        = st.sidebar.selectbox("Payment Method",
    ["Electronic check", "Mailed check",
     "Bank transfer (automatic)", "Credit card (automatic)"])
monthly        = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, 0.5)
total          = st.sidebar.number_input("Total Charges ($)", 0.0, 9000.0,
                                          float(monthly * tenure), step=10.0)

# ── Encode input ────────────────────────────────────────────────────────────
def encode_input():
    row = {
        'gender': gender, 'SeniorCitizen': 1 if senior == "Yes" else 0,
        'Partner': partner, 'Dependents': dependents, 'tenure': tenure,
        'PhoneService': phone_service, 'MultipleLines': multiple_lines,
        'InternetService': internet, 'OnlineSecurity': online_sec,
        'OnlineBackup': online_bk, 'DeviceProtection': dev_prot,
        'TechSupport': tech_sup, 'StreamingTV': stream_tv,
        'StreamingMovies': stream_mv, 'Contract': contract,
        'PaperlessBilling': paperless, 'PaymentMethod': payment,
        'MonthlyCharges': monthly, 'TotalCharges': total
    }
    df_in = pd.DataFrame([row])
    for col in category_cols:
        if col in df_in.columns:
            df_in[col] = df_in[col].map(category_maps[col])
    df_in = df_in[feature_names]
    return scaler.transform(df_in)

X_in = encode_input()
prob = model.predict_proba(X_in)[0][1]
pred = int(prob >= 0.5)

# ── Main Page ────────────────────────────────────────────────────────────────
st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("*End-to-end ML system for predicting customer churn risk and providing actionable insights.*")
st.markdown("---")

# ── Row 1: Prediction Result ──────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Churn Probability", f"{prob*100:.1f}%",
            delta="High Risk" if prob > 0.5 else "Low Risk")
col2.metric("Prediction", "⚠️ Will Churn" if pred else "✅ Will Stay")
col3.metric("Best Model", "Gradient Boosting")
col4.metric("CV ROC-AUC", "0.9065")

st.markdown("---")

# ── Row 2: Churn Risk Gauge + Key Drivers ───────────────────────────────
left, right = st.columns([1, 1])

with left:
    st.markdown('<div class="section-title">🎯 Churn Risk Gauge</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(5, 3), subplot_kw={'aspect': 'equal'})
    theta = np.linspace(np.pi, 0, 200)
    ax.plot(np.cos(theta), np.sin(theta), lw=16, color='#e8e8e8',
            solid_capstyle='round')
    fill_theta = np.linspace(np.pi, np.pi - prob * np.pi, 200)
    color = '#e05c3a' if prob > 0.6 else ('#f5a623' if prob > 0.35 else '#2eaa6e')
    ax.plot(np.cos(fill_theta), np.sin(fill_theta), lw=16, color=color,
            solid_capstyle='round')
    ax.text(0, -0.15, f"{prob*100:.1f}%", ha='center', va='center',
            fontsize=26, fontweight='bold', color=color)
    label = "HIGH RISK" if prob > 0.6 else ("MEDIUM RISK" if prob > 0.35 else "LOW RISK")
    ax.text(0, -0.48, label, ha='center', fontsize=11, color=color, fontweight='bold')
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.7, 1.2)
    ax.axis('off')
    st.pyplot(fig, use_container_width=True)
    plt.close()

    if prob > 0.5:
        st.markdown(
            '<div class="churn-high"><b>⚠️ High Churn Risk</b><br>'
            'This customer is likely to churn. Consider offering a loyalty discount '
            'or upgrading to annual contract.</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="churn-low"><b>✅ Low Churn Risk</b><br>'
            'This customer is likely to stay. Standard retention strategy applies.</div>',
            unsafe_allow_html=True)

with right:
    st.markdown('<div class="section-title">📌 Top Churn Risk Factors</div>',
                unsafe_allow_html=True)
    factors = {
        'Month-to-month Contract': 0.35 if contract == 'Month-to-month' else -0.10,
        'Fiber Optic Internet': 0.20 if internet == 'Fiber optic' else -0.05,
        'Electronic Check Payment': 0.15 if payment == 'Electronic check' else -0.05,
        'No Online Security': 0.12 if online_sec == 'No' else -0.08,
        'Senior Citizen': 0.10 if senior == 'Yes' else -0.02,
        'Low Tenure': max(0, 0.20 - tenure/72 * 0.25),
        'High Monthly Charges': max(0, (monthly - 50)/70 * 0.15),
    }
    factor_df = pd.DataFrame(list(factors.items()), columns=['Factor', 'Impact'])
    factor_df = factor_df.sort_values('Impact', ascending=True)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    colors = ['#e05c3a' if v > 0 else '#2eaa6e' for v in factor_df['Impact']]
    ax.barh(factor_df['Factor'], factor_df['Impact'], color=colors,
            edgecolor='white', height=0.6)
    ax.axvline(0, color='gray', lw=0.8, ls='--')
    ax.set_title('Risk Factor Impact', fontweight='bold', fontsize=11)
    ax.set_xlabel('Impact on Churn Probability')
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

st.markdown("---")

# ── Row 3: Model Performance + Dataset Insights ──────────────────────────
tab1, tab2, tab3 = st.tabs(["📈 Model Performance", "🔍 SHAP Explainability", "📊 Data Insights"])

with tab1:
    st.subheader("Model Comparison")
    styled = metrics_df.style.highlight_max(
        subset=['ROC_AUC', 'CV_ROC_AUC', 'F1_Churn', 'Accuracy'],
        color='#d4edda').format(precision=4)
    st.dataframe(styled, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        img_path = BASE / 'outputs' / '06_roc_curves.png'
        if img_path.exists():
            st.image(str(img_path), caption='ROC Curves — All Models', use_column_width=True)
    with c2:
        img_path = BASE / 'outputs' / '07_confusion_matrix.png'
        if img_path.exists():
            st.image(str(img_path), caption='Confusion Matrix — Best Model', use_column_width=True)

with tab2:
    st.subheader("SHAP Feature Importance")
    c1, c2 = st.columns(2)
    with c1:
        img_path = BASE / 'outputs' / '11_shap_bar.png'
        if img_path.exists():
            st.image(str(img_path), caption='Mean |SHAP| — Top Features', use_column_width=True)
    with c2:
        img_path = BASE / 'outputs' / '10_shap_summary.png'
        if img_path.exists():
            st.image(str(img_path), caption='SHAP Beeswarm Plot', use_column_width=True)
    st.info("💡 **How to read SHAP:** Red dots = high feature value, Blue = low. "
            "Points right of center increase churn probability; left decrease it.")

with tab3:
    st.subheader("Dataset Insights")
    c1, c2 = st.columns(2)
    with c1:
        st.image(f'{BASE}/outputs/01_churn_distribution.png',
                 caption='Churn Distribution', use_column_width=True)
        st.image(f'{BASE}/outputs/03_tenure_distribution.png',
                 caption='Tenure by Churn', use_column_width=True)
    with c2:
        st.image(f'{BASE}/outputs/02_churn_by_contract.png',
                 caption='Churn by Contract Type', use_column_width=True)
        st.image(f'{BASE}/outputs/04_charges_vs_tenure.png',
                 caption='Monthly Charges vs Tenure', use_column_width=True)

st.markdown("---")
st.caption("Built by Sanjeev Reddy | Stack: Python · Scikit-learn · XGBoost · SHAP · Streamlit")
