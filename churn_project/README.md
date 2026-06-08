# 📊 Customer Churn Prediction
**End-to-end Data Science Project | Sanjeev Reddy**

---

## 🎯 Project Overview
Predicts which telecom customers are likely to churn using historical behavioral data.  
Covers the **complete DS pipeline**: EDA → Preprocessing → Modelling → Evaluation → SHAP Explainability → Streamlit Dashboard.

---

## 🗂️ Project Structure
```
churn_project/
├── data/
│   └── telco_churn.csv          # 7,043-row Telco dataset
├── src/
│   ├── generate_data.py         # Synthetic dataset generator
│   └── churn_pipeline.py        # Full ML pipeline
├── dashboard/
│   └── app.py                   # Streamlit web app
├── outputs/
│   ├── best_model.pkl           # Saved best model
│   ├── scaler.pkl               # Fitted StandardScaler
│   ├── feature_names.pkl        # Feature list
│   ├── model_metrics.csv        # All model results
│   └── *.png                    # EDA + evaluation plots
└── requirements.txt
```

---

## 🔬 Pipeline Steps

### 1. Data Generation / Loading
- 7,043 customers, 20 features (demographics, services, billing)
- 25.7% churn rate (class imbalance handled via SMOTE)

### 2. EDA
- Churn distribution, contract-type breakdown
- Tenure & monthly charges distributions
- Correlation heatmap

### 3. Preprocessing
- Label encoding of categorical features
- SMOTE oversampling on training set
- StandardScaler normalisation

### 4. Models Trained
| Model | Test ROC-AUC | CV ROC-AUC |
|---|---|---|
| Logistic Regression | 0.7034 | 0.8461 |
| Random Forest | 0.7428 | 0.8988 |
| **Gradient Boosting** ★ | **0.7503** | **0.9065** |
| XGBoost | 0.7381 | 0.9109 |

### 5. Explainability
- SHAP TreeExplainer on best model
- Beeswarm + bar importance plots
- Top churn drivers: **Contract type, Tenure, Monthly Charges, Internet Service**

### 6. Dashboard
Interactive Streamlit app with:
- Real-time churn probability gauge
- Customer risk factor breakdown
- Model performance tabs
- SHAP visualisations

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate data + train models
python src/generate_data.py
python src/churn_pipeline.py

# 3. Launch dashboard
streamlit run dashboard/app.py
```

---

## 🛠️ Tech Stack
`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `SHAP` · `imbalanced-learn` · `Matplotlib` · `Seaborn` · `Streamlit`

---

## 💡 Key Business Insights
1. **Month-to-month contracts** are the #1 churn predictor — customers on these contracts churn at 3× the rate of two-year contract holders.
2. **Fiber optic internet** users churn more — likely due to higher prices and competition.
3. **Low tenure customers** (< 12 months) are highest risk — early intervention is critical.
4. **Electronic check payment** correlates with churn — possibly indicates lower engagement.

---

## 📁 Dataset
Based on the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) structure.
