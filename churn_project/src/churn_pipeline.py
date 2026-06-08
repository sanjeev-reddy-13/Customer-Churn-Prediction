"""
churn_pipeline.py
End-to-end Customer Churn Prediction pipeline:
  1. EDA & Visualisations
  2. Preprocessing
  3. Model training (Logistic Regression, Random Forest, XGBoost)
  4. Evaluation (ROC-AUC, classification report, confusion matrix)
  5. SHAP explainability
  6. Save model + artifacts
"""

import warnings, joblib
from pathlib import Path
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap

# ── Paths (portable) ──────────────────────────────────────────────────────
# Use a project-relative base directory so the pipeline works for beginners
# regardless of where the repo is placed on disk. This finds the `churn_project`
# folder from this file's location (`churn_project/src`) and uses the sibling
# `data/` and `outputs/` directories for input/output artifacts.
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / 'data' / 'telco_churn.csv'
OUT  = BASE / 'outputs'
OUT.mkdir(parents=True, exist_ok=True)

if not DATA.exists():
    raise FileNotFoundError(
        f"Data file not found: {DATA}\nRun `python src/generate_data.py` first to create the dataset.")

PALETTE = {'No': '#3266ad', 'Yes': '#e05c3a'}
plt.rcParams.update({'figure.dpi': 150, 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})

# ══════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1 — Loading data")
print("=" * 60)
df = pd.read_csv(DATA)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
print(f"Shape: {df.shape}")
print(df['Churn'].value_counts(normalize=True).round(3))

# ══════════════════════════════════════════════════════════════════════════
# 2. EDA VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════
print("\nSTEP 2 — EDA plots")

# 2a. Churn distribution
fig, ax = plt.subplots(figsize=(5, 4))
counts = df['Churn'].value_counts()
bars = ax.bar(counts.index, counts.values,
              color=[PALETTE[c] for c in counts.index], width=0.5, edgecolor='white')
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
            f'{val:,}\n({val/len(df)*100:.1f}%)', ha='center', va='bottom', fontsize=10)
ax.set_title('Churn Distribution', fontweight='bold')
ax.set_ylabel('Customers')
ax.set_ylim(0, counts.max() * 1.2)
plt.tight_layout()
plt.savefig(f'{OUT}/01_churn_distribution.png')
plt.close()

# 2b. Churn by Contract Type
fig, ax = plt.subplots(figsize=(7, 4))
ct = df.groupby(['Contract', 'Churn']).size().unstack(fill_value=0)
ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
ct_pct.plot(kind='bar', ax=ax, color=[PALETTE['No'], PALETTE['Yes']],
            edgecolor='white', rot=0, width=0.6)
ax.set_title('Churn Rate by Contract Type', fontweight='bold')
ax.set_ylabel('Percentage (%)')
ax.set_xlabel('')
ax.legend(['No Churn', 'Churned'], frameon=False)
plt.tight_layout()
plt.savefig(f'{OUT}/02_churn_by_contract.png')
plt.close()

# 2c. Tenure distribution by churn
fig, ax = plt.subplots(figsize=(8, 4))
for label, color in PALETTE.items():
    subset = df[df['Churn'] == label]['tenure']
    ax.hist(subset, bins=30, alpha=0.65, label=f'Churn={label}',
            color=color, edgecolor='white')
ax.set_title('Tenure Distribution by Churn', fontweight='bold')
ax.set_xlabel('Tenure (months)')
ax.set_ylabel('Count')
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(f'{OUT}/03_tenure_distribution.png')
plt.close()

# 2d. Monthly Charges vs Tenure scatter
fig, ax = plt.subplots(figsize=(8, 5))
for label, color in PALETTE.items():
    sub = df[df['Churn'] == label]
    ax.scatter(sub['tenure'], sub['MonthlyCharges'],
               alpha=0.25, s=12, color=color, label=f'Churn={label}')
ax.set_title('Monthly Charges vs Tenure', fontweight='bold')
ax.set_xlabel('Tenure (months)')
ax.set_ylabel('Monthly Charges ($)')
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(f'{OUT}/04_charges_vs_tenure.png')
plt.close()

# 2e. Correlation heatmap (numeric)
fig, ax = plt.subplots(figsize=(6, 5))
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='Blues',
            mask=mask, ax=ax, linewidths=0.5, cbar_kws={'shrink': 0.7})
ax.set_title('Correlation Heatmap', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT}/05_correlation_heatmap.png')
plt.close()

print("  EDA plots saved.")

# ══════════════════════════════════════════════════════════════════════════
# 3. PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════
print("\nSTEP 3 — Preprocessing")

df_model = df.drop(columns=['customerID'])
df_model['Churn'] = (df_model['Churn'] == 'Yes').astype(int)

cat_cols = df_model.select_dtypes(include='object').columns.tolist()
le = LabelEncoder()
for col in cat_cols:
    df_model[col] = le.fit_transform(df_model[col])

X = df_model.drop(columns=['Churn'])
y = df_model['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

# SMOTE to handle class imbalance on train set
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_sm)
X_test_sc  = scaler.transform(X_test)

print(f"  Train size: {X_train_sc.shape}, Test size: {X_test_sc.shape}")
print(f"  After SMOTE — class balance: {pd.Series(y_train_sm).value_counts().to_dict()}")

# ══════════════════════════════════════════════════════════════════════════
# 4. MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════
print("\nSTEP 4 — Training models")

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, C=0.5),
    'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=10,
                                                  random_state=42, n_jobs=-1),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=150, learning_rate=0.08,
                                                      max_depth=4, random_state=42),
    'XGBoost':             xgb.XGBClassifier(n_estimators=200, learning_rate=0.08,
                                              max_depth=5, subsample=0.8,
                                              colsample_bytree=0.8,
                                              use_label_encoder=False,
                                              eval_metric='logloss',
                                              random_state=42, n_jobs=-1),
}

results = {}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    model.fit(X_train_sc, y_train_sm)
    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:, 1]
    roc     = roc_auc_score(y_test, y_proba)
    cv      = cross_val_score(model, X_train_sc, y_train_sm,
                              cv=skf, scoring='roc_auc', n_jobs=-1).mean()
    results[name] = {
        'model': model, 'y_pred': y_pred, 'y_proba': y_proba,
        'roc_auc': roc, 'cv_roc_auc': cv,
        'report': classification_report(y_test, y_pred, output_dict=True)
    }
    print(f"  {name:25s} | ROC-AUC: {roc:.4f} | CV ROC-AUC: {cv:.4f}")

best_name = max(results, key=lambda k: results[k]['roc_auc'])
best      = results[best_name]
print(f"\n  ★ Best model: {best_name} (ROC-AUC={best['roc_auc']:.4f})")

# ══════════════════════════════════════════════════════════════════════════
# 5. EVALUATION PLOTS
# ══════════════════════════════════════════════════════════════════════════
print("\nSTEP 5 — Evaluation plots")

# 5a. ROC curves — all models
fig, ax = plt.subplots(figsize=(7, 5))
colors = ['#3266ad', '#e05c3a', '#2eaa6e', '#9b59b6']
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
    ax.plot(fpr, tpr, lw=2, color=color,
            label=f"{name} (AUC={res['roc_auc']:.3f})")
ax.plot([0,1],[0,1],'--', color='gray', lw=1)
ax.set_title('ROC Curves — All Models', fontweight='bold')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend(fontsize=9, frameon=False)
plt.tight_layout()
plt.savefig(f'{OUT}/06_roc_curves.png')
plt.close()

# 5b. Confusion matrix (best model)
fig, ax = plt.subplots(figsize=(5, 4))
cm = confusion_matrix(y_test, best['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['No Churn', 'Churned'],
            yticklabels=['No Churn', 'Churned'],
            linewidths=0.5)
ax.set_title(f'Confusion Matrix — {best_name}', fontweight='bold')
ax.set_ylabel('Actual')
ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig(f'{OUT}/07_confusion_matrix.png')
plt.close()

# 5c. Model comparison bar chart
fig, ax = plt.subplots(figsize=(7, 4))
names = list(results.keys())
aucs  = [results[n]['roc_auc'] for n in names]
cv_aucs = [results[n]['cv_roc_auc'] for n in names]
x = np.arange(len(names))
bars1 = ax.bar(x - 0.2, aucs,   width=0.35, label='Test ROC-AUC',  color='#3266ad')
bars2 = ax.bar(x + 0.2, cv_aucs, width=0.35, label='CV ROC-AUC',   color='#e05c3a', alpha=0.8)
for bar in bars1 + bars2:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=9)
ax.set_ylim(0.75, 1.0)
ax.set_title('Model Comparison — ROC-AUC', fontweight='bold')
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(f'{OUT}/08_model_comparison.png')
plt.close()

# 5d. Precision-Recall curve (best)
fig, ax = plt.subplots(figsize=(6, 4))
prec, rec, _ = precision_recall_curve(y_test, best['y_proba'])
ap = average_precision_score(y_test, best['y_proba'])
ax.plot(rec, prec, color='#3266ad', lw=2, label=f'AP={ap:.3f}')
ax.axhline(y_test.mean(), ls='--', color='gray', lw=1, label='Baseline')
ax.set_title(f'Precision-Recall — {best_name}', fontweight='bold')
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(f'{OUT}/09_precision_recall.png')
plt.close()

print("  Evaluation plots saved.")

# ══════════════════════════════════════════════════════════════════════════
# 6. SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════
print("\nSTEP 6 — SHAP explainability")

best_model = best['model']

# Use TreeExplainer for tree-based, LinearExplainer for LR
if best_name == 'Logistic Regression':
    explainer   = shap.LinearExplainer(best_model, X_train_sc)
    shap_values = explainer.shap_values(X_test_sc)
else:
    explainer   = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test_sc)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

feature_names = X.columns.tolist()

# 6a. SHAP summary (beeswarm)
plt.figure(figsize=(9, 6))
shap.summary_plot(shap_values, X_test_sc,
                  feature_names=feature_names, show=False, max_display=15)
plt.title(f'SHAP Feature Importance — {best_name}', fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(f'{OUT}/10_shap_summary.png', bbox_inches='tight')
plt.close()

# 6b. SHAP bar (mean |SHAP|)
shap_mean = np.abs(shap_values).mean(axis=0)
shap_df   = pd.DataFrame({'feature': feature_names, 'importance': shap_mean})
shap_df   = shap_df.sort_values('importance', ascending=True).tail(12)

fig, ax = plt.subplots(figsize=(7, 6))
bars = ax.barh(shap_df['feature'], shap_df['importance'],
               color='#3266ad', edgecolor='white', height=0.6)
for bar, val in zip(bars, shap_df['importance']):
    ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=8)
ax.set_title(f'Mean |SHAP| — Top 12 Features\n({best_name})', fontweight='bold')
ax.set_xlabel('Mean |SHAP value|')
plt.tight_layout()
plt.savefig(f'{OUT}/11_shap_bar.png', bbox_inches='tight')
plt.close()

print("  SHAP plots saved.")

# ══════════════════════════════════════════════════════════════════════════
# 7. SAVE ARTIFACTS
# ══════════════════════════════════════════════════════════════════════════
print("\nSTEP 7 — Saving model artifacts")

joblib.dump(best_model, f'{OUT}/best_model.pkl')
joblib.dump(scaler,     f'{OUT}/scaler.pkl')
joblib.dump(feature_names, f'{OUT}/feature_names.pkl')

# Save model metrics summary
metrics_rows = []
for name, res in results.items():
    rep = res['report']
    metrics_rows.append({
        'Model': name,
        'ROC_AUC': round(res['roc_auc'], 4),
        'CV_ROC_AUC': round(res['cv_roc_auc'], 4),
        'Precision_Churn': round(rep['1']['precision'], 4),
        'Recall_Churn': round(rep['1']['recall'], 4),
        'F1_Churn': round(rep['1']['f1-score'], 4),
        'Accuracy': round(rep['accuracy'], 4),
    })
metrics_df = pd.DataFrame(metrics_rows)
metrics_df.to_csv(f'{OUT}/model_metrics.csv', index=False)

print(f"\n{'='*60}")
print("PIPELINE COMPLETE")
print(f"{'='*60}")
print(metrics_df.to_string(index=False))
print(f"\nAll artifacts saved to: {OUT}")
