"""
generate_data.py
Generates a realistic Telco-style customer churn dataset (7,043 rows).
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 7043

def generate_churn_dataset(n=N):
    tenure = np.random.randint(0, 73, n)
    contract = np.random.choice(['Month-to-month', 'One year', 'Two year'],
                                n, p=[0.55, 0.25, 0.20])
    monthly_charges = np.round(
        np.where(contract == 'Month-to-month',
                 np.random.uniform(45, 110, n),
                 np.where(contract == 'One year',
                          np.random.uniform(35, 90, n),
                          np.random.uniform(20, 75, n))), 2)

    total_charges = np.round(tenure * monthly_charges + np.random.normal(0, 50, n), 2)
    total_charges = np.clip(total_charges, 0, None)

    internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'],
                                        n, p=[0.34, 0.44, 0.22])
    payment_method = np.random.choice(
        ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
        n, p=[0.34, 0.23, 0.22, 0.21])

    gender         = np.random.choice(['Male', 'Female'], n)
    senior_citizen = np.random.choice([0, 1], n, p=[0.84, 0.16])
    partner        = np.random.choice(['Yes', 'No'], n, p=[0.48, 0.52])
    dependents     = np.random.choice(['Yes', 'No'], n, p=[0.30, 0.70])
    phone_service  = np.random.choice(['Yes', 'No'], n, p=[0.90, 0.10])
    multiple_lines = np.where(phone_service == 'No', 'No phone service',
                              np.random.choice(['Yes', 'No'], n, p=[0.42, 0.58]))

    def inet_feature(name, p_yes=0.45):
        return np.where(internet_service == 'No', 'No internet service',
                        np.random.choice(['Yes', 'No'], n, p=[p_yes, 1-p_yes]))

    online_security   = inet_feature('online_security', 0.29)
    online_backup     = inet_feature('online_backup', 0.34)
    device_protection = inet_feature('device_protection', 0.34)
    tech_support      = inet_feature('tech_support', 0.29)
    streaming_tv      = inet_feature('streaming_tv', 0.38)
    streaming_movies  = inet_feature('streaming_movies', 0.39)
    paperless_billing = np.random.choice(['Yes', 'No'], n, p=[0.59, 0.41])

    # Churn probability model: logistic-inspired
    churn_prob = (
        0.35 * (contract == 'Month-to-month').astype(float)
        + 0.20 * (internet_service == 'Fiber optic').astype(float)
        + 0.15 * (payment_method == 'Electronic check').astype(float)
        + 0.10 * (senior_citizen == 1).astype(float)
        - 0.25 * np.clip(tenure / 72, 0, 1)
        + 0.10 * (monthly_charges / 120)
        - 0.10 * (online_security == 'Yes').astype(float)
        - 0.08 * (tech_support == 'Yes').astype(float)
        + np.random.normal(0, 0.08, n)
    )
    churn_prob = np.clip(churn_prob, 0.02, 0.95)
    churn = (np.random.rand(n) < churn_prob).astype(int)

    customer_ids = [f"C{str(i+1).zfill(5)}" for i in range(n)]

    df = pd.DataFrame({
        'customerID': customer_ids,
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        'Churn': np.where(churn == 1, 'Yes', 'No')
    })
    return df

if __name__ == '__main__':
    df = generate_churn_dataset()
    # Save to the repo `data/` directory relative to this file so beginners
    # running the script don't need to edit absolute paths.
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    out_path = os.path.join(base, 'data', 'telco_churn.csv')
    df.to_csv(out_path, index=False)
    print(f"Dataset saved: {out_path} ({df.shape})")
    print(df['Churn'].value_counts())
