"""Dataset loaders and canonical column conversion."""
import pandas as pd
from pathlib import Path
from src.config import PATHS

COLUMN_MAP={
 'customerID':'customer_id','SeniorCitizen':'senior_citizen','Partner':'partner','Dependents':'dependents',
 'PhoneService':'phone_service','MultipleLines':'multiple_lines','InternetService':'internet_service',
 'OnlineSecurity':'online_security','OnlineBackup':'online_backup','DeviceProtection':'device_protection',
 'TechSupport':'tech_support','StreamingTV':'streaming_tv','StreamingMovies':'streaming_movies',
 'Contract':'contract','PaperlessBilling':'paperless_billing','PaymentMethod':'payment_method',
 'MonthlyCharges':'monthly_charges','TotalCharges':'total_charges','Churn':'churn'
}
REQUIRED_FEATURES=[
 'gender','senior_citizen','partner','dependents','tenure','phone_service','multiple_lines',
 'internet_service','online_security','online_backup','device_protection','tech_support',
 'streaming_tv','streaming_movies','contract','paperless_billing','payment_method',
 'monthly_charges','total_charges'
]

def normalize_columns(df):
    d=df.rename(columns=COLUMN_MAP).copy()
    # Support files that are already in the project's snake_case format.
    for col in REQUIRED_FEATURES:
        if col not in d.columns:
            raise ValueError(f"Missing required customer field: {col}")
    if 'customer_id' not in d:
        d['customer_id']=[f'UPLOAD_{i:06d}' for i in range(len(d))]
    d['senior_citizen']=pd.to_numeric(d['senior_citizen'],errors='coerce').fillna(0).astype(int)
    d['tenure']=pd.to_numeric(d['tenure'],errors='coerce').fillna(0).clip(0,72)
    d['monthly_charges']=pd.to_numeric(d['monthly_charges'],errors='coerce')
    d['total_charges']=pd.to_numeric(d['total_charges'],errors='coerce')
    d['total_charges']=d['total_charges'].fillna(d['monthly_charges']*d['tenure'])
    return d

def load_raw_data(filepath=None):
    if filepath is None:
        filepath=PATHS.data_raw/'WA_Fn-UseC_-Telco-Customer-Churn.csv'
        if not Path(filepath).exists(): filepath=PATHS.data_raw/'telecom_churn.csv'
    if not Path(filepath).exists():
        raise FileNotFoundError(f"Dataset file not found: {filepath}. The project ZIP should include the CSV in data/raw.")
    return normalize_columns(pd.read_csv(filepath))
