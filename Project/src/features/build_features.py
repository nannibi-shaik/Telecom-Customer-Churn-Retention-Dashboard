"""Leakage-safe feature engineering and preprocessing for churn models."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_COLS = [
    'gender','partner','dependents','phone_service','multiple_lines','internet_service',
    'online_security','online_backup','device_protection','tech_support','streaming_tv',
    'streaming_movies','contract','paperless_billing','payment_method','tenure_group'
]
NUMERIC_COLS = [
    'senior_citizen','tenure','monthly_charges','total_charges','charges_per_tenure',
    'total_charges_per_month','has_phone','has_internet','has_multiple_lines','num_services',
    'is_month_to_month','is_long_contract','is_electronic_check','is_auto_pay','is_senior',
    'has_partner','has_dependents'
]
TARGET_COL='churn'
ID_COL='customer_id'
FEATURE_COLS=CATEGORICAL_COLS+NUMERIC_COLS


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d=df.copy()
    d['tenure_group']=pd.cut(d['tenure'], bins=[-1,12,24,48,72], labels=['0-12','12-24','24-48','48-72'], include_lowest=True).astype('object').fillna('Unknown')
    d['charges_per_tenure']=d['monthly_charges']/(d['tenure'].clip(lower=0)+1)
    d['total_charges_per_month']=d['total_charges']/(d['tenure'].clip(lower=0)+1)
    d['has_phone']=(d['phone_service']=='Yes').astype(int)
    d['has_internet']=(d['internet_service']!='No').astype(int)
    d['has_multiple_lines']=(d['multiple_lines']=='Yes').astype(int)
    services=['online_security','online_backup','device_protection','tech_support','streaming_tv','streaming_movies']
    d['num_services']=d[services].eq('Yes').sum(axis=1)
    d['is_month_to_month']=(d['contract']=='Month-to-month').astype(int)
    d['is_long_contract']=(d['contract']=='Two year').astype(int)
    d['is_electronic_check']=(d['payment_method']=='Electronic check').astype(int)
    d['is_auto_pay']=d['payment_method'].isin(['Bank transfer (automatic)','Credit card (automatic)']).astype(int)
    d['is_senior']=d['senior_citizen'].astype(int)
    d['has_partner']=(d['partner']=='Yes').astype(int)
    d['has_dependents']=(d['dependents']=='Yes').astype(int)
    return d


def make_preprocessor():
    return ColumnTransformer([
        ('categorical',OneHotEncoder(handle_unknown='ignore'),CATEGORICAL_COLS),
        ('numeric',StandardScaler(),NUMERIC_COLS)
    ], remainder='drop')
