"""Model prediction helpers."""
import pandas as pd
from src.models.train import load_model
from src.data.make_dataset import normalize_columns
from src.features.build_features import build_features, FEATURE_COLS
from src.models.simulation import get_risk_factors, simulate_retention_offer

def load_model_artifacts(model_path=None):
    bundle=load_model(model_path)
    return bundle

def _customer_frame(customer_data):
    d=pd.DataFrame([customer_data])
    d=normalize_columns(d)
    return build_features(d)[FEATURE_COLS]

def predict_single(customer_data,artifacts=None):
    artifacts=artifacts or load_model_artifacts()
    return float(artifacts['model'].predict_proba(_customer_frame(customer_data))[:,1][0])

def predict_batch(df,artifacts=None):
    artifacts=artifacts or load_model_artifacts()
    d=normalize_columns(df)
    X=build_features(d)[FEATURE_COLS]
    probs=artifacts['model'].predict_proba(X)[:,1]
    out=d.copy()
    out['churn_probability']=probs
    out['risk_level']=pd.cut(probs,bins=[-0.000001,0.30,0.50,1.000001],labels=['LOW','MEDIUM','HIGH']).astype(str)
    return out

def predict_from_csv(input_path,output_path=None,artifacts=None):
    df=pd.read_csv(input_path)
    result=predict_batch(df,artifacts)
    if output_path is None: output_path='churn_scores.csv'
    result.to_csv(output_path,index=False)
    return result
