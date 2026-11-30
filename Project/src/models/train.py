"""Train models with split-first preprocessing (avoids test-data leakage)."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from src.config import PATHS, MODEL_CONFIG
from src.data.make_dataset import normalize_columns
from src.features.build_features import build_features, make_preprocessor, FEATURE_COLS, TARGET_COL

MODEL_PATH=PATHS.models_dir/'churn_model.joblib'

def _evaluate(model,X,y):
    prob=model.predict_proba(X)[:,1]
    pred=(prob>=0.5).astype(int)
    return {'auc':float(roc_auc_score(y,prob)), 'average_precision':float(average_precision_score(y,prob)),
      'accuracy':float(accuracy_score(y,pred)), 'precision':float(precision_score(y,pred,zero_division=0)),
      'recall':float(recall_score(y,pred,zero_division=0)), 'f1':float(f1_score(y,pred,zero_division=0)),
      'confusion_matrix':confusion_matrix(y,pred).tolist(), 'classification_report':classification_report(y,pred,zero_division=0)}

def train_pipeline(df, config=None):
    df=normalize_columns(df)
    if 'churn' not in df: raise ValueError('Training dataset needs a churn target column (Yes/No or 0/1).')
    df['churn']=df['churn'].map({'Yes':1,'No':0}).fillna(df['churn']).astype(int)
    features=build_features(df)
    X=features[FEATURE_COLS]
    y=df['churn']
    cfg=config or MODEL_CONFIG
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=cfg.test_size,random_state=cfg.random_state,stratify=y)
    candidates={
      'Logistic Regression':Pipeline([('preprocessor',make_preprocessor()),('model',LogisticRegression(max_iter=1500,class_weight='balanced',random_state=cfg.random_state))]),
      'Random Forest':Pipeline([('preprocessor',make_preprocessor()),('model',RandomForestClassifier(n_estimators=250,max_depth=12,min_samples_leaf=2,class_weight='balanced',random_state=cfg.random_state,n_jobs=-1))])
    }
    metrics={}
    for name,pipe in candidates.items():
        pipe.fit(X_train,y_train)
        metrics[name]=_evaluate(pipe,X_test,y_test)
    best_name=max(metrics,key=lambda n:metrics[n]['auc'])
    best_model=candidates[best_name]
    bundle={'model':best_model,'model_name':best_name,'metrics':metrics[best_name], 'all_metrics':metrics,
      'feature_columns':FEATURE_COLS,'categorical_columns':__import__('src.features.build_features',fromlist=['CATEGORICAL_COLS']).CATEGORICAL_COLS,
      'numeric_columns':__import__('src.features.build_features',fromlist=['NUMERIC_COLS']).NUMERIC_COLS,
      'threshold':0.5}
    PATHS.models_dir.mkdir(parents=True,exist_ok=True)
    joblib.dump(bundle,MODEL_PATH)
    return {'best_model_name':best_name,'best_auc':metrics[best_name]['auc'],'all_results':metrics,'bundle':bundle}

def load_model(path=None):
    p=Path(path) if path else MODEL_PATH
    if not p.exists(): raise FileNotFoundError(f"Trained model not found at {p}. Run: python train_model.py")
    return joblib.load(p)
