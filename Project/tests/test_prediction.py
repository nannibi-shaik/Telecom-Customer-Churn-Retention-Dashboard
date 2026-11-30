from src.data.make_dataset import load_raw_data
from src.models.predict import load_model_artifacts, predict_single, predict_batch

def test_single_and_batch_prediction():
    data=load_raw_data()
    bundle=load_model_artifacts()
    sample=data.iloc[0].drop(labels=['churn']).to_dict()
    p=predict_single(sample,bundle)
    assert 0 <= p <= 1
    batch=predict_batch(data.head(5),bundle)
    assert len(batch)==5
    assert batch['churn_probability'].between(0,1).all()
    assert set(batch['risk_level']).issubset({'LOW','MEDIUM','HIGH'})
