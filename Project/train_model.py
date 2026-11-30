from src.data.make_dataset import load_raw_data
from src.models.train import train_pipeline
if __name__=='__main__':
    df=load_raw_data()
    result=train_pipeline(df)
    print('Training complete.')
    print(f"Best model: {result['best_model_name']} | Hold-out ROC-AUC: {result['best_auc']:.4f}")
    for name,metrics in result['all_results'].items():
        print(f"{name}: AUC={metrics['auc']:.4f}, Recall={metrics['recall']:.4f}, Precision={metrics['precision']:.4f}, F1={metrics['f1']:.4f}")
