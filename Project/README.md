# ChurnGuard — Telecom Customer Churn & Retention Dashboard

An end-to-end portfolio project using the public IBM Telco Customer Churn dataset. Includes data preprocessing, train/test split, Logistic Regression and Random Forest comparison, customer risk scoring, batch scoring, dashboard analytics, and a transparent assumption-based retention-offer scenario simulator.

## Quick start (Windows)
1. Extract the ZIP file.
2. Install Python 3.10 or newer (check **Add Python to PATH** during installation).
3. Double-click `run_dashboard.bat`.
4. The script creates a virtual environment, installs dependencies, trains/evaluates the models, and launches Streamlit.
5. Open the local address shown in the terminal (usually http://localhost:8501).

## Quick start (Mac/Linux)
From the project folder, run:
```bash
chmod +x run_dashboard.sh
./run_dashboard.sh
```

## Manual setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
streamlit run dashboard/app.py
```

## Tabs
- **Score customer:** input a customer profile and view predicted churn probability.
- **Batch scoring:** upload a CSV with either the original IBM/Kaggle field names or snake_case fields; customer ID is optional. Download the scored CSV.
- **Offer simulator:** compare scenario estimates based on stated assumptions. These are not causal predictions because the training dataset does not include retention-offer outcomes.
- **Insights:** explore churn patterns and hold-out model metrics.

## Data
The included dataset is the public IBM/Kaggle Telco Customer Churn sample (7,043 records). It is historical sample data, not live company data. The source CSV is included under `data/raw/`.

## Model methodology
- Stratified 80/20 train/test split is performed **before** preprocessing is fit.
- Categorical features use OneHotEncoder with unknown-category handling.
- Numeric engineered features are standardized by a scaler fitted on the training subset only.
- Logistic Regression and Random Forest are compared using hold-out ROC-AUC. The higher-AUC model is saved.
- Reported metrics include ROC-AUC, average precision, accuracy, precision, recall, and F1 at a 0.50 threshold.
- Risk bands (<30%, 30–50%, ≥50%) are dashboard display bands, not optimized decision thresholds.
- Risk indicators are simple rules and are not individual model explanations.
- Retention offer results are illustrative assumption-based scenarios, not validated treatment effects.

## Files
- `dashboard/app.py` — Streamlit dashboard
- `src/data/make_dataset.py` — CSV loading and canonical column mapping
- `src/features/build_features.py` — feature engineering and preprocessing definition
- `src/models/train.py` — train/test split, model training, comparison, artifact saving
- `src/models/predict.py` — single and batch prediction
- `src/models/simulation.py` — transparent retention scenario assumptions
- `train_model.py` — model training entry point
- `models/churn_model.joblib` — generated model bundle (created by training)


## Windows with Python 3.15

This version of the project is prepared for Python 3.15.x.

1. Install Python 3.15 (64-bit) and the Windows Python Launcher (`py`).
2. Extract this project ZIP.
3. Open the `Project` folder in File Explorer, enter `cmd` in the address bar, and press Enter.
4. Run `run_dashboard.bat`. The script uses `py -3.15`, recreates a mismatched `.venv`, installs compatible dependencies, trains the model, and launches Streamlit.
5. Open the local URL printed in the terminal (normally http://localhost:8501).

Manual setup (if needed):

```cmd
py -3.15 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run dashboard\app.py
```

Dependency minimums for Python 3.15 compatibility include pandas 3.0.6+, NumPy 2.5+, scikit-learn 1.9.1+, Streamlit 1.67+, and PyArrow 26+.
