"""ChurnGuard - Telecom Customer Churn & Retention Dashboard."""
from pathlib import Path
import sys

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Locate the project root (the folder that contains src/).
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR if (APP_DIR / "src").exists() else APP_DIR.parent
if not (ROOT / "src").exists():
    # Common layout: app.py is inside a nested dashboard folder.
    ROOT = next((p for p in APP_DIR.parents if (p / "src").exists()), ROOT)
sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="ChurnGuard | Customer Retention",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.data.make_dataset import load_raw_data, normalize_columns  # noqa: E402
from src.models.train import train_pipeline, MODEL_PATH  # noqa: E402
from src.models.predict import load_model_artifacts, predict_single, predict_batch  # noqa: E402
from src.models.simulation import OFFERS, simulate_retention_offer, get_risk_factors  # noqa: E402

# ---------- Styling ----------
st_style = """<style>
    .block-container {padding-top: 1.35rem; padding-bottom: 2rem;}
    .cg-hero {padding: 1.25rem 1.5rem; border-radius: 16px;
      background: linear-gradient(115deg,#13294b,#245c98); color: #fff; margin-bottom: .75rem;}
    .cg-hero h1 {margin: 0; font-size: 2rem;}
    .cg-hero p {margin: .35rem 0 0; opacity: .88;}
    div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.20);
      border-radius: 12px; padding: .75rem 1rem;}
    .cg-note {font-size: .88rem; opacity: .8;}
</style>"""
st.markdown(st_style, unsafe_allow_html=True)
st.markdown(
    '<div class="cg-hero"><h1>🛡️ ChurnGuard</h1>'
    '<p>Telecom customer churn prediction, risk analysis & retention scenarios</p></div>',
    unsafe_allow_html=True,
)

# ---------- Load data/model safely ----------
@st.cache_data(show_spinner="Loading customer data...")
def load_data():
    return load_raw_data()

@st.cache_resource(show_spinner="Loading churn prediction model...")
def get_bundle():
    if not MODEL_PATH.exists():
        train_pipeline(load_data())
    return load_model_artifacts()

try:
    df = load_data()
    bundle = get_bundle()
    model = bundle["model"]
except Exception as exc:
    st.error("ChurnGuard couldn't load the dataset or model.")
    st.exception(exc)
    st.stop()

metrics = bundle.get("metrics", {})
auc = metrics.get("auc")
st.caption(
    f"Model: **{bundle.get('model_name', 'Loaded model')}**  ·  "
    + (f"Hold-out ROC-AUC: **{auc:.3f}**" if isinstance(auc, (int, float)) else "Model evaluation metrics unavailable")
)

# ---------- Helpers ----------
def churn_to_numeric(values):
    """Convert common churn labels to 0/1 while leaving unknowns as NaN."""
    return values.astype(str).str.strip().str.lower().map(
        {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0}
    )


def risk_label(probability):
    if probability >= 0.50:
        return "HIGH", "🔴"
    if probability >= 0.30:
        return "MEDIUM", "🟡"
    return "LOW", "🟢"


def customer_form(prefix=""):
    with st.expander("Customer profile", expanded=True):
        left, right = st.columns(2)
        with left:
            gender = st.selectbox("Gender", ["Female", "Male"], key=prefix + "gender")
            senior = st.selectbox("Senior citizen", ["No", "Yes"], key=prefix + "senior")
            partner = st.selectbox("Partner", ["Yes", "No"], key=prefix + "partner")
            dependents = st.selectbox("Dependents", ["Yes", "No"], key=prefix + "dependents")
            tenure = st.slider("Tenure (months)", 0, 72, 12, key=prefix + "tenure")
            phone = st.selectbox("Phone service", ["Yes", "No"], key=prefix + "phone")
            multiple = st.selectbox("Multiple lines", ["Yes", "No", "No phone service"], key=prefix + "multi")
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], key=prefix + "internet")
        with right:
            service_options = ["No internet service"] if internet == "No" else ["Yes", "No"]
            security = st.selectbox("Online security", service_options, key=prefix + "security")
            backup = st.selectbox("Online backup", service_options, key=prefix + "backup")
            device = st.selectbox("Device protection", service_options, key=prefix + "device")
            tech = st.selectbox("Tech support", service_options, key=prefix + "tech")
            tv = st.selectbox("Streaming TV", service_options, key=prefix + "tv")
            movies = st.selectbox("Streaming movies", service_options, key=prefix + "movies")
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key=prefix + "contract")
            paperless = st.selectbox("Paperless billing", ["Yes", "No"], key=prefix + "paperless")
            payment = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                key=prefix + "payment",
            )
            monthly = st.number_input("Monthly charges ($)", 18.0, 120.0, 65.0, 1.0, key=prefix + "monthly")
            total_default = float(monthly * tenure)
            total = st.number_input("Total charges ($)", 0.0, 9000.0, total_default, 25.0, key=prefix + "total")

    return {
        "customer_id": "DASHBOARD_CUSTOMER", "gender": gender,
        "senior_citizen": int(senior == "Yes"), "partner": partner,
        "dependents": dependents, "tenure": tenure, "phone_service": phone,
        "multiple_lines": multiple, "internet_service": internet,
        "online_security": security, "online_backup": backup,
        "device_protection": device, "tech_support": tech,
        "streaming_tv": tv, "streaming_movies": movies,
        "contract": contract, "paperless_billing": paperless,
        "payment_method": payment, "monthly_charges": monthly,
        "total_charges": total,
    }

# ---------- Sidebar ----------
with st.sidebar:
    st.title("⚙️ Project controls")
    st.markdown("### Risk bands")
    st.markdown("🟢 **Low:** under 30%  \n🟡 **Medium:** 30%–49.9%  \n🔴 **High:** 50% or above")
    st.divider()
    if st.button("🔄 Retrain model", use_container_width=True):
        try:
            with st.spinner("Training and evaluating models..."):
                result = train_pipeline(load_data())
            st.cache_resource.clear()
            st.success(f"Model trained. Best model: {result.get('best_model_name', 'updated')}")
            st.rerun()
        except Exception as exc:
            st.error("Model training failed.")
            st.exception(exc)
    if st.button("↻ Reload data & model", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    st.caption("Dataset: public IBM Telco Customer Churn sample. This dashboard is a demonstration, not live telecom data.")

# ---------- Tabs ----------
tab_score, tab_batch, tab_offer, tab_insights = st.tabs(
    ["🎯 Customer scoring", "📋 Batch scoring", "🎁 Offer simulator", "📊 Business insights"]
)

with tab_score:
    form_col, result_col = st.columns([1.05, 0.95], gap="large")
    with form_col:
        customer = customer_form("score_")
    with result_col:
        st.subheader("Churn prediction")
        try:
            probability = float(predict_single(customer, bundle))
            segment, symbol = risk_label(probability)
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=probability * 100,
                number={"suffix": "%", "font": {"size": 38}},
                title={"text": "Estimated churn probability"},
                gauge={
                    "axis": {"range": [0, 100], "ticksuffix": "%"},
                    "steps": [
                        {"range": [0, 30], "color": "#d9f2df"},
                        {"range": [30, 50], "color": "#fff0c2"},
                        {"range": [50, 100], "color": "#f8d7da"},
                    ],
                    "bar": {"color": "#16803c" if probability < .30 else "#b7791f" if probability < .50 else "#b42318"},
                },
            ))
            gauge.update_layout(height=290, margin=dict(l=18, r=18, t=45, b=10))
            st.plotly_chart(gauge, use_container_width=True)
            st.metric("Risk category", f"{symbol} {segment}")
            st.progress(min(max(probability, 0.0), 1.0), text=f"Risk score: {probability:.1%}")
            st.subheader("Rule-based risk indicators")
            indicators = get_risk_factors(customer)
            if indicators:
                for indicator in indicators:
                    st.markdown(f"- {indicator}")
            else:
                st.success("No indicators in the simple rules were triggered.")
            st.caption("Risk indicators are descriptive rules, not explanations of the model's prediction. Risk cutoffs are operational choices.")
        except Exception as exc:
            st.error("Unable to score this customer with the current model.")
            st.exception(exc)

with tab_batch:
    st.subheader("Score a customer file")
    st.write("Upload a CSV using the dataset's original column names or this project's snake_case names. A churn target and customer ID are optional.")
    upload = st.file_uploader("Customer CSV file", type=["csv"], key="batch_upload")
    if upload is not None:
        try:
            batch = normalize_columns(pd.read_csv(upload))
            st.success(f"CSV loaded successfully: **{len(batch):,} rows**")
            st.dataframe(batch.head(10), use_container_width=True, hide_index=True)
            if st.button("▶ Score uploaded customers", type="primary"):
                scored = predict_batch(batch, bundle)
                counts = scored["risk_level"].value_counts()
                high, medium, low = st.columns(3)
                high.metric("🔴 High risk", int(counts.get("HIGH", 0)))
                medium.metric("🟡 Medium risk", int(counts.get("MEDIUM", 0)))
                low.metric("🟢 Low risk", int(counts.get("LOW", 0)))
                display_columns = [c for c in ["customer_id", "churn_probability", "risk_level"] if c in scored.columns]
                st.dataframe(scored[display_columns], use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇ Download scored CSV", scored.to_csv(index=False).encode("utf-8"),
                    file_name="churnguard_customer_scores.csv", mime="text/csv", type="primary",
                )
        except Exception as exc:
            st.error(f"Could not process this CSV: {exc}")

with tab_offer:
    st.subheader("Retention offer scenario")
    st.warning("Illustrative simulation only. Offer impacts are assumptions; the churn model was not trained on offer outcomes, so this is not a causal estimate.")
    offer_left, offer_right = st.columns(2, gap="large")
    with offer_left:
        tenure_sim = st.slider("Customer tenure (months)", 0, 72, 12, key="sim_tenure")
        contract_sim = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"], key="sim_contract")
        internet_sim = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], key="sim_internet")
        service_opts = ["No internet service"] if internet_sim == "No" else ["Yes", "No"]
        tech_sim = st.selectbox("Tech support", service_opts, key="sim_tech")
        payment_sim = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], key="sim_payment")
        charge_sim = st.number_input("Monthly charges ($)", 18.0, 120.0, 65.0, 1.0, key="sim_charge")
    sim_customer = {
        "customer_id": "SIM", "gender": "Female", "senior_citizen": 0,
        "partner": "Yes", "dependents": "No", "tenure": tenure_sim,
        "phone_service": "Yes", "multiple_lines": "No", "internet_service": internet_sim,
        "online_security": "No" if internet_sim != "No" else "No internet service",
        "online_backup": "No" if internet_sim != "No" else "No internet service",
        "device_protection": "No" if internet_sim != "No" else "No internet service",
        "tech_support": tech_sim,
        "streaming_tv": "No" if internet_sim != "No" else "No internet service",
        "streaming_movies": "No" if internet_sim != "No" else "No internet service",
        "contract": contract_sim, "paperless_billing": "Yes", "payment_method": payment_sim,
        "monthly_charges": charge_sim, "total_charges": charge_sim * tenure_sim,
    }
    with offer_right:
        baseline = float(predict_single(sim_customer, bundle))
        selected_offer = st.selectbox("Select illustrative offer", OFFERS)
        scenario_risk = float(simulate_retention_offer(baseline, selected_offer, tenure_sim, charge_sim))
        st.metric("Baseline model risk", f"{baseline:.1%}")
        st.metric("Scenario risk", f"{scenario_risk:.1%}", delta=f"{scenario_risk - baseline:+.1%}", delta_color="inverse")
        scenario_rows = [
            {"Offer": offer, "Scenario risk": simulate_retention_offer(baseline, offer, tenure_sim, charge_sim)}
            for offer in OFFERS
        ]
        scenario_df = pd.DataFrame(scenario_rows)
        chart = px.bar(scenario_df, x="Offer", y="Scenario risk", text_auto=".1%", title="Assumption-based offer comparison")
        chart.update_yaxes(tickformat=".0%", range=[0, 1])
        chart.update_layout(xaxis_tickangle=-25, margin=dict(t=45, b=20))
        st.plotly_chart(chart, use_container_width=True)

with tab_insights:
    st.subheader("Customer base overview")
    if "churn" not in df.columns:
        st.warning("The dataset doesn't contain a churn column, so churn-specific insights are unavailable.")
    else:
        churn_num = churn_to_numeric(df["churn"])
        valid_churn = churn_num.dropna()
        churn_rate = float(valid_churn.mean()) if len(valid_churn) else float("nan")
        customers = len(df)
        avg_tenure = pd.to_numeric(df.get("tenure"), errors="coerce").mean() if "tenure" in df else float("nan")
        avg_monthly = pd.to_numeric(df.get("monthly_charges"), errors="coerce").mean() if "monthly_charges" in df else float("nan")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total customers", f"{customers:,}")
        k2.metric("Churn rate", f"{churn_rate:.1%}" if pd.notna(churn_rate) else "N/A")
        k3.metric("Average tenure", f"{avg_tenure:.1f} months" if pd.notna(avg_tenure) else "N/A")
        k4.metric("Avg. monthly charge", f"${avg_monthly:,.2f}" if pd.notna(avg_monthly) else "N/A")

        insight_left, insight_right = st.columns(2, gap="large")
        plot_df = df.copy()
        plot_df["churn_numeric"] = churn_num
        with insight_left:
            if "tenure" in plot_df:
                fig = px.histogram(plot_df, x="tenure", color="churn", nbins=18, barmode="overlay", opacity=.7,
                                   title="Tenure distribution by churn", labels={"churn": "Churn", "tenure": "Tenure (months)"})
                st.plotly_chart(fig, use_container_width=True)
            if "contract" in plot_df:
                rates = plot_df.groupby("contract", dropna=False)["churn_numeric"].mean().reset_index()
                fig = px.bar(rates, x="contract", y="churn_numeric", text_auto=".1%", title="Churn rate by contract",
                             labels={"churn_numeric": "Churn rate", "contract": "Contract type"})
                fig.update_yaxes(tickformat=".0%", range=[0, 1])
                st.plotly_chart(fig, use_container_width=True)
        with insight_right:
            if "payment_method" in plot_df:
                rates = plot_df.groupby("payment_method", dropna=False)["churn_numeric"].mean().reset_index()
                fig = px.bar(rates, x="payment_method", y="churn_numeric", text_auto=".1%", title="Churn rate by payment method",
                             labels={"churn_numeric": "Churn rate", "payment_method": "Payment method"})
                fig.update_yaxes(tickformat=".0%", range=[0, 1])
                fig.update_layout(xaxis_tickangle=-25)
                st.plotly_chart(fig, use_container_width=True)
            st.subheader("Model evaluation (hold-out)")
            if metrics:
                metric_names = ["auc", "average_precision", "accuracy", "precision", "recall", "f1"]
                available = {name: metrics[name] for name in metric_names if name in metrics}
                st.dataframe(pd.DataFrame([available]).round(3), use_container_width=True, hide_index=True)
            else:
                st.info("Model evaluation metrics are not available in the saved artifacts.")

            try:
                preprocessor = model.named_steps["preprocessor"]
                estimator = model.named_steps["model"]
                feature_names = preprocessor.get_feature_names_out()
                if hasattr(estimator, "feature_importances_"):
                    importance_values = estimator.feature_importances_
                    importance_label = "Feature importance"
                elif hasattr(estimator, "coef_"):
                    importance_values = abs(estimator.coef_[0])
                    importance_label = "Absolute coefficient (not a probability effect)"
                else:
                    importance_values = None
                if importance_values is not None:
                    importance = pd.DataFrame({"feature": feature_names, "importance": importance_values})
                    importance = importance.nlargest(12, "importance").sort_values("importance")
                    fig = px.bar(importance, x="importance", y="feature", orientation="h", title="Top model features")
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(importance_label)
            except Exception as exc:
                st.caption(f"Feature importance isn't available for this model: {exc}")

st.divider()
st.caption("ChurnGuard is a decision-support demo. Predictions are estimates and should be reviewed alongside business context.")
