
import os
import json
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    auc
)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Bank Fraud Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")
VISUAL_DIR = os.path.join(BASE_DIR, "visualizations")

HYBRID_PATH = os.path.join(MODEL_DIR, "hybrid_model.pkl")
ISOLATION_PATH = os.path.join(MODEL_DIR, "isolation_forest.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
FEATURE_PATH = os.path.join(MODEL_DIR, "feature_columns.json")

COMPARISON_PATH = os.path.join(RESULT_DIR, "model_comparison.csv")
MLFLOW_PATH = os.path.join(RESULT_DIR, "mlflow_experiments.csv")
DRIFT_PATH = os.path.join(RESULT_DIR, "concept_drift_results.csv")
SAMPLE_PATH = os.path.join(RESULT_DIR, "dashboard_sample.csv")

SHAP_PATH = os.path.join(VISUAL_DIR, "shap_summary.png")

# Optional file for detailed evaluation charts.
# Expected columns: y_true, y_pred, y_probability
# It should contain predictions from the same model and test set.
EVALUATION_PATH = os.path.join(
    RESULT_DIR, "hybrid_evaluation_predictions.csv"
)

# ============================================================
# 3. DARK FINTECH THEME
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #080F1E;
    color: #E5E7EB;
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background-color: #0D1729;
    border-right: 1px solid #263B5A;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

p, label {
    color: #CBD5E1;
}

.dashboard-header {
    background: linear-gradient(110deg, #132B4D, #10203A);
    border: 1px solid #294568;
    border-radius: 16px;
    padding: 25px;
    margin-bottom: 25px;
}

.dashboard-header h1 {
    color: #FFFFFF !important;
    font-size: 30px;
    margin-bottom: 5px;
}

.dashboard-header p {
    color: #A9C5E8;
    margin-bottom: 0;
}

.metric-card {
    background: linear-gradient(145deg, #14243D, #101B30);
    border: 1px solid #263B5A;
    border-radius: 14px;
    padding: 19px;
    min-height: 125px;
}

.metric-label {
    color: #94A3B8;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.metric-value {
    color: #F8FAFC;
    font-size: 27px;
    font-weight: 700;
    margin-top: 10px;
}

.metric-note {
    color: #38BDF8;
    font-size: 12px;
    margin-top: 5px;
}

.insight-card {
    background: #111F35;
    border: 1px solid #263B5A;
    border-radius: 12px;
    padding: 17px;
    min-height: 105px;
}

.insight-label {
    color: #94A3B8;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.7px;
}

.insight-value {
    color: #F8FAFC;
    font-size: 21px;
    font-weight: 700;
    margin-top: 10px;
}

.section-heading {
    color: #F8FAFC;
    font-size: 20px;
    font-weight: 700;
    margin-top: 22px;
    margin-bottom: 13px;
}

.stButton > button {
    background: linear-gradient(90deg, #2563EB, #0891B2);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #1D4ED8, #0E7490);
    color: white;
    border: none;
}

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #14243D;
    color: white;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263B5A;
    border-radius: 10px;
}

hr {
    border-color: #263B5A;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def load_csv(path):
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception as e:
            st.warning(f"Could not read {os.path.basename(path)}: {e}")
    return pd.DataFrame()


def metric_card(label, value, note=""):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def insight_card(label, value):
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-label">{label}</div>
        <div class="insight-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def section_title(title):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


def find_column(df, possible_names):
    """Find a column without depending on capitalization."""
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for name in possible_names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def style_chart(fig, height=350):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080F1E",
        plot_bgcolor="#080F1E",
        font_color="#E2E8F0",
        height=height,
        margin=dict(l=20, r=20, t=55, b=25)
    )
    return fig


def format_percent(value):
    if pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.2f}%"


# ============================================================
# 5. LOAD TRAINED MODELS
# ============================================================

@st.cache_resource
def load_models():
    hybrid = joblib.load(HYBRID_PATH)
    isolation = joblib.load(ISOLATION_PATH)
    scaler = joblib.load(SCALER_PATH)

    with open(FEATURE_PATH, "r") as file:
        features = json.load(file)

    return hybrid, isolation, scaler, features


required_files = [
    HYBRID_PATH,
    ISOLATION_PATH,
    SCALER_PATH,
    FEATURE_PATH
]

missing_files = [
    path for path in required_files
    if not os.path.exists(path)
]

if missing_files:
    st.error("Some required model files are missing.")

    for path in missing_files:
        st.write(path)

    st.stop()

try:
    hybrid_model, isolation_model, scaler, feature_columns = load_models()

except Exception as e:
    st.error(f"Unable to load trained models: {e}")
    st.stop()


# ============================================================
# 6. LOAD PROJECT RESULTS
# ============================================================

comparison_df = load_csv(COMPARISON_PATH)
mlflow_df = load_csv(MLFLOW_PATH)
drift_df = load_csv(DRIFT_PATH)
sample_df = load_csv(SAMPLE_PATH)
evaluation_df = load_csv(EVALUATION_PATH)


# ============================================================
# 7. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:15px 5px 25px 5px;">
        <div style="font-size:42px;">🏦</div>
        <h2 style="color:#38BDF8; margin-bottom:0;">
            FRAUD INTELLIGENCE
        </h2>
        <p style="color:#94A3B8; font-size:12px;">
            MACHINE LEARNING SYSTEM
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Model Performance",
            "Fraud Prediction",
            "Concept Drift",
            "Model Explainability"
        ]
    )

    st.markdown("---")

    st.markdown("""
    <div style="background:#14243D; padding:15px; border-radius:10px;">
        <p style="color:#38BDF8; font-weight:600;">
            SYSTEM STATUS
        </p>
        <p style="color:#22C55E;">● Models loaded</p>
        <p style="color:#22C55E;">● Dashboard active</p>
        <p style="color:#94A3B8; font-size:12px;">
            Hybrid detection architecture
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("Bank Fraud Detection Project")
    st.caption("Machine Learning | 2026")


# ============================================================
# 8. COMMON HEADER
# ============================================================

st.markdown("""
<div class="dashboard-header">
    <h1>Bank Transaction Intelligence</h1>
    <p>
        Intelligent fraud detection using a hybrid machine learning approach
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    st.subheader("Dashboard Overview")

    st.caption(
        "Monitor transaction activity, fraud patterns and model performance."
    )

    if sample_df.empty:

        st.warning("Dashboard sample data was not found.")
        st.info("Place dashboard_sample.csv inside the results folder.")

    else:

        # Identify dataset columns
        fraud_col = find_column(sample_df, ["isFraud"])
        amount_col = find_column(sample_df, ["amount"])
        type_col = find_column(sample_df, ["type"])
        step_col = find_column(sample_df, ["step"])

        total_transactions = len(sample_df)

        fraud_cases = (
            int(pd.to_numeric(sample_df[fraud_col], errors="coerce").fillna(0).sum())
            if fraud_col else 0
        )

        fraud_rate = (
            fraud_cases / total_transactions
            if total_transactions > 0 and fraud_col else 0
        )

        hybrid_auc = None

        if not comparison_df.empty:

            model_col = find_column(comparison_df, ["Model"])
            auc_col = find_column(comparison_df, ["ROC-AUC"])

            if model_col and auc_col:

                rows = comparison_df[
                    comparison_df[model_col].astype(str).str.contains(
                        "hybrid", case=False, na=False
                    )
                ]

                if not rows.empty:
                    hybrid_auc = pd.to_numeric(
                        rows.iloc[0][auc_col], errors="coerce"
                    )

        # ----------------------------------------------------
        # KPI CARDS
        # ----------------------------------------------------

        st.markdown("### Key Performance Indicators")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card(
                "Transactions",
                f"{total_transactions:,}",
                "Records in dashboard sample"
            )

        with c2:
            metric_card(
                "Fraud Cases",
                f"{fraud_cases:,}" if fraud_col else "N/A",
                "Labelled fraud records in sample"
            )

        with c3:
            metric_card(
                "Fraud Rate",
                format_percent(fraud_rate) if fraud_col else "N/A",
                "Percentage of labelled fraud records"
            )

        with c4:
            metric_card(
                "Hybrid ROC-AUC",
                f"{float(hybrid_auc):.4f}"
                if hybrid_auc is not None and pd.notna(hybrid_auc)
                else "N/A",
                "Held-out evaluation result"
            )

        st.markdown("---")

        # ----------------------------------------------------
        # TRANSACTION INSIGHTS
        # ----------------------------------------------------

        section_title("Transaction Insights")

        i1, i2, i3 = st.columns(3)

        if type_col:
            most_common_type = (
                sample_df[type_col].mode().iloc[0]
                if not sample_df[type_col].mode().empty
                else "N/A"
            )
        else:
            most_common_type = "Unavailable"

        if amount_col:
            avg_amount = pd.to_numeric(
                sample_df[amount_col], errors="coerce"
            ).mean()
            avg_amount_text = (
                f"{avg_amount:,.2f}" if pd.notna(avg_amount) else "N/A"
            )
        else:
            avg_amount_text = "Unavailable"

        if fraud_col:
            legitimate_count = total_transactions - fraud_cases
            legitimate_text = f"{legitimate_count:,}"
        else:
            legitimate_text = "Unavailable"

        with i1:
            insight_card("Most Common Transaction Type", most_common_type)

        with i2:
            insight_card("Average Transaction Amount", avg_amount_text)

        with i3:
            insight_card("Legitimate Transactions", legitimate_text)

        st.markdown("---")

        # ----------------------------------------------------
        # FRAUD ALERT PANEL
        # ----------------------------------------------------

        section_title("Fraud Alert Panel")

        if fraud_col:

            fraud_records = sample_df[
                pd.to_numeric(
                    sample_df[fraud_col], errors="coerce"
                ) == 1
            ].copy()

            if not fraud_records.empty:

                st.warning(
                    f"{len(fraud_records):,} labelled fraudulent "
                    "transaction(s) are present in this dashboard sample."
                )

                alert_columns = [
                    c for c in [
                        step_col,
                        type_col,
                        amount_col,
                        fraud_col
                    ]
                    if c is not None
                ]

                if alert_columns:

                    display_alerts = fraud_records[alert_columns].head(10).copy()

                    display_alerts.columns = [
                        "Time Step" if c == step_col else
                        "Transaction Type" if c == type_col else
                        "Amount" if c == amount_col else
                        "Fraud Label"
                        for c in alert_columns
                    ]

                    st.dataframe(
                        display_alerts,
                        use_container_width=True,
                        hide_index=True
                    )

                st.caption(
                    "These are labelled fraud examples from the sample dataset, "
                    "not live alerts generated by the prediction model."
                )

            else:
                st.success(
                    "No labelled fraudulent transactions were found "
                    "in this dashboard sample."
                )

        else:
            st.info("Fraud labels are unavailable in the sample data.")

        st.markdown("---")

        # ----------------------------------------------------
        # FRAUD VS LEGITIMATE
        # ----------------------------------------------------

        left, right = st.columns(2)

        with left:

            section_title("Fraud vs Legitimate Transactions")

            if fraud_col:

                counts = (
                    sample_df[fraud_col]
                    .value_counts()
                    .reindex([0, 1], fill_value=0)
                    .reset_index()
                )

                counts.columns = ["Fraud Status", "Count"]

                counts["Fraud Status"] = counts["Fraud Status"].map({
                    0: "Legitimate",
                    1: "Fraud"
                })

                fig = px.pie(
                    counts,
                    names="Fraud Status",
                    values="Count",
                    hole=0.60,
                    color="Fraud Status",
                    color_discrete_map={
                        "Legitimate": "#2563EB",
                        "Fraud": "#EF4444"
                    }
                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

            else:
                st.info("Fraud label is unavailable.")

        with right:

            section_title("Transaction Type Distribution")

            if type_col:

                type_counts = (
                    sample_df[type_col]
                    .value_counts()
                    .reset_index()
                )

                type_counts.columns = ["Transaction Type", "Count"]

                fig = px.bar(
                    type_counts,
                    x="Transaction Type",
                    y="Count",
                    color="Transaction Type",
                    text="Count"
                )

                fig.update_layout(showlegend=False)

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )

            else:
                st.info("Transaction type is unavailable.")

        # ----------------------------------------------------
        # TRANSACTION AMOUNT DISTRIBUTION
        # ----------------------------------------------------

        section_title("Transaction Amount Distribution")

        if amount_col:

            amount_data = sample_df.copy()
            amount_data[amount_col] = pd.to_numeric(
                amount_data[amount_col], errors="coerce"
            )
            amount_data = amount_data.dropna(subset=[amount_col])

            fig = px.histogram(
                amount_data,
                x=amount_col,
                color=fraud_col if fraud_col else None,
                nbins=50,
                labels={amount_col: "Transaction Amount"},
                color_discrete_map={
                    0: "#2563EB",
                    1: "#EF4444"
                }
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        else:
            st.info("Transaction amount is unavailable.")

        # ----------------------------------------------------
        # TRANSACTION ACTIVITY OVER TIME
        # ----------------------------------------------------

        if step_col:

            section_title("Transaction Activity Over Time")

            time_data = (
                sample_df.groupby(step_col)
                .size()
                .reset_index(name="Transactions")
                .sort_values(step_col)
            )

            fig = px.line(
                time_data,
                x=step_col,
                y="Transactions",
                markers=True
            )

            fig.update_traces(
                line_color="#38BDF8",
                marker_size=5
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )


# ============================================================
# PAGE 2: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.subheader("Model Performance Analysis")

    st.caption(
        "Compare supervised, unsupervised and hybrid machine learning models."
    )

    if comparison_df.empty:

        st.warning("Model comparison results are unavailable.")

    else:

        model_col = find_column(comparison_df, ["Model"])

        if model_col:

            st.markdown("### Model Comparison")

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

            metric_options = [
                "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"
            ]

            available_metrics = [
                find_column(comparison_df, [m])
                for m in metric_options
            ]

            available_metrics = [
                c for c in available_metrics if c is not None
            ]

            if available_metrics:

                selected_metric = st.selectbox(
                    "Select Evaluation Metric",
                    available_metrics
                )

                chart_data = comparison_df.copy()

                chart_data[selected_metric] = pd.to_numeric(
                    chart_data[selected_metric], errors="coerce"
                )

                fig = px.bar(
                    chart_data,
                    x=model_col,
                    y=selected_metric,
                    color=model_col,
                    text=selected_metric
                )

                fig.update_traces(
                    texttemplate="%{text:.3f}",
                    textposition="outside"
                )

                fig.update_layout(
                    title=f"{selected_metric} Comparison",
                    showlegend=False
                )

                st.plotly_chart(
                    style_chart(fig, height=430),
                    use_container_width=True
                )

        # ----------------------------------------------------
        # DETAILED EVALUATION CURVES
        # ----------------------------------------------------

        st.markdown("---")
        section_title("Detailed Hybrid Model Evaluation")

        if not evaluation_df.empty:

            required_eval_columns = [
                "y_true", "y_pred", "y_probability"
            ]

            if all(c in evaluation_df.columns for c in required_eval_columns):

                y_true = evaluation_df["y_true"]
                y_pred = evaluation_df["y_pred"]
                y_probability = evaluation_df["y_probability"]

                cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

                fig_cm = px.imshow(
                    cm,
                    text_auto=True,
                    x=["Predicted Legitimate", "Predicted Fraud"],
                    y=["Actual Legitimate", "Actual Fraud"],
                    color_continuous_scale="Blues",
                    title="Hybrid Model Confusion Matrix"
                )

                st.plotly_chart(
                    style_chart(fig_cm),
                    use_container_width=True
                )

                if len(np.unique(y_true)) == 2:

                    fpr, tpr, _ = roc_curve(
                        y_true, y_probability
                    )

                    roc_auc = auc(fpr, tpr)

                    fig_roc = go.Figure()

                    fig_roc.add_trace(
                        go.Scatter(
                            x=fpr,
                            y=tpr,
                            mode="lines",
                            name=f"ROC-AUC = {roc_auc:.4f}",
                            line=dict(color="#38BDF8", width=3)
                        )
                    )

                    fig_roc.add_trace(
                        go.Scatter(
                            x=[0, 1],
                            y=[0, 1],
                            mode="lines",
                            name="Random Classifier",
                            line=dict(dash="dash", color="#94A3B8")
                        )
                    )

                    fig_roc.update_layout(
                        title="ROC Curve",
                        xaxis_title="False Positive Rate",
                        yaxis_title="True Positive Rate"
                    )

                    st.plotly_chart(
                        style_chart(fig_roc),
                        use_container_width=True
                    )

                    precision, recall, _ = precision_recall_curve(
                        y_true, y_probability
                    )

                    pr_auc = auc(recall, precision)

                    fig_pr = go.Figure()

                    fig_pr.add_trace(
                        go.Scatter(
                            x=recall,
                            y=precision,
                            mode="lines",
                            name=f"PR-AUC = {pr_auc:.4f}",
                            line=dict(color="#A78BFA", width=3)
                        )
                    )

                    fig_pr.update_layout(
                        title="Precision-Recall Curve",
                        xaxis_title="Recall",
                        yaxis_title="Precision"
                    )

                    st.plotly_chart(
                        style_chart(fig_pr),
                        use_container_width=True
                    )

            else:
                st.warning(
                    "The evaluation file does not have the required "
                    "columns: y_true, y_pred and y_probability."
                )

        else:
            st.info(
                "Detailed evaluation curves are not available yet. "
                "Your model comparison metrics are still displayed above."
            )

        # ----------------------------------------------------
        # MLFLOW TRACKING
        # ----------------------------------------------------

        st.markdown("---")
        section_title("MLflow Experiment Tracking")

        if not mlflow_df.empty:

            st.dataframe(
                mlflow_df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("MLflow experiment results are not available.")


# ============================================================
# PAGE 3: FRAUD PREDICTION
# ============================================================

elif page == "Fraud Prediction":

    st.subheader("Transaction Fraud Prediction")

    st.caption(
        "Enter transaction details and analyze them using your trained "
        "Isolation Forest + XGBoost hybrid model."
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        transaction_type = st.selectbox(
            "Transaction Type",
            ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
        )

        transaction_amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=5000.0,
            step=500.0
        )

    with col2:

        transaction_step = st.number_input(
            "Transaction Time Step",
            min_value=1,
            max_value=744,
            value=100,
            step=1
        )

        st.info(
            "PaySim uses time steps from 1 to 744."
        )

    st.markdown("---")

    if st.button("ANALYZE TRANSACTION"):

        try:

            input_df = pd.DataFrame(
                np.zeros((1, len(feature_columns))),
                columns=feature_columns
            )

            if "step" in input_df.columns:
                input_df.loc[0, "step"] = transaction_step

            if "amount" in input_df.columns:
                input_df.loc[0, "amount"] = transaction_amount

            type_column = f"type_{transaction_type}"

            if type_column in input_df.columns:
                input_df.loc[0, type_column] = 1

            elif "type" in input_df.columns:
                input_df.loc[0, "type"] = transaction_type

            else:
                raise ValueError(
                    f"Feature {type_column} was not found in feature_columns.json"
                )

            scaled_input = scaler.transform(input_df)

            anomaly_score = -isolation_model.decision_function(
                scaled_input
            )

            hybrid_input = np.column_stack(
                (scaled_input, anomaly_score)
            )

            fraud_probability = float(
                hybrid_model.predict_proba(hybrid_input)[0][1]
            )

            prediction = int(hybrid_model.predict(hybrid_input)[0])

            st.markdown("---")
            section_title("Prediction Result")

            c1, c2 = st.columns(2)

            with c1:
                st.metric(
                    "Fraud Probability",
                    f"{fraud_probability * 100:.2f}%"
                )

            with c2:
                st.metric(
                    "Isolation Forest Anomaly Score",
                    f"{float(anomaly_score[0]):.4f}"
                )

            st.progress(
                min(max(fraud_probability, 0.0), 1.0)
            )

            if prediction == 1:

                st.error(
                    "⚠️ MODEL RESULT: Potentially fraudulent transaction"
                )

            else:

                st.success(
                    "✓ MODEL RESULT: Classified as legitimate"
                )

            # These bands are illustrative dashboard categories,
            # not thresholds learned by the trained classifier.
            if fraud_probability >= 0.70:
                risk_level = "High"
            elif fraud_probability >= 0.30:
                risk_level = "Medium"
            else:
                risk_level = "Low"

            st.markdown("### Risk Assessment")

            st.write(f"**Illustrative probability-based risk band:** {risk_level}")

            result_table = pd.DataFrame({
                "Transaction Detail": [
                    "Transaction Type",
                    "Amount",
                    "Time Step",
                    "Predicted Class",
                    "Fraud Probability",
                    "Anomaly Score"
                ],
                "Value": [
                    transaction_type,
                    f"{transaction_amount:,.2f}",
                    transaction_step,
                    "Fraud" if prediction == 1 else "Legitimate",
                    f"{fraud_probability * 100:.2f}%",
                    f"{float(anomaly_score[0]):.4f}"
                ]
            })

            st.dataframe(
                result_table,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "This is a model prediction, not a confirmed fraud finding. "
                "The form uses only the features available in your saved "
                "training pipeline. It is a demonstration interface."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")

            st.info(
                "Check that the saved feature columns, scaler, "
                "Isolation Forest and hybrid model come from the same "
                "training pipeline."
            )


# ============================================================
# PAGE 4: CONCEPT DRIFT
# ============================================================

elif page == "Concept Drift":

    st.subheader("Concept Drift Monitoring")

    st.caption(
        "Monitor changes in transaction patterns and fraud rates "
        "across different time periods."
    )

    if drift_df.empty:

        st.warning("Concept drift results were not found.")

    else:

        period_col = find_column(
            drift_df, ["period", "Period"]
        )

        transaction_col = find_column(
            drift_df,
            ["transaction_count", "transactions", "count"]
        )

        amount_col = find_column(
            drift_df,
            ["avg_amount", "average_amount"]
        )

        fraud_col = find_column(
            drift_df,
            ["fraud_count"]
        )

        rate_col = find_column(
            drift_df,
            ["fraud_rate"]
        )

        # Summary cards

        section_title("Drift Monitoring Summary")

        c1, c2, c3 = st.columns(3)

        with c1:
            insight_card(
                "Monitoring Periods",
                str(len(drift_df))
            )

        with c2:
            insight_card(
                "Average Transaction Amount",
                (
                    f"{pd.to_numeric(drift_df[amount_col], errors='coerce').mean():,.2f}"
                    if amount_col else "N/A"
                )
            )

        with c3:
            insight_card(
                "Total Labelled Fraud Cases",
                (
                    f"{int(pd.to_numeric(drift_df[fraud_col], errors='coerce').fillna(0).sum()):,}"
                    if fraud_col else "N/A"
                )
            )

        st.markdown("---")

        st.markdown("### Period-wise Monitoring Data")

        st.dataframe(
            drift_df,
            use_container_width=True,
            hide_index=True
        )

        # Transaction count chart

        if period_col and transaction_col:

            section_title("Transaction Volume Across Periods")

            fig = px.bar(
                drift_df,
                x=period_col,
                y=transaction_col,
                text=transaction_col
            )

            fig.update_traces(marker_color="#2563EB")

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        # Average amount chart

        if period_col and amount_col:

            section_title("Average Transaction Amount Over Time")

            fig = px.line(
                drift_df,
                x=period_col,
                y=amount_col,
                markers=True
            )

            fig.update_traces(
                line_color="#38BDF8",
                marker_size=10
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        # Fraud rate chart

        if period_col and rate_col:

            section_title("Fraud Rate Across Periods")

            fig = px.line(
                drift_df,
                x=period_col,
                y=rate_col,
                markers=True
            )

            fig.update_traces(
                line_color="#F87171",
                marker_size=10
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        # PSI information

        psi_columns = [
            c for c in drift_df.columns
            if "psi" in c.lower()
        ]

        st.markdown("---")
        section_title("Population Stability Index (PSI)")

        if psi_columns:

            for column in psi_columns:

                psi_values = pd.to_numeric(
                    drift_df[column], errors="coerce"
                ).dropna()

                if not psi_values.empty:

                    psi_value = float(psi_values.max())

                    st.metric(
                        f"Maximum {column}",
                        f"{psi_value:.4f}"
                    )

                    if psi_value < 0.10:
                        st.success(
                            "Low distribution change based on this PSI value."
                        )
                    elif psi_value < 0.25:
                        st.warning(
                            "Moderate distribution change based on this PSI value."
                        )
                    else:
                        st.error(
                            "Significant distribution change based on this PSI value."
                        )

        else:

            st.info(
                "No PSI column was found in the drift results file."
            )

        st.info(
            "PSI measures changes in feature distributions. It does not "
            "alone establish concept drift. To monitor concept drift, "
            "also track changes in fraud labels and model performance "
            "over time."
        )


# ============================================================
# PAGE 5: MODEL EXPLAINABILITY
# ============================================================

elif page == "Model Explainability":

    st.subheader("Model Explainability")

    st.caption(
        "Understand the contribution of transaction features "
        "to model predictions."
    )

    st.markdown("---")

    section_title("SHAP Feature Importance")

    if os.path.exists(SHAP_PATH):

        from PIL import Image

        if os.path.exists(SHAP_PATH):
            shap_image = Image.open(SHAP_PATH).convert("RGB")

            st.image(
                shap_image,
                caption="SHAP Feature Importance - Hybrid Model",
                use_container_width=True
            )
        else:
            st.warning("SHAP image not found. Please check the visualizations folder.")

        st.markdown("""
        **How to interpret the SHAP summary plot:**

        - Each point represents a transaction's feature value.
        - Features are ordered by their overall influence on model output.
        - SHAP values show how each feature contributes to the prediction.
        - Positive SHAP values push the model output toward the positive class.
        - Negative SHAP values push the model output away from the positive class.
        """)

    else:

        st.warning(
            "SHAP summary image was not found in the visualizations folder."
        )

    st.markdown("---")

    section_title("Understanding the Hybrid Architecture")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        ### Isolation Forest

        - Unsupervised anomaly detection.
        - Identifies unusual transaction patterns.
        - Generates an anomaly score.
        - Does not require fraud labels to identify unusual records.
        """)

    with col2:

        st.markdown("""
        ### XGBoost Classifier

        - Supervised classification.
        - Learns from labelled transactions.
        - Uses transaction features and anomaly score.
        - Predicts the fraud class and probability.
        """)

    st.markdown("---")

    st.markdown("""
    ### Final Hybrid Model

    The hybrid model combines anomaly information from Isolation Forest
    with the supervised learning capability of XGBoost.

    This helps the model consider both unusual transaction behaviour
    and patterns learned from previously labelled fraudulent transactions.
    """)


# ============================================================
# 9. FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:15px;">
    <p style="color:#64748B; font-size:12px;">
        BANK TRANSACTION ANOMALY DETECTION AND FRAUD CLASSIFICATION
    </p>
    <p style="color:#38BDF8; font-size:12px;">
        Powered by Isolation Forest, XGBoost and Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)
