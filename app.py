import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from pathlib import Path
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Stockout Risk Prediction",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #EAF2F8;
}

[data-testid="stSidebar"] {
    background-color: #D6E4F0;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 15px;
    border-radius: 12px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.08);
}

div[data-testid="stForm"] {
    background-color: #F5F9FC;
    padding: 20px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL ARTIFACT
# --------------------------------------------------

MODEL_PATH = Path(__file__).resolve().parent / "xgb_model.pkl"

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

try:
    artifact = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Could not load the model artifact: {e}")
    st.stop()

if not isinstance(artifact, dict):
    st.error(
        "The loaded file is a model object, not the expected dictionary. "
        "Save the model, preprocessor, features, model name, and scores "
        "together in the artifact dictionary."
    )
    st.stop()

required_keys = ["model", "model_name", "preprocessor", "features", "scores"]
missing_keys = [key for key in required_keys if key not in artifact]

if missing_keys:
    st.error(f"Your model artifact is missing these keys: {missing_keys}")
    st.stop()

model = artifact["model"]
model_name = artifact["model_name"]
preprocessor = artifact["preprocessor"]
features = list(artifact["features"])
scores = artifact["scores"]

# --------------------------------------------------
# SESSION STATE: PREDICTION HISTORY
# --------------------------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.markdown("## 📦 Stockout Risk")
st.sidebar.caption("Inventory Intelligence System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Prediction", "Dashboard", "About"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.caption(f"Model: {model_name}")
st.sidebar.caption("Stockout Inventory Risk Prediction")

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

BINARY_FEATURES = {
    "potential_issue",
    "deck_risk",
    "oe_constraint",
    "ppap_risk",
    "stop_auto_buy",
    "rev_stop"
}

def prediction_label(value):
    """Convert model output into a readable stockout label."""
    if str(value).strip().lower() in {"1", "yes", "true"}:
        return "Stockout Risk"
    return "No Stockout Risk"


def get_score_value(score_dict, possible_names):
    """Find a score using any of the supplied key spellings."""
    for name in possible_names:
        if name in score_dict:
            return score_dict[name]
    return None


# ==================================================
# PAGE 1: PREDICTION
# ==================================================

if page == "Prediction":

    st.markdown(
        '<div class="main-title">📦 Stockout Risk Prediction</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-title">Enter inventory and product details to predict stockout risk.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Product and Inventory Details")

    with st.form("prediction_form"):
        input_values = {}
        columns = st.columns(2)

        for index, feature in enumerate(features):
            with columns[index % 2]:
                if feature.lower() in BINARY_FEATURES:
                    selected_value = st.selectbox(
                        feature.replace("_", " ").title(),
                        ["No", "Yes"],
                        key=f"input_{feature}"
                    )
                    input_values[feature] = 1 if selected_value == "Yes" else 0
                else:
                    input_values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        value=0.0,
                        key=f"input_{feature}"
                    )

        submitted = st.form_submit_button(
            "Predict Stockout Risk",
            use_container_width=True
        )

    if submitted:
        try:
            input_df = pd.DataFrame([input_values], columns=features)
            processed_input = preprocessor.transform(input_df)
            prediction = model.predict(processed_input)[0]
            result = prediction_label(prediction)

            probability = None
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(processed_input)[0]
                classes = list(model.classes_)
                positive_indices = [
                    i for i, value in enumerate(classes)
                    if str(value).strip().lower() in {"1", "yes", "true"}
                ]
                if positive_indices:
                    probability = float(probabilities[positive_indices[0]])

            record = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Prediction": result,
                "Raw Prediction": str(prediction),
                "Stockout Probability": probability
            }
            st.session_state.prediction_history.append(record)

            st.markdown("---")
            st.markdown("### Prediction Result")

            if result == "Stockout Risk":
                st.error("⚠️ Stockout Risk: This product is predicted to go on backorder.")
            else:
                st.success("✅ No Stockout Risk: This product is not predicted to go on backorder.")

            if probability is not None:
                st.metric("Estimated Stockout Probability", f"{probability:.2%}")

            st.info("This prediction has been added to the current session's dashboard history.")

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ==================================================
# PAGE 2: DASHBOARD
# ==================================================

elif page == "Dashboard":

    st.markdown(
        '<div class="main-title">📊 Prediction Dashboard</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-title">Explore prediction activity and stockout risk patterns.</div>',
        unsafe_allow_html=True
    )

    history = pd.DataFrame(st.session_state.prediction_history)

    if history.empty:
        st.info(
            "No prediction history is available yet. Go to the Prediction page "
            "and submit at least one prediction to populate this dashboard."
        )
    else:
        total_predictions = len(history)
        stockout_count = int((history["Prediction"] == "Stockout Risk").sum())
        no_stockout_count = total_predictions - stockout_count
        risk_rate = stockout_count / total_predictions * 100

        metric_cols = st.columns(4)
        metric_cols[0].metric("Total Predictions", total_predictions)
        metric_cols[1].metric("Stockout Risk", stockout_count)
        metric_cols[2].metric("No Stockout Risk", no_stockout_count)
        metric_cols[3].metric("Stockout Risk Rate", f"{risk_rate:.1f}%")

        st.markdown("---")
        st.markdown("### Prediction Overview")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            counts = (
                history["Prediction"]
                .value_counts()
                .rename_axis("Prediction")
                .reset_index(name="Count")
            )
            fig_pie = px.pie(
                counts,
                names="Prediction",
                values="Count",
                hole=0.48,
                title="Stockout Risk Distribution"
            )
            fig_pie.update_layout(legend_title_text="Prediction")
            st.plotly_chart(fig_pie, use_container_width=True)

        with chart_col2:
            fig_bar = px.bar(
                counts,
                x="Prediction",
                y="Count",
                text="Count",
                title="Number of Predictions by Outcome"
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(
                xaxis_title="Prediction Outcome",
                yaxis_title="Number of Predictions"
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("### Prediction History Over Time")

        history["Timestamp"] = pd.to_datetime(history["Timestamp"])
        timeline = (
            history.assign(Date=history["Timestamp"].dt.strftime("%Y-%m-%d"))
            .groupby(["Date", "Prediction"])
            .size()
            .reset_index(name="Count")
        )

        fig_line = px.line(
            timeline,
            x="Date",
            y="Count",
            color="Prediction",
            markers=True,
            title="Daily Prediction Activity"
        )
        fig_line.update_layout(
            xaxis_title="Date",
            yaxis_title="Number of Predictions"
        )
        st.plotly_chart(fig_line, use_container_width=True)

        if history["Stockout Probability"].notna().any():
            st.markdown("### Stockout Probability")
            probability_data = history.dropna(subset=["Stockout Probability"]).copy()
            fig_probability = px.histogram(
                probability_data,
                x="Stockout Probability",
                nbins=10,
                title="Distribution of Predicted Stockout Probabilities"
            )
            fig_probability.update_layout(
                xaxis_title="Stockout Probability",
                yaxis_title="Number of Predictions"
            )
            st.plotly_chart(fig_probability, use_container_width=True)

        st.markdown("### Recent Prediction Records")
        display_history = history.sort_values("Timestamp", ascending=False)
        st.dataframe(
            display_history.drop(columns=["Raw Prediction"], errors="ignore"),
            use_container_width=True,
            hide_index=True
        )

        csv_data = display_history.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Prediction History",
            data=csv_data,
            file_name="stockout_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):
            st.session_state.prediction_history = []
            st.rerun()


# ==================================================
# PAGE 3: ABOUT
# ==================================================

elif page == "About":

    st.markdown(
        '<div class="main-title">ℹ️ About the Project</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-title">Project overview, model information, evaluation scores, and input features.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Project Overview")
    st.write(
        "Stockout Inventory Risk Prediction uses historical inventory, "
        "sales, supplier, and product-related information to predict whether "
        "a product is likely to go on backorder. The goal is to help identify "
        "potential stock shortages in advance."
    )

    st.markdown("### Model Information")

    model_info = pd.DataFrame({
        "Item": [
            "Model Used",
            "Model Class",
            "Prediction Type",
            "Target Variable"
        ],
        "Details": [
            str(model_name),
            model.__class__.__name__,
            "Binary Classification",
            "went_on_backorder"
        ]
    })
    st.table(model_info)

    st.markdown("### Model Evaluation Scores")

    model_scores = scores.get(model_name, {}) if isinstance(scores, dict) else {}

    if model_scores:
        score_table = pd.DataFrame(
            [{"Metric": metric, "Score": value}
             for metric, value in model_scores.items()]
        )
        st.dataframe(score_table, use_container_width=True, hide_index=True)
    else:
        st.warning(
            f"No evaluation scores were found for '{model_name}' in the saved artifact."
        )

    st.markdown("### Features Used by the Model")

    feature_table = pd.DataFrame({
        "S.No": range(1, len(features) + 1),
        "Feature Name": features
    })
    st.dataframe(feature_table, use_container_width=True, hide_index=True)

    st.markdown("### Technologies Used")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Pandas and NumPy",
            "Scikit-learn",
            "Streamlit",
            "Plotly",
            "Joblib"
        ],
        "Purpose": [
            "Programming language",
            "Data handling and numerical operations",
            "Preprocessing and Gradient Boosting model",
            "Web application",
            "Interactive dashboard visualizations",
            "Saving and loading trained model artifacts"
        ]
    })
    st.dataframe(technologies, use_container_width=True, hide_index=True)

    st.caption(
        "Note: Dashboard prediction history is stored in the active Streamlit "
        "session. It is cleared when the session resets unless downloaded."
    )

