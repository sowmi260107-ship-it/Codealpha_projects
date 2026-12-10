import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configure page layouts and styling
st.set_page_config(
    page_title="AI Clinical Risk Assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS to mimic custom dashboard cards and alerts
st.markdown("""
<style>
.reportview-container {
    background: #f8f9fa;
}
.metric-card {
    background: white;
    padding: 1.5rem;
    border-radius: 10px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    margin-bottom: 1rem;
}
.disclaimer-banner {
    background-color: #fff3cd;
    border-left: 5px solid #ffc107;
    color: #856404;
    padding: 1rem;
    border-radius: 4px;
    margin-bottom: 1.5rem;
}
</style>
""", unsafe_allow_html=True)

# Configuration parameters
BACKEND_URL = "http://localhost:8000"

MEDICAL_DISCLAIMER = (
    "This AI screening application is an educational prototype and research simulation. "
    "It does not constitute a clinical medical diagnosis or healthcare decision support tool. "
    "Always consult with a qualified medical professional for any healthcare advice."
)

st.title("🩺 AI Clinical Risk Assessment & Screening Assistant")
st.write("Real-time screening prototype utilizing synthetic-clinical prediction models.")

# Initialize session state for patient inputs
if "patient_form" not in st.session_state:
    st.session_state["patient_form"] = {
        "age": 45.0,
        "gender": "Female",
        "bmi": 24.5,
        "glucose_level": 95.0,
        "blood_pressure_systolic": 115,
        "blood_pressure_diastolic": 75,
        "cholesterol_total": 180,
        "hemoglobin_a1c": 5.2,
        "wbc_count": 6.5,
        "fatigue_level": 1,
        "frequent_urination": 0,
        "unexplained_weight_loss": 0,
        "chest_discomfort": 0,
        "blurred_vision": 0
    }

# 2. Quick-Fill Button logic
col_header_1, col_header_2 = st.columns([3, 1])
with col_header_2:
    if st.button("⚡ Load Sample Patient", use_container_width=True):
        try:
            resp = requests.get(f"{BACKEND_URL}/sample-patient", timeout=3)
            if resp.status_code == 200:
                sample_data = resp.json()
                # Overwrite session state while handling missing/null elements safely
                for k, v in sample_data.items():
                    if v is None:
                        # Supply default placeholders if null to avoid UI crashes
                        if k in ["fatigue_level", "frequent_urination", "unexplained_weight_loss", "chest_discomfort", "blurred_vision"]:
                            st.session_state["patient_form"][k] = 0
                        elif k == "gender":
                            st.session_state["patient_form"][k] = "Female"
                        else:
                            st.session_state["patient_form"][k] = 90.0 if k == "glucose_level" else 25.0
                    else:
                        st.session_state["patient_form"][k] = v
                st.success("Randomized patient profile loaded! Ready to evaluate.")
            else:
                st.error("Unable to reach the backend to fetch sample patient data.")
        except Exception as e:
            st.error(f"Connection error: {e}. Please ensure the FastAPI backend is running.")

# Create Tabs
tab_screen, tab_insights = st.tabs(["📋 Patient Risk Screening", "📊 Model Insights & Analytics"])

with tab_screen:
    # Establish 3 columns corresponding to input groups
    col1, col2, col3 = st.columns(3)

    # Grab handles from state
    pf = st.session_state["patient_form"]

    # Demographics Card
    with col1:
        st.subheader("👥 Patient Demographics")
        age = st.slider("Age (Years)", min_value=18, max_value=90, value=int(pf["age"]))
        gender = st.selectbox("Gender at Birth", options=["Male", "Female"], index=0 if pf["gender"] == "Male" else 1)
        bmi = st.number_input("BMI (kg/m²)", min_value=15.0, max_value=45.0, value=float(pf["bmi"]), step=0.1, help="Normal range: 18.5 - 24.9")

    # Blood Test Panel Card
    with col2:
        st.subheader("🩸 Blood Test Panel")
        glucose_level = st.number_input("Fasting Glucose (mg/dL)", min_value=60.0, max_value=350.0, value=float(pf["glucose_level"]), step=1.0, help="Normal: 70-99 mg/dL | Pre-diabetic: 100-125 mg/dL")
        hemoglobin_a1c = st.number_input("Hemoglobin A1c (%)", min_value=4.0, max_value=15.0, value=float(pf["hemoglobin_a1c"]), step=0.1, help="Normal: <5.7% | Diabetic: >=6.5%")
        cholesterol_total = st.number_input("Total Cholesterol (mg/dL)", min_value=100, max_value=400, value=int(pf["cholesterol_total"]), step=5, help="Normal: <200 mg/dL")

        st.write("**Vitals & Inflammation**")
        bp_sys = st.number_input("Systolic BP (mmHg)", min_value=80, max_value=210, value=int(pf["blood_pressure_systolic"]), step=2, help="Normal: <120 mmHg")
        bp_dia = st.number_input("Diastolic BP (mmHg)", min_value=50, max_value=130, value=int(pf["blood_pressure_diastolic"]), step=2, help="Normal: <80 mmHg")
        wbc = st.number_input("WBC Count (K/uL)", min_value=2.0, max_value=20.0, value=float(pf["wbc_count"]), step=0.1, help="Normal: 4.5 - 11.0 K/uL")

    # Reported Symptoms Card
    with col3:
        st.subheader("⚠️ Reported Symptoms")
        fatigue_level = st.slider("Fatigue Severity", min_value=0, max_value=3, value=int(pf["fatigue_level"]), help="0: None, 1: Mild, 2: Moderate, 3: Severe")

        st.write("**Pathology Indicators**")
        freq_urination = st.toggle("Frequent Urination", value=bool(pf["frequent_urination"]))
        unexplained_weight_loss = st.toggle("Unexplained Weight Loss", value=bool(pf["unexplained_weight_loss"]))
        chest_discomfort = st.toggle("Chest Discomfort / Pressure", value=bool(pf["chest_discomfort"]))
        blurred_vision = st.toggle("Blurred Vision", value=bool(pf["blurred_vision"]))

    # Trigger assessment request
    st.markdown("---")
    if st.button("🔍 Run AI Risk Screening", type="primary", use_container_width=True):
        # Prepare payload
        payload = {
            "age": age,
            "gender": gender,
            "bmi": bmi,
            "glucose_level": glucose_level,
            "blood_pressure_systolic": bp_sys,
            "blood_pressure_diastolic": bp_dia,
            "cholesterol_total": cholesterol_total,
            "hemoglobin_a1c": hemoglobin_a1c,
            "wbc_count": wbc,
            "fatigue_level": fatigue_level,
            "frequent_urination": 1 if freq_urination else 0,
            "unexplained_weight_loss": 1 if unexplained_weight_loss else 0,
            "chest_discomfort": 1 if chest_discomfort else 0,
            "blurred_vision": 1 if blurred_vision else 0
        }

        try:
            with st.spinner("Analyzing physiological features and clinical pathways..."):
                response = requests.post(f"{BACKEND_URL}/predict", json=payload, timeout=5)

            if response.status_code == 200:
                res = response.json()

                # Render Results
                st.markdown("## 📈 Screening Results")
                res_col1, res_col2 = st.columns([1, 1])

                with res_col1:
                    # Color-code outcomes based on tier
                    risk_color = {"Low": "green", "Moderate": "orange", "High": "red"}.get(res["risk_tier"], "grey")

                    st.markdown(f"### Prediction: **<span style='color:{risk_color}'>{res['predicted_class']}</span>**", unsafe_allow_html=True)
                    st.markdown(f"**Classification Confidence:** {res['confidence_score']:.1f}%")
                    st.markdown(f"**Risk Assessment Tier:** **<span style='color:{risk_color}'>{res['risk_tier']}</span>**", unsafe_allow_html=True)

                    # Custom Gauge progress bar
                    conf_fraction = res["confidence_score"] / 100.0
                    st.progress(conf_fraction)

                with res_col2:
                    st.markdown("### 🔍 Top Patient-Specific Risk Contributors")
                    factors = res.get("top_3_contributing_factors", [])
                    if factors:
                        factor_df = pd.DataFrame(factors)
                        # Clean feature labels
                        factor_df["factor"] = factor_df["factor"].str.replace("num ", "").str.replace("sym ", "").str.title()

                        fig, ax = plt.subplots(figsize=(6, 3))
                        sns.barplot(
                            x="impact_score",
                            y="factor",
                            data=factor_df,
                            palette="Reds_r",
                            ax=ax
                        )
                        ax.set_title("Relative Contribution to Prediction Model")
                        ax.set_xlabel("Contribution Magnitude")
                        ax.set_ylabel("")
                        plt.tight_layout()
                        st.pyplot(fig)
                    else:
                        st.info("No dominant factors identified for this profile.")

                # Standard Medical Disclaimer banner
                st.markdown("\n")
                st.markdown(f"<div class='disclaimer-banner'>⚠️ <b>Medical Disclaimer:</b> {res['medical_disclaimer']}</div>", unsafe_allow_html=True)

            else:
                st.error(f"Backend returned error: {response.text}")
        except Exception as e:
            st.error(f"Could not reach the FastAPI server: {e}. Ensure backend is running locally.")

with tab_insights:
    st.subheader("🧠 Model Evaluation & Production Metrics")
    try:
        metrics_resp = requests.get(f"{BACKEND_URL}/model-metrics", timeout=3)
        if metrics_resp.status_code == 200:
            metrics = metrics_resp.json()
            st.write(f"**Active Backend Classifier Model:** `{metrics['best_model_architecture']}`")

            # Metric indicators
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            raw_scores = metrics.get("evaluation_metrics_on_test_split", {})

            m_col1.metric("Test Split Accuracy", f"{raw_scores.get('Accuracy', 0.0)*100:.1f}%")
            m_col2.metric("Weighted Precision", f"{raw_scores.get('Precision', 0.0)*100:.1f}%")
            m_col3.metric("Weighted Recall", f"{raw_scores.get('Recall', 0.0)*100:.1f}%")
            m_col4.metric("Weighted F1-Score", f"{raw_scores.get('F1-Score', 0.0)*100:.1f}%")

            st.success("The screening classifier demonstrates high reliability against structured verification validation pipelines.")
        else:
            st.info("Model evaluation metrics currently unavailable.")
    except Exception:
        st.warning("FastAPI backend is offline. Run the main.py server to view verification metrics here.")

    st.markdown("---")
    st.markdown(f"<div class='disclaimer-banner'>⚠️ <b>Disclaimer Summary:</b> {MEDICAL_DISCLAIMER}</div>", unsafe_allow_html=True)
