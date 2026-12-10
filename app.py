import streamlit as st
import pandas as pd
import joblib

model = joblib.load("credit_scoring_model.pkl")
preprocessor = joblib.load("credit_preprocessor.pkl")

df = pd.read_csv("data/credit_data.csv")

categorical_cols = [
    "Attribute1", "Attribute3", "Attribute4",
    "Attribute6", "Attribute7", "Attribute9",
    "Attribute10", "Attribute12", "Attribute14",
    "Attribute15", "Attribute17", "Attribute19",
    "Attribute20"
]

numerical_cols = [
    "Attribute2", "Attribute5", "Attribute8",
    "Attribute11", "Attribute13", "Attribute16",
    "Attribute18"
]

st.set_page_config(
    page_title="Credit Scoring System",
    page_icon="💳",
    layout="centered"
)

st.markdown("""
<style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 900px;}
    h1 {color: #17365D; padding-bottom: 0.15rem;}
    .stButton > button, .stFormSubmitButton > button {
        background-color: #176B87;
        color: white;
        border: 0;
        border-radius: 8px;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background-color: #12566D;
        color: white;
        border: 0;
    }
    div[data-testid="stForm"] {
        border: 1px solid #D9E4EC;
        border-radius: 12px;
        padding: 1.2rem;
        background-color: rgba(240, 247, 250, 0.45);
    }
    div[data-testid="stAlert"] {border-radius: 10px;}
</style>
""", unsafe_allow_html=True)

st.title("💳 Credit Scoring System")
st.caption("Machine learning-based credit risk prediction")
st.write("Enter customer details below to predict credit risk.")

with st.form("credit_form"):

    st.subheader("🧾 Customer Details")

    customer = {}

    st.markdown("**Categorical Details**")

    for col in categorical_cols:
        options = sorted(df[col].dropna().unique().tolist(), key=str)
        customer[col] = st.selectbox(
            col,
            options
        )

    st.markdown("**Numerical Details**")

    for col in numerical_cols:
        customer[col] = st.number_input(
            col,
            min_value=float(df[col].min()),
            max_value=float(df[col].max()),
            value=float(df[col].median())
        )

    submit = st.form_submit_button("Predict Credit Status")

if submit:

    input_data = pd.DataFrame([customer])
    input_data = input_data[categorical_cols + numerical_cols]

    processed_data = preprocessor.transform(input_data)
    prediction = model.predict(processed_data)

    st.subheader("📌 Prediction Result")

    if prediction[0] == 1:
        st.success("GOOD CREDIT")
        st.write("Predicted Credit Class: 1")
    else:
        st.error("BAD CREDIT")
        st.write("Predicted Credit Class: 2")
        st.divider()

st.divider()
st.header("📊 Model Performance Comparison")

performance = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "Weighted Logistic Regression"
    ],
    "Accuracy": [78.0, 73.5, 75.0]
})

st.bar_chart(
    performance.set_index("Model")
)

st.subheader("Model Accuracy Summary")

st.dataframe(performance, hide_index=True)
