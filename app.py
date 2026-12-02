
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

st.title("💳 Credit Scoring System")
st.write("Enter customer details to predict credit risk.")

with st.form("credit_form"):

    st.subheader("Customer Details")

    customer = {}

    st.write("Categorical Attributes")

    for col in categorical_cols:
        options = sorted(df[col].dropna().unique().tolist(), key=str)
        customer[col] = st.selectbox(
            col,
            options
        )

    st.write("Numerical Attributes")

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

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.success("GOOD CREDIT")
        st.write("Predicted Credit Class: 1")
    else:
        st.error("BAD CREDIT")
        st.write("Predicted Credit Class: 2")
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

st.subheader("Model Accuracy")

st.dataframe(performance, hide_index=True)


