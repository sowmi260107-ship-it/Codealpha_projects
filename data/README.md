
# Credit Scoring Model

## Project Overview
The Credit Scoring Model is a machine learning project that predicts the creditworthiness of customers based on their financial and personal attributes. It classifies customers into Good Credit and Bad Credit categories.

## Objectives
- Analyze customer credit data.
- Preprocess data for machine learning.
- Train and evaluate classification models.
- Predict customer credit risk.
- Develop a user-friendly web application.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib

## Machine Learning Models
1. Logistic Regression
2. Random Forest
3. Weighted Logistic Regression

## Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 78% |
| Random Forest | 73.5% |
| Weighted Logistic Regression | 75% |

## Features
- Customer data input form.
- Credit risk prediction.
- Good Credit / Bad Credit classification.
- Prediction confidence display.
- Model performance comparison chart.

## Project Structure

```text
Codealpha_CreditScoringModel/
│
├── data/
│   └── credit_data.csv
├── app.py
├── main.py
├── predict.py
├── data_preprocessing.py
├── model_training.py
├── evaluation.py
├── credit_scoring_model.pkl
├── credit_preprocessor.pkl
└── README.md
```

## How to Run the Project

### Install dependencies
```bash
pip install pandas numpy scikit-learn streamlit joblib matplotlib
```

### Run the application
```bash
streamlit run app.py
```

## Output
The application predicts whether a customer belongs to the Good Credit or Bad Credit category based on the entered attributes.

## Conclusion
This project demonstrates the application of machine learning classification techniques in credit risk assessment through an interactive web application.
