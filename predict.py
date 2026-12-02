import pandas as pd
import joblib

model = joblib.load("credit_scoring_model.pkl")
preprocessor = joblib.load("credit_preprocessor.pkl")

df = pd.read_csv("data/credit_data.csv")

X = df.drop("class", axis=1)

customer = X.iloc[[0]]

processed_data = preprocessor.transform(customer)

prediction = model.predict(processed_data)

print("\n===== CREDIT SCORING PREDICTION =====")
if prediction[0]==1:
    print("credit status: GOOD CREDIT")
else:
    print("credit status: BAD CREDIT")
print("Prediction completed successfully!")