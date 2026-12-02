import joblib
from data_preprocessing import preprocess_data
from model_training import train_model, train_random_forest
from evaluation import evaluate_model

# Preprocess data
X_train, X_test, y_train, y_test, preprocessor = preprocess_data()

# Logistic Regression
print("\n===== LOGISTIC REGRESSION =====")
model1 = train_model(X_train, y_train)
evaluate_model(model1, X_test, y_test)

# Random Forest
print("\n===== RANDOM FOREST =====")
model2 = train_random_forest(X_train, y_train)
evaluate_model(model2, X_test, y_test)
from model_training import train_weighted_logistic

print("\n===== WEIGHTED LOGISTIC REGRESSION =====")

model3 = train_weighted_logistic(X_train, y_train)

evaluate_model(model3, X_test, y_test)
joblib.dump(model3, "credit_scoring_model.pkl")

print("Model saved successfully!")
joblib.dump(model3, "credit_scoring_model.pkl")
joblib.dump(preprocessor, "credit_preprocessor.pkl")

print("Model and preprocessor saved successfully!")
