import os
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def run_pipeline():
    # 1. Load Data
    df = pd.read_csv('synthetic_patient_data.csv')

    # Drop Identifier
    df = df.drop(columns=['patient_id'])

    # Separate features and target
    X = df.drop(columns=['disease_diagnosis'])
    y = df['disease_diagnosis'].astype(int)

    # 2. Identify Feature Types
    numerical_cols = ['age', 'bmi', 'glucose_level', 'blood_pressure_systolic',
                      'blood_pressure_diastolic', 'cholesterol_total', 'hemoglobin_a1c', 'wbc_count']
    categorical_cols = ['gender']
    symptom_cols = ['fatigue_level', 'frequent_urination', 'unexplained_weight_loss',
                    'chest_discomfort', 'blurred_vision']

    # 3. Define Preprocessors
    # Numerical preprocessor (Median Imputation + Standard Scaler)
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical preprocessor (Most Frequent Imputation + One Hot Encoding)
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Symptoms / Flags preprocessor (Most Frequent Imputation only)
    symptom_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent'))
    ])

    # Combine preprocessors in ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols),
            ('sym', symptom_transformer, symptom_cols)
        ]
    )

    # 4. Stratified Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 5. Define Models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42, n_jobs=-1)
    }

    results = {}
    pipelines = {}

    # 6. Train and Evaluate each model
    for name, model in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        pipeline.fit(X_train, y_train)
        pipelines[name] = pipeline

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)

        # Performance metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        roc_auc = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')

        results[name] = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'ROC-AUC': roc_auc
        }

    # 7. Print comparisons
    comparison_df = pd.DataFrame(results).T
    print("\n--- Model Evaluation Summary Table ---")
    print(comparison_df.to_markdown())

    # 8. Select best model based on F1-Score
    best_model_name = max(results, key=lambda k: results[k]['F1-Score'])
    best_pipeline = pipelines[best_model_name]
    print(f"\nBest performing model: {best_model_name} (F1-Score: {results[best_model_name]['F1-Score']:.4f})")

    # 9. Extract and retrieve transformed feature names
    # Get gender encoded feature names
    gender_encoder = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
    gender_feature_names = list(gender_encoder.get_feature_names_out(categorical_cols))

    all_feature_names = numerical_cols + gender_feature_names + symptom_cols

    # Extract Feature Importances
    feature_importances = {}
    classifier = best_pipeline.named_steps['classifier']

    if hasattr(classifier, 'feature_importances_'):
        importances = classifier.feature_importances_
        for name, val in zip(all_feature_names, importances):
            feature_importances[name] = float(val)
    elif hasattr(classifier, 'coef_'):
        # For Logistic Regression, sum absolute coefficients over classes
        importances = np.sum(np.abs(classifier.coef_), axis=0)
        importances_norm = importances / np.sum(importances)
        for name, val in zip(all_feature_names, importances_norm):
            feature_importances[name] = float(val)

    # Sort features by importance
    sorted_importances = dict(sorted(feature_importances.items(), key=lambda item: item[1], reverse=True))

    # 10. Save Pipeline and Metadata
    joblib.dump(best_pipeline, 'disease_model_pipeline.joblib')
    print("\nSaved complete preprocessing and model pipeline to 'disease_model_pipeline.joblib'")

    metadata = {
        'best_model': best_model_name,
        'evaluation_metrics': results[best_model_name],
        'feature_names': all_feature_names,
        'feature_importances': sorted_importances
    }

    with open('metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
    print("Saved pipeline metadata and feature importances to 'metadata.json'")

if __name__ == '__main__':
    run_pipeline()
