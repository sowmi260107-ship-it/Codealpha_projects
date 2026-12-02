
from sklearn.linear_model import LogisticRegression

def train_model(X_train, y_train):

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    print("Model training completed!")

    return model

from sklearn.ensemble import RandomForestClassifier

def train_random_forest(X_train, y_train):

    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    print("Random Forest training completed!")

    return model

def train_weighted_logistic(X_train, y_train):

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        C=1.0
    )

    model.fit(X_train, y_train)

    print("Weighted Logistic Regression training completed!")

    return model

