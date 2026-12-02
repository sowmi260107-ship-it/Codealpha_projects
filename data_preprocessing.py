
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

def preprocess_data():

    df = pd.read_csv("data/credit_data.csv")

    X = df.drop("class", axis=1)
    y = df["class"]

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

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    print("Preprocessing completed!")

    return X_train, X_test, y_train, y_test,preprocessor
