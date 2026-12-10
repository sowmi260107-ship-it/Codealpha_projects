
from ucimlrepo import fetch_ucirepo
import pandas as pd
import os

# Create data folder
os.makedirs("data", exist_ok=True)

# Download German Credit dataset
credit = fetch_ucirepo(id=144)

# Get features and target
X = credit.data.features
y = credit.data.targets

# Combine both
df = pd.concat([X, y], axis=1)

# Save dataset
df.to_csv("data/credit_data.csv", index=False)

# Display dataset information
print("Dataset downloaded successfully!")
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

from ucimlrepo import fetch_ucirepo
import pandas as pd
import os

# Create data folder
os.makedirs("data", exist_ok=True)

# Download German Credit dataset
credit = fetch_ucirepo(id=144)

# Get features and target
X = credit.data.features
y = credit.data.targets

# Combine both
df = pd.concat([X, y], axis=1)

# Save dataset
df.to_csv("data/credit_data.csv", index=False)

# Display dataset information
print("Dataset downloaded successfully!")
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Class Distribution:")
print(df["class"].value_counts())

print("\nStatistical Summary:")
print(df.describe())
print("\nCredit Class Counts:")
print(df["class"].value_counts())

print("\nMissing Values Total:")
print(df.isnull().sum().sum())
print("\nData Types:")
print(df.dtypes)

print("\nUnique Values:")
for col in df.columns:
    print(col, ":", df[col].nunique())

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# Separate input and output
X = df.drop("class", axis=1)
y = df["class"]

# Identify categorical and numerical columns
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

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Apply preprocessing
X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

print("\nPreprocessing completed!")
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
