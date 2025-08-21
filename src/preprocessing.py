import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def load_data(csv_path: str):
    """Load transactions dataset, drop leakage column, and split X/y."""
    df = pd.read_csv(csv_path)

    # Drop leakage column
    if "isFlaggedFraud" in df.columns:
        df = df.drop(columns=["isFlaggedFraud"])

    X = df.drop(columns=["isFraud"])
    y = df["isFraud"]
    return X, y

def build_preprocessor():
    """Build preprocessing pipeline for numeric & categorical features."""
    numeric_features = ["amount", "oldbalanceOrg", "newbalanceOrig",
                        "oldbalanceDest", "newbalanceDest"]
    categorical_features = ["type"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )
    return preprocessor

def load_and_preprocess_data(csv_path: str):
    """Helper: load dataset and return X, y, and preprocessor."""
    X, y = load_data(csv_path)
    preprocessor = build_preprocessor()
    return X, y, preprocessor