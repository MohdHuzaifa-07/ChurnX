"""
Step 1: Data Preprocessing for all 4 Churn Datasets
Paper: Counterfactual Ensembles for Interpretable Churn Prediction

Datasets:
    1. Customer-Churn-Records.csv       → Credit Card Bank Churn
    2. data_ecommerce_customer_churn.csv → E-commerce Churn
    3. iranian_churn.csv                 → Iranian Churn
    4. WA_Fn-UseC_-Telco-Customer-Churn.csv → Telco Churn

Output:
    - data/processed/<dataset>_train.csv
    - data/processed/<dataset>_test.csv
    - data/processed/<dataset>_meta.json  (feature names, cat/cont columns, target)
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ─── Config ───────────────────────────────────────────────────────────────────
DATA_DIR = "data"
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2   # 80/20 split (paper uses test set for evaluation)

# ─── 1. Credit Card Bank Churn ────────────────────────────────────────────────
def preprocess_credit():
    print("\n[1/4] Credit Card Bank Churn")
    df = pd.read_csv(os.path.join(DATA_DIR, "Customer-Churn-Records.csv"))
    print(f"  Raw shape: {df.shape}")

    # Drop non-informative columns
    drop_cols = ["RowNumber", "CustomerId", "Surname"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Target column
    target = "Exited"   # 1 = churned, 0 = retained
    print(f"  Churn ratio: {df[target].mean():.2f}")

    # Categorical columns
    cat_cols = ["Geography", "Gender"]
    cont_cols = [c for c in df.columns if c not in cat_cols + [target]]

    # Label encode categoricals
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    # Train/test split
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    _save(X_train, y_train, X_test, y_test, "credit", target, cat_cols, cont_cols)
    return df, cat_cols, cont_cols, target


# ─── 2. E-commerce Churn ──────────────────────────────────────────────────────
def preprocess_ecommerce():
    print("\n[2/4] E-commerce Customer Churn")
    df = pd.read_csv(os.path.join(DATA_DIR, "data_ecommerce_customer_churn.csv"))
    print(f"  Raw shape: {df.shape}")

    # Drop ID column if present
    drop_cols = ["CustomerID"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # Target column
    target = "Churn"
    print(f"  Churn ratio: {df[target].mean():.2f}")

    # Handle missing values — fill numeric with median, categorical with mode
    for col in df.columns:
        if df[col].dtype == "object":
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

    # Categorical columns
    cat_cols = [c for c in df.select_dtypes(include="object").columns if c != target]
    cont_cols = [c for c in df.columns if c not in cat_cols + [target]]

    # Label encode categoricals
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    # Train/test split
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    _save(X_train, y_train, X_test, y_test, "ecommerce", target, cat_cols, cont_cols)
    return df, cat_cols, cont_cols, target


# ─── 3. Iranian Churn ─────────────────────────────────────────────────────────
def preprocess_iranian():
    print("\n[3/4] Iranian Churn Dataset")
    df = pd.read_csv(os.path.join(DATA_DIR, "iranian_churn.csv"))
    print(f"  Raw shape: {df.shape}")

    # Target column (may be 'Churn' or similar)
    # Detect target column
    possible_targets = ["Churn", "churn", "CHURN"]
    target = next((c for c in possible_targets if c in df.columns), None)
    if target is None:
        # Last column is typically the target in UCI datasets
        target = df.columns[-1]
    print(f"  Target column: '{target}'")
    print(f"  Churn ratio: {df[target].mean():.2f}")

    # Handle missing values
    for col in df.columns:
        if df[col].dtype == "object":
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

    # Categorical columns
    cat_cols = [c for c in df.select_dtypes(include="object").columns if c != target]
    cont_cols = [c for c in df.columns if c not in cat_cols + [target]]

    # Label encode categoricals
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    # Train/test split
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    _save(X_train, y_train, X_test, y_test, "iranian", target, cat_cols, cont_cols)
    return df, cat_cols, cont_cols, target


# ─── 4. Telco Customer Churn ──────────────────────────────────────────────────
def preprocess_telco():
    print("\n[4/4] Telco Customer Churn")
    df = pd.read_csv(os.path.join(DATA_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv"))
    print(f"  Raw shape: {df.shape}")

    # Drop customer ID
    drop_cols = ["customerID"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # TotalCharges has spaces instead of NaN — fix it
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Target column
    target = "Churn"
    # Convert Yes/No to 1/0
    if df[target].dtype == "object":
        df[target] = df[target].map({"Yes": 1, "No": 0})
    print(f"  Churn ratio: {df[target].mean():.2f}")

    # Handle missing values
    for col in df.columns:
        if df[col].dtype == "object":
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

    # Categorical columns
    cat_cols = [c for c in df.select_dtypes(include="object").columns if c != target]
    cont_cols = [c for c in df.columns if c not in cat_cols + [target]]

    # Label encode categoricals
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    # Train/test split
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    _save(X_train, y_train, X_test, y_test, "telco", target, cat_cols, cont_cols)
    return df, cat_cols, cont_cols, target


# ─── Helper: Save processed splits + metadata ─────────────────────────────────
def _save(X_train, y_train, X_test, y_test, name, target, cat_cols, cont_cols):
    # Save train set
    train_df = X_train.copy()
    train_df[target] = y_train.values
    train_df.to_csv(os.path.join(PROCESSED_DIR, f"{name}_train.csv"), index=False)

    # Save test set
    test_df = X_test.copy()
    test_df[target] = y_test.values
    test_df.to_csv(os.path.join(PROCESSED_DIR, f"{name}_test.csv"), index=False)

    # Save metadata (needed by k-CEM scoring functions)
    meta = {
        "target": target,
        "cat_cols": cat_cols,
        "cont_cols": cont_cols,
        "feature_cols": list(X_train.columns),
        "n_features": len(X_train.columns),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "churn_ratio_train": float(y_train.mean()),
        "churn_ratio_test": float(y_test.mean()),
    }
    with open(os.path.join(PROCESSED_DIR, f"{name}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"  Categorical features ({len(cat_cols)}): {cat_cols}")
    print(f"  Continuous features  ({len(cont_cols)}): {cont_cols}")
    print(f"  Saved to: data/processed/{name}_*.csv")


# ─── Run all ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Preprocessing all 4 Churn Datasets")
    print("=" * 60)

    preprocess_credit()
    preprocess_ecommerce()
    preprocess_iranian()
    preprocess_telco()

    print("\n✓ All datasets preprocessed and saved to data/processed/")
    print("  Next step: Run 2_model_training.py")