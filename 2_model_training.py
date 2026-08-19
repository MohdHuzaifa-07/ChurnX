"""
Step 2: Model Training for all 4 Churn Datasets
Paper: Counterfactual Ensembles for Interpretable Churn Prediction

Models: LightGBM, XGBoost, Random Forest, MLP
- Randomized grid search with 5-fold cross-validation
- Optimizing for ROC AUC score
- Class imbalance handled via class_weight / scale_pos_weight
- Metrics: F1 Score, Matthews Correlation Coefficient (MCC)
- Best model (LightGBM) saved per dataset

Output:
    - models/<dataset>_<model>.pkl
    - models/results_table1.csv
"""

import os
import json
import pickle
import warnings
import pandas as pd
import numpy as np
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.preprocessing import StandardScaler, LabelEncoder
import lightgbm as lgb
import xgboost as xgb

# ─── Config ───────────────────────────────────────────────────────────────────
PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

RANDOM_STATE = 42
CV_FOLDS = 5
N_ITER = 20

DATASETS = ["credit", "ecommerce", "iranian", "telco"]

# ─── Hyperparameter Grids ─────────────────────────────────────────────────────
PARAM_GRIDS = {
    "LightGBM": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [3, 5, 7, -1],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "num_leaves": [15, 31, 63],
        "min_child_samples": [10, 20, 30],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
    },
    "XGBoost": {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
    },
    "RandomForest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
    },
    "MLP": {
        "hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64), (128, 64, 32)],
        "activation": ["relu", "tanh"],
        "alpha": [0.0001, 0.001, 0.01],
        "learning_rate_init": [0.001, 0.01],
        "max_iter": [200, 300],
    },
}


# ─── Fix any remaining object columns ────────────────────────────────────────
def encode_remaining_objects(X_train, X_test):
    le = LabelEncoder()
    for col in X_train.columns:
        if X_train[col].dtype == "object":
            print(f"      [Auto-fix] Encoding column: '{col}'")
            X_train = X_train.copy()
            X_test  = X_test.copy()
            all_vals = pd.concat([X_train[col], X_test[col]]).astype(str)
            le.fit(all_vals)
            X_train[col] = le.transform(X_train[col].astype(str))
            X_test[col]  = le.transform(X_test[col].astype(str))
    return X_train, X_test


# ─── Load dataset ─────────────────────────────────────────────────────────────
def load_dataset(name):
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, f"{name}_train.csv"))
    test_df  = pd.read_csv(os.path.join(PROCESSED_DIR, f"{name}_test.csv"))

    with open(os.path.join(PROCESSED_DIR, f"{name}_meta.json")) as f:
        meta = json.load(f)

    target   = meta["target"]
    X_train  = train_df.drop(columns=[target])
    y_train  = train_df[target]
    X_test   = test_df.drop(columns=[target])
    y_test   = test_df[target]

    X_train, X_test = encode_remaining_objects(X_train, X_test)

    return X_train, y_train, X_test, y_test, meta


# ─── Build model ──────────────────────────────────────────────────────────────
def build_model(model_name, scale_pos_weight):
    if model_name == "LightGBM":
        return lgb.LGBMClassifier(
            random_state=RANDOM_STATE,
            scale_pos_weight=scale_pos_weight,
            verbose=-1,
        )
    elif model_name == "XGBoost":
        return xgb.XGBClassifier(
            random_state=RANDOM_STATE,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            verbosity=0,
        )
    elif model_name == "RandomForest":
        return RandomForestClassifier(
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1,
        )
    elif model_name == "MLP":
        return MLPClassifier(
            random_state=RANDOM_STATE,
            early_stopping=True,
        )


# ─── Train one model ──────────────────────────────────────────────────────────
def train_model(model_name, X_train, y_train, X_test, y_test, dataset_name):
    print(f"    Training {model_name}...", end=" ", flush=True)

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos

    scaler = None
    if model_name == "MLP":
        scaler = StandardScaler()
        X_train_fit = scaler.fit_transform(X_train)
        X_test_fit  = scaler.transform(X_test)
    else:
        X_train_fit = X_train.values
        X_test_fit  = X_test.values

    model = build_model(model_name, scale_pos_weight)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        model,
        param_distributions=PARAM_GRIDS[model_name],
        n_iter=N_ITER,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train_fit, y_train)
    best_model = search.best_estimator_

    y_pred = best_model.predict(X_test_fit)
    f1  = f1_score(y_test, y_pred, average="weighted")
    mcc = matthews_corrcoef(y_test, y_pred)

    print(f"F1={f1:.2f}  MCC={mcc:.2f}")

    model_path = os.path.join(MODELS_DIR, f"{dataset_name}_{model_name.lower()}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({
            "model": best_model,
            "scaler": scaler,
            "params": search.best_params_,
            "feature_names": list(X_train.columns),
        }, f)

    return f1, mcc, best_model, scaler


# ─── Train all ────────────────────────────────────────────────────────────────
def train_all():
    results = []
    model_names = ["LightGBM", "XGBoost", "RandomForest", "MLP"]

    for dataset in DATASETS:
        print(f"\n{'='*55}")
        print(f"  Dataset: {dataset.upper()}")
        print(f"{'='*55}")

        X_train, y_train, X_test, y_test, meta = load_dataset(dataset)
        print(f"  Train: {len(X_train)} | Test: {len(X_test)} | Features: {X_train.shape[1]}")

        dataset_results = {"Dataset": dataset}

        for model_name in model_names:
            f1, mcc, _, _ = train_model(
                model_name, X_train, y_train, X_test, y_test, dataset
            )
            dataset_results[f"{model_name}_F1"]  = round(f1, 2)
            dataset_results[f"{model_name}_MCC"] = round(mcc, 2)

        results.append(dataset_results)

    return results


# ─── Print Table 1 ────────────────────────────────────────────────────────────
def print_table1(results):
    print(f"\n{'='*55}")
    print("  TABLE 1 — Model Performance (Paper Reproduction)")
    print(f"{'='*55}")
    print(f"{'Dataset':<12} {'Metric':<8} {'LGB':>6} {'XGB':>6} {'RF':>6} {'MLP':>6}")
    print("-" * 55)

    for r in results:
        d = r["Dataset"]
        print(f"{d:<12} {'F1':<8} {r['LightGBM_F1']:>6} {r['XGBoost_F1']:>6} {r['RandomForest_F1']:>6} {r['MLP_F1']:>6}")
        print(f"{'':12} {'MCC':<8} {r['LightGBM_MCC']:>6} {r['XGBoost_MCC']:>6} {r['RandomForest_MCC']:>6} {r['MLP_MCC']:>6}")
        print("-" * 55)

    rows = []
    for r in results:
        d = r["Dataset"]
        rows.append({"Dataset": d, "Metric": "F1",
            "LGB": r["LightGBM_F1"], "XGB": r["XGBoost_F1"],
            "RF": r["RandomForest_F1"], "MLP": r["MLP_F1"]})
        rows.append({"Dataset": d, "Metric": "MCC",
            "LGB": r["LightGBM_MCC"], "XGB": r["XGBoost_MCC"],
            "RF": r["RandomForest_MCC"], "MLP": r["MLP_MCC"]})

    pd.DataFrame(rows).to_csv(os.path.join(MODELS_DIR, "results_table1.csv"), index=False)
    print(f"\n✓ Results saved to models/results_table1.csv")
    print(f"✓ All models saved to models/")
    print(f"\n  Next step: Run 3_counterfactual_generation.py")


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Step 2: Model Training")
    print("  Models: LightGBM, XGBoost, Random Forest, MLP")
    print("  CV: 5-fold Stratified | Scoring: ROC AUC")
    print("=" * 55)

    results = train_all()
    print_table1(results)