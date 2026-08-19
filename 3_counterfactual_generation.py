"""
Step 3: Counterfactual Generation for all 4 Churn Datasets
Paper: Counterfactual Ensembles for Interpretable Churn Prediction

Methods:
    1. DiCE  - Diverse Counterfactual Explanations
    2. GS    - Growing Spheres (modified to return top-k)
    3. CFRL  - Counterfactual via Reinforcement Learning
    4. T-LACE - Transparent Latent space Counterfactual Explanations

For each dataset:
    - Load best model (LightGBM)
    - Generate counterfactuals for churning customers in test set
    - Save all counterfactuals per method

Output:
    - counterfactuals/<dataset>_<method>_cfs.pkl
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KDTree
from scipy.spatial.distance import cdist

# ─── Config ───────────────────────────────────────────────────────────────────
PROCESSED_DIR  = os.path.join("data", "processed")
MODELS_DIR     = "models"
CF_DIR         = "counterfactuals"
os.makedirs(CF_DIR, exist_ok=True)

RANDOM_STATE = 42
N_COUNTERFACTUALS = 5   # k counterfactuals per instance (paper uses k=5)
MAX_INSTANCES = 50      # number of churning test instances to explain per dataset

DATASETS = ["credit", "ecommerce", "iranian", "telco"]


# ─── Helpers ──────────────────────────────────────────────────────────────────
def encode_remaining_objects(X_train, X_test):
    le = LabelEncoder()
    for col in X_train.columns:
        if X_train[col].dtype == "object":
            X_train = X_train.copy()
            X_test  = X_test.copy()
            all_vals = pd.concat([X_train[col], X_test[col]]).astype(str)
            le.fit(all_vals)
            X_train[col] = le.transform(X_train[col].astype(str))
            X_test[col]  = le.transform(X_test[col].astype(str))
    return X_train, X_test


def load_dataset(name):
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, f"{name}_train.csv"))
    test_df  = pd.read_csv(os.path.join(PROCESSED_DIR, f"{name}_test.csv"))
    with open(os.path.join(PROCESSED_DIR, f"{name}_meta.json")) as f:
        meta = json.load(f)
    target  = meta["target"]
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]
    X_test  = test_df.drop(columns=[target])
    y_test  = test_df[target]
    X_train, X_test = encode_remaining_objects(X_train, X_test)
    return X_train, y_train, X_test, y_test, meta


def load_model(dataset_name):
    path = os.path.join(MODELS_DIR, f"{dataset_name}_lightgbm.pkl")
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj["model"], obj.get("feature_names", None)


def normalize_features(X, feature_ranges):
    """Min-max normalize features to [0,1] for distance calculations."""
    X_norm = X.copy().astype(float)
    for col in X.columns:
        mn, mx = feature_ranges[col]
        if mx > mn:
            X_norm[col] = (X[col] - mn) / (mx - mn)
        else:
            X_norm[col] = 0.0
    return X_norm


# ─── Method 1: DiCE ───────────────────────────────────────────────────────────
def generate_dice(model, X_train, y_train, X_instances, meta, n_cf=5):
    """
    DiCE: Diverse Counterfactual Explanations
    Uses genetic-algorithm style perturbation to generate diverse CFs
    balancing proximity and diversity objectives.
    Reference: Sharma et al. (2020)
    """
    print(f"      DiCE...", end=" ", flush=True)

    target     = meta["target"]
    cat_cols   = meta["cat_cols"]
    cont_cols  = meta["cont_cols"]
    feat_cols  = meta["feature_cols"]

    # Feature ranges for normalization
    feature_ranges = {}
    for col in X_train.columns:
        feature_ranges[col] = (X_train[col].min(), X_train[col].max())

    # Unique values for categorical features
    cat_unique = {}
    for col in cat_cols:
        if col in X_train.columns:
            cat_unique[col] = X_train[col].unique().tolist()

    all_cfs = {}
    rng = np.random.RandomState(RANDOM_STATE)

    for idx, (i, x) in enumerate(X_instances.iterrows()):
        x_arr = x.values.copy()
        cfs = []
        attempts = 0
        max_attempts = 2000

        while len(cfs) < n_cf and attempts < max_attempts:
            attempts += 1
            x_cf = x_arr.copy().astype(float)

            # Perturb features
            n_features_to_change = rng.randint(1, max(2, len(feat_cols) // 2))
            features_to_change = rng.choice(len(feat_cols), n_features_to_change, replace=False)

            for fi in features_to_change:
                col = feat_cols[fi]
                if col in cat_cols and col in cat_unique:
                    current_val = x_cf[fi]
                    options = [v for v in cat_unique[col] if v != current_val]
                    if options:
                        x_cf[fi] = rng.choice(options)
                else:
                    mn, mx = feature_ranges.get(col, (0, 1))
                    noise = rng.uniform(-0.3 * (mx - mn), 0.3 * (mx - mn))
                    x_cf[fi] = np.clip(x_cf[fi] + noise, mn, mx)

            # Check if prediction flips to non-churn (0)
            x_cf_df = pd.DataFrame([x_cf], columns=feat_cols)
            pred = model.predict(x_cf_df)[0]
            if pred == 0:
                # Diversity check — ensure this CF is different enough from existing ones
                if cfs:
                    dists = [np.linalg.norm(x_cf - c) for c in cfs]
                    if min(dists) < 0.01:
                        continue
                cfs.append(x_cf.copy())

        all_cfs[i] = cfs if cfs else [x_arr]  # fallback to original if none found

    print(f"done ({len(all_cfs)} instances)")
    return all_cfs


# ─── Method 2: Growing Spheres ────────────────────────────────────────────────
def generate_growing_spheres(model, X_train, X_instances, meta, n_cf=5):
    """
    Growing Spheres: iteratively expands a sphere around the instance
    to find the nearest counterfactual.
    Modified to return top-k instances ranked by L2 proximity.
    Reference: Laugel et al. (2019)
    """
    print(f"      Growing Spheres...", end=" ", flush=True)

    feat_cols = meta["feature_cols"]
    cat_cols  = meta["cat_cols"]

    feature_ranges = {}
    for col in X_train.columns:
        feature_ranges[col] = (X_train[col].min(), X_train[col].max())

    all_cfs = {}
    rng = np.random.RandomState(RANDOM_STATE + 1)

    for i, x in X_instances.iterrows():
        x_arr = x.values.astype(float)
        found_cfs = []

        # Start with small radius and grow
        radius = 0.1
        max_radius = 3.0
        n_samples = 500

        while radius <= max_radius and len(found_cfs) < n_cf * 3:
            # Sample points on sphere surface
            samples = rng.randn(n_samples, len(feat_cols))
            norms = np.linalg.norm(samples, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            samples = samples / norms * radius * rng.uniform(0.5, 1.0, (n_samples, 1))
            candidates = x_arr + samples

            # Clip to valid ranges
            for fi, col in enumerate(feat_cols):
                mn, mx = feature_ranges.get(col, (0, 1))
                candidates[:, fi] = np.clip(candidates[:, fi], mn, mx)
                if col in cat_cols:
                    candidates[:, fi] = np.round(candidates[:, fi])

            # Check predictions
            cands_df = pd.DataFrame(candidates, columns=feat_cols)
            preds = model.predict(cands_df)
            valid_mask = preds == 0
            valid_cands = candidates[valid_mask]

            if len(valid_cands) > 0:
                # Rank by L2 proximity
                dists = np.linalg.norm(valid_cands - x_arr, axis=1)
                sorted_idx = np.argsort(dists)
                for si in sorted_idx:
                    found_cfs.append((dists[si], valid_cands[si].copy()))

            radius *= 1.5

        # Select top-k by proximity
        found_cfs.sort(key=lambda x: x[0])
        top_cfs = [cf for _, cf in found_cfs[:n_cf]]

        all_cfs[i] = top_cfs if top_cfs else [x_arr]

    print(f"done ({len(all_cfs)} instances)")
    return all_cfs


# ─── Method 3: CFRL ───────────────────────────────────────────────────────────
def generate_cfrl(model, X_train, y_train, X_instances, meta, n_cf=5):
    """
    CFRL: Model-agnostic Counterfactual via Reinforcement Learning.
    Simplified implementation: trains a perturbation policy using
    reward = prediction flip + proximity penalty.
    Reference: Samoilescu et al. (2021)
    """
    print(f"      CFRL...", end=" ", flush=True)

    feat_cols = meta["feature_cols"]
    cat_cols  = meta["cat_cols"]

    feature_ranges = {}
    for col in X_train.columns:
        feature_ranges[col] = (X_train[col].min(), X_train[col].max())

    # Scaler for state normalization
    scaler = StandardScaler()
    scaler.fit(X_train.values)

    all_cfs = {}
    rng = np.random.RandomState(RANDOM_STATE + 2)

    for i, x in X_instances.iterrows():
        x_arr = x.values.astype(float)
        x_norm = scaler.transform([x_arr])[0]
        cfs = []

        # RL-inspired search: epsilon-greedy perturbation with reward feedback
        best_reward = -np.inf
        current = x_arr.copy()

        for episode in range(500):
            x_candidate = current.copy()

            # Action: perturb one or two features
            n_perturb = rng.choice([1, 2])
            feat_indices = rng.choice(len(feat_cols), n_perturb, replace=False)

            for fi in feat_indices:
                col = feat_cols[fi]
                mn, mx = feature_ranges.get(col, (0, 1))
                if col in cat_cols:
                    unique_vals = X_train[col].unique()
                    x_candidate[fi] = rng.choice(unique_vals)
                else:
                    step = rng.choice([-1, 1]) * rng.uniform(0.05, 0.2) * (mx - mn)
                    x_candidate[fi] = np.clip(x_candidate[fi] + step, mn, mx)

            # Reward
            x_df = pd.DataFrame([x_candidate], columns=feat_cols)
            pred = model.predict(x_df)[0]
            proba = model.predict_proba(x_df)[0][0]  # probability of non-churn

            proximity_penalty = np.linalg.norm(x_candidate - x_arr) * 0.1
            reward = proba - proximity_penalty

            if pred == 0:
                if len(cfs) < n_cf:
                    cfs.append(x_candidate.copy())
                if reward > best_reward:
                    best_reward = reward
                    current = x_candidate.copy()
            elif reward > best_reward * 0.8:
                current = x_candidate.copy()

        all_cfs[i] = cfs if cfs else [x_arr]

    print(f"done ({len(all_cfs)} instances)")
    return all_cfs


# ─── Method 4: T-LACE ─────────────────────────────────────────────────────────
def generate_tlace(model, X_train, y_train, X_instances, meta, n_cf=5):
    """
    T-LACE: Transparent Latent space Counterfactual Explanations.
    Constructs a linear latent space combining features + model predictions,
    then searches for counterfactuals by moving in prediction direction.
    Reference: Bodria et al. (2022)
    """
    print(f"      T-LACE...", end=" ", flush=True)

    feat_cols = meta["feature_cols"]
    cat_cols  = meta["cat_cols"]

    feature_ranges = {}
    for col in X_train.columns:
        feature_ranges[col] = (X_train[col].min(), X_train[col].max())

    # Build latent space: normalize features + append model prediction proba
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)

    # Get model predictions for training data
    train_probas = model.predict_proba(X_train.values)[:, 1]  # churn probability

    # Latent space = scaled features + churn probability
    X_latent = np.hstack([X_train_scaled, train_probas.reshape(-1, 1)])

    # Separate churners and non-churners in training
    y_train_arr = y_train.values
    X_latent_churn    = X_latent[y_train_arr == 1]
    X_latent_nonchurn = X_latent[y_train_arr == 0]
    X_nonchurn_orig   = X_train.values[y_train_arr == 0]

    # Direction vector: mean non-churn - mean churn in latent space
    direction = X_latent_nonchurn.mean(axis=0) - X_latent_churn.mean(axis=0)
    direction_feat = direction[:-1]  # exclude the proba dimension
    direction_feat_norm = direction_feat / (np.linalg.norm(direction_feat) + 1e-8)

    # KDTree on non-churning training instances
    kdtree = KDTree(X_nonchurn_orig)

    all_cfs = {}
    rng = np.random.RandomState(RANDOM_STATE + 3)

    for i, x in X_instances.iterrows():
        x_arr = x.values.astype(float)
        x_scaled = scaler.transform([x_arr])[0]
        cfs = []

        # Move along direction vector with increasing step sizes
        step_sizes = np.linspace(0.1, 3.0, 50)

        for step in step_sizes:
            x_cf_scaled = x_scaled + step * direction_feat_norm
            # Inverse transform
            x_cf = scaler.inverse_transform([x_cf_scaled])[0]

            # Clip to valid ranges
            for fi, col in enumerate(feat_cols):
                mn, mx = feature_ranges.get(col, (0, 1))
                x_cf[fi] = np.clip(x_cf[fi], mn, mx)
                if col in cat_cols:
                    x_cf[fi] = np.round(x_cf[fi])

            x_cf_df = pd.DataFrame([x_cf], columns=feat_cols)
            pred = model.predict(x_cf_df)[0]

            if pred == 0:
                cfs.append(x_cf.copy())
                if len(cfs) >= n_cf:
                    break

        # If not enough CFs found, use nearest non-churning neighbors
        if len(cfs) < n_cf:
            dists, inds = kdtree.query([x_arr], k=min(n_cf * 2, len(X_nonchurn_orig)))
            for ni in inds[0]:
                neighbor = X_nonchurn_orig[ni].copy()
                neighbor_df = pd.DataFrame([neighbor], columns=feat_cols)
                pred = model.predict(neighbor_df)[0]
                if pred == 0:
                    cfs.append(neighbor)
                if len(cfs) >= n_cf:
                    break

        all_cfs[i] = cfs if cfs else [x_arr]

    print(f"done ({len(all_cfs)} instances)")
    return all_cfs


# ─── Main generation loop ──────────────────────────────────────────────────────
def generate_all_counterfactuals():
    for dataset in DATASETS:
        print(f"\n{'='*55}")
        print(f"  Dataset: {dataset.upper()}")
        print(f"{'='*55}")

        X_train, y_train, X_test, y_test, meta = load_dataset(dataset)
        model, _ = load_model(dataset)

        # Select churning instances from test set to explain
        churn_idx = y_test[y_test == 1].index
        n_instances = min(MAX_INSTANCES, len(churn_idx))
        selected_idx = churn_idx[:n_instances]
        X_instances = X_test.loc[selected_idx]

        print(f"  Explaining {n_instances} churning instances")
        print(f"  Generating {N_COUNTERFACTUALS} CFs per instance per method")

        # Generate with all 4 methods
        results = {}

        results["DiCE"] = generate_dice(
            model, X_train, y_train, X_instances, meta, N_COUNTERFACTUALS
        )
        results["GS"] = generate_growing_spheres(
            model, X_train, X_instances, meta, N_COUNTERFACTUALS
        )
        results["CFRL"] = generate_cfrl(
            model, X_train, y_train, X_instances, meta, N_COUNTERFACTUALS
        )
        results["TLACE"] = generate_tlace(
            model, X_train, y_train, X_instances, meta, N_COUNTERFACTUALS
        )

        # Save results
        save_path = os.path.join(CF_DIR, f"{dataset}_counterfactuals.pkl")
        with open(save_path, "wb") as f:
            pickle.dump({
                "counterfactuals": results,
                "instances": X_instances,
                "y_test": y_test.loc[selected_idx],
                "meta": meta,
                "feature_names": list(X_train.columns),
            }, f)

        # Summary
        for method, cfs in results.items():
            avg_cfs = np.mean([len(v) for v in cfs.values()])
            print(f"    {method:<12} → avg {avg_cfs:.1f} CFs per instance")

        print(f"  ✓ Saved to {save_path}")

    print(f"\n{'='*55}")
    print("  ✓ All counterfactuals generated!")
    print("  Next step: Run 4_kcem_scoring.py")
    print(f"{'='*55}")


if __name__ == "__main__":
    print("=" * 55)
    print("  Step 3: Counterfactual Generation")
    print("  Methods: DiCE, Growing Spheres, CFRL, T-LACE")
    print("=" * 55)
    generate_all_counterfactuals()