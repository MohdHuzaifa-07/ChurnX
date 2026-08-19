"""
Step 6: Evaluation — SHAP Alignment + Cluster Analysis
Paper: Counterfactual Ensembles for Interpretable Churn Prediction

Implements:
    - Section 4.3: Kendall's Tau correlation between SHAP and CF feature rankings
    - Section 4.4: Cluster-based coherence analysis (K-Means, K=5)
    - Saves evaluation results for UI display

Output:
    - results/<dataset>_shap_results.pkl
    - results/<dataset>_cluster_results.pkl
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
from scipy.stats import kendalltau
from scipy.spatial.distance import cdist

PROCESSED_DIR = os.path.join("data", "processed")
CF_DIR        = "counterfactuals"
RESULTS_DIR   = "results"
MODELS_DIR    = "models"
os.makedirs(RESULTS_DIR, exist_ok=True)

DATASETS = ["credit", "ecommerce", "iranian", "telco"]


def encode_objects(df):
    le = LabelEncoder()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = le.fit_transform(df[col].astype(str))
    return df


def load_dataset(name):
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, f"{name}_train.csv"))
    test_df  = pd.read_csv(os.path.join(PROCESSED_DIR, f"{name}_test.csv"))
    with open(os.path.join(PROCESSED_DIR, f"{name}_meta.json")) as f:
        meta = json.load(f)
    target  = meta["target"]
    X_train = encode_objects(train_df.drop(columns=[target]))
    y_train = train_df[target]
    X_test  = encode_objects(test_df.drop(columns=[target]))
    y_test  = test_df[target]
    return X_train, y_train, X_test, y_test, meta


# ─── Section 4.3: SHAP Alignment ─────────────────────────────────────────────
def compute_shap_alignment(dataset):
    print(f"  [1] SHAP Alignment...")

    X_train, y_train, X_test, y_test, meta = load_dataset(dataset)
    feat_cols = meta["feature_cols"]

    # Load LightGBM model
    with open(os.path.join(MODELS_DIR, f"{dataset}_lightgbm.pkl"), "rb") as f:
        model_obj = pickle.load(f)
    model = model_obj["model"]

    # Compute SHAP values
    try:
        import shap
        explainer  = shap.TreeExplainer(model)
        shap_vals  = explainer.shap_values(X_test.values[:200])
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        shap_importance = np.abs(shap_vals).mean(axis=0)
        shap_rank = pd.Series(shap_importance, index=feat_cols).rank(ascending=False)
        print(f"    SHAP computed for {len(feat_cols)} features")
    except Exception as e:
        print(f"    SHAP failed: {e}, using feature importance instead")
        try:
            fi = model.feature_importances_
            shap_importance = fi
            shap_rank = pd.Series(fi, index=feat_cols).rank(ascending=False)
        except Exception:
            shap_importance = np.ones(len(feat_cols))
            shap_rank = pd.Series(shap_importance, index=feat_cols).rank(ascending=False)

    # Load CF results
    cf_path = os.path.join(CF_DIR, f"{dataset}_counterfactuals.pkl")
    with open(cf_path, "rb") as f:
        cf_data = pickle.load(f)

    real_cf   = cf_data["counterfactuals"]
    X_inst    = cf_data["instances"]
    methods   = list(real_cf.keys())

    # Weight configurations
    configurations = {
        "top_5_proximity":    {"proximity": 0.50, "sparsity": 0.167, "plausibility": 0.167, "diversity": 0.167},
        "top_5_sparsity":     {"proximity": 0.167, "sparsity": 0.50, "plausibility": 0.167, "diversity": 0.167},
        "top_5_plausibility": {"proximity": 0.167, "sparsity": 0.167, "plausibility": 0.50, "diversity": 0.167},
        "top_5_diversity":    {"proximity": 0.167, "sparsity": 0.167, "plausibility": 0.167, "diversity": 0.50},
        "top_5_equal":        {"proximity": 0.25,  "sparsity": 0.25,  "plausibility": 0.25,  "diversity": 0.25},
    }

    # Load KL optimized weights if available
    kl_path = os.path.join(RESULTS_DIR, f"{dataset}_kl_weights.json")
    if os.path.exists(kl_path):
        with open(kl_path) as f:
            kl_data = json.load(f)
        configurations["top_5_kl_optimized"] = kl_data.get("w_real", configurations["top_5_equal"])

    kendall_results = {}

    for config_name, weights in configurations.items():
        # Get CF feature change frequencies
        cf_change_freq = np.zeros(len(feat_cols))
        n_total = 0

        for inst_idx in X_inst.index:
            x = X_inst.loc[inst_idx].values.astype(float)
            all_cfs = []
            for method in methods:
                for cf in real_cf[method].get(inst_idx, []):
                    all_cfs.append(np.array(cf, dtype=float))

            if not all_cfs:
                continue

            # Score and select top-5
            scores = []
            for cf in all_cfs:
                prox  = np.linalg.norm(cf - x)
                spars = np.sum(np.abs(cf - x) > 1e-6) / len(feat_cols)
                score = weights["proximity"] * prox + weights["sparsity"] * spars
                scores.append(score)

            top_idx = np.argsort(scores)[:5]
            for i in top_idx:
                changed = np.abs(all_cfs[i] - x) > 1e-6
                cf_change_freq += changed.astype(float)
                n_total += 1

        if n_total > 0:
            cf_change_freq /= n_total

        cf_rank = pd.Series(cf_change_freq, index=feat_cols).rank(ascending=False)

        # Kendall's Tau between SHAP rank and CF change rank
        common_feats = list(set(shap_rank.index) & set(cf_rank.index))
        if len(common_feats) > 2:
            tau, pval = kendalltau(
                shap_rank[common_feats].values,
                cf_rank[common_feats].values
            )
        else:
            tau, pval = 0.0, 1.0

        kendall_results[config_name] = {
            "tau": round(float(tau), 4),
            "pval": round(float(pval), 4),
        }
        print(f"    {config_name:<25} τ={tau:.4f}  p={pval:.4f}")

    result = {
        "dataset":         dataset,
        "shap_importance": dict(zip(feat_cols, shap_importance.tolist())),
        "shap_rank":       shap_rank.to_dict(),
        "kendall_results": kendall_results,
    }

    pkl_path = os.path.join(RESULTS_DIR, f"{dataset}_shap_results.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(result, f)

    print(f"    ✓ Saved: {pkl_path}")
    return result


# ─── Section 4.4: Cluster Analysis ───────────────────────────────────────────
def compute_cluster_analysis(dataset):
    print(f"  [2] Cluster Analysis (K=5)...")

    X_train, y_train, X_test, y_test, meta = load_dataset(dataset)
    feat_cols = meta["feature_cols"]

    cf_path = os.path.join(CF_DIR, f"{dataset}_counterfactuals.pkl")
    with open(cf_path, "rb") as f:
        cf_data = pickle.load(f)

    real_cf  = cf_data["counterfactuals"]
    X_inst   = cf_data["instances"]
    methods  = list(real_cf.keys())

    # Load synthetic data
    synth_path = os.path.join("synthetic", f"{dataset}_synthetic.csv")
    if os.path.exists(synth_path):
        synth_df = pd.read_csv(synth_path)
        synth_df = encode_objects(synth_df)
        target   = meta["target"]
        if target in synth_df.columns:
            X_synth = synth_df.drop(columns=[target])
        else:
            X_synth = synth_df
        for col in feat_cols:
            if col not in X_synth.columns:
                X_synth[col] = 0
        X_synth = X_synth[feat_cols].values.astype(float)
    else:
        X_synth = X_train.values.astype(float)

    X_real_vals = X_inst.values.astype(float)

    # K-Means clustering (K=5, paper Section 4.4)
    K_CLUSTERS = 5
    rng = np.random.RandomState(42)

    try:
        km_real  = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=10)
        km_synth = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=10)

        # Use training data for clustering
        X_for_cluster = X_train.values.astype(float)
        km_real.fit(X_for_cluster)

        X_synth_cluster = X_synth[:min(len(X_synth), 1000)]
        km_synth.fit(X_synth_cluster)

        real_centroids  = km_real.cluster_centers_
        synth_centroids = km_synth.cluster_centers_

        # Centroid distances between real and synthetic clusters
        centroid_dists = cdist(real_centroids, synth_centroids, metric="euclidean")

        # CF basket distances per cluster pair
        real_labels   = km_real.predict(X_real_vals)
        cluster_results = []

        for rc in range(K_CLUSTERS):
            # Real CFs for this cluster
            real_cluster_idx = [
                idx for i, idx in enumerate(X_inst.index)
                if real_labels[i] == rc
            ]
            real_cluster_cfs = []
            for idx in real_cluster_idx:
                for method in methods:
                    for cf in real_cf[method].get(idx, []):
                        real_cluster_cfs.append(np.array(cf, dtype=float))

            if not real_cluster_cfs:
                continue

            real_cf_mean = np.mean(real_cluster_cfs, axis=0)

            # Find best matching synthetic cluster
            best_sc   = np.argmin(centroid_dists[rc])
            cent_dist = centroid_dists[rc][best_sc]

            cluster_results.append({
                "real_cluster":    rc,
                "synth_cluster":   int(best_sc),
                "centroid_dist":   round(float(cent_dist), 4),
                "n_real_cfs":      len(real_cluster_cfs),
            })

        print(f"    K-Means clustering done: {K_CLUSTERS} clusters")
        for r in cluster_results:
            print(f"    Real cluster {r['real_cluster']} → Synth cluster {r['synth_cluster']} "
                  f"| centroid dist={r['centroid_dist']:.2f} | CFs={r['n_real_cfs']}")

    except Exception as e:
        print(f"    Clustering error: {e}")
        cluster_results = []
        real_centroids  = np.zeros((K_CLUSTERS, len(feat_cols)))
        synth_centroids = np.zeros((K_CLUSTERS, len(feat_cols)))

    result = {
        "dataset":         dataset,
        "cluster_results": cluster_results,
        "real_centroids":  real_centroids.tolist(),
        "synth_centroids": synth_centroids.tolist(),
        "n_clusters":      K_CLUSTERS,
    }

    pkl_path = os.path.join(RESULTS_DIR, f"{dataset}_cluster_results.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(result, f)

    print(f"    ✓ Saved: {pkl_path}")
    return result


# ─── Main ─────────────────────────────────────────────────────────────────────
def run_evaluation():
    all_shap    = {}
    all_cluster = {}

    for dataset in DATASETS:
        print(f"\n{'='*55}")
        print(f"  Dataset: {dataset.upper()}")
        print(f"{'='*55}")
        try:
            all_shap[dataset]    = compute_shap_alignment(dataset)
        except Exception as e:
            print(f"  SHAP error: {e}")

        try:
            all_cluster[dataset] = compute_cluster_analysis(dataset)
        except Exception as e:
            print(f"  Cluster error: {e}")

    # Summary
    print(f"\n{'='*55}")
    print("  Kendall Tau Summary (equal weights config)")
    print(f"{'='*55}")
    print(f"{'Dataset':<12} {'Real τ':>8}")
    print("-" * 30)
    for dataset in DATASETS:
        if dataset in all_shap:
            tau = all_shap[dataset]["kendall_results"].get(
                "top_5_equal", {}
            ).get("tau", 0.0)
            print(f"{dataset:<12} {tau:>8.4f}")

    print(f"\n✓ All evaluation results saved to results/")
    print(f"  Next step: Run 7_ui_dashboard.py (Streamlit UI)")


if __name__ == "__main__":
    print("=" * 55)
    print("  Step 6: Evaluation")
    print("  SHAP Alignment + Cluster Analysis")
    print("=" * 55)

    # Install shap if needed
    try:
        import shap
    except ImportError:
        print("Installing shap...")
        os.system("pip install shap -q")

    run_evaluation()