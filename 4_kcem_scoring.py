"""
Step 4: k-CEM Scoring — k-Counterfactual Ensemble Method
Paper: Counterfactual Ensembles for Interpretable Churn Prediction

Implements:
    - 4 Metrics: Proximity (L1,L2,Linf), Sparsity, Plausibility, Diversity
    - 2 Scoring modes: Linear and Hierarchical (Section 3.3)
    - Top-k selection per instance

Output:
    - results/<dataset>_kcem_results.pkl
    - results/<dataset>_kcem_equal_linear.csv
"""

import os
import json
import pickle
import warnings
import traceback
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.neighbors import KDTree
from sklearn.preprocessing import LabelEncoder

# ─── Config ───────────────────────────────────────────────────────────────────
CF_DIR        = "counterfactuals"
RESULTS_DIR   = "results"
PROCESSED_DIR = os.path.join("data", "processed")
os.makedirs(RESULTS_DIR, exist_ok=True)

K        = 5
DATASETS = ["credit", "ecommerce", "iranian", "telco"]

DEFAULT_WEIGHTS = {
    "proximity":    0.25,
    "sparsity":     0.25,
    "plausibility": 0.25,
    "diversity":    0.25,
}


# ─── Helpers ──────────────────────────────────────────────────────────────────
def safe_float_array(arr):
    try:
        return np.array(arr, dtype=float)
    except Exception:
        return np.zeros(len(arr))


# ─── Metric 1: Proximity ──────────────────────────────────────────────────────
def compute_proximity(x, x_cf, feat_cols, cat_cols):
    m = len(feat_cols)
    h = sum(1 for c in cat_cols if c in feat_cols)
    cont_idx = [i for i, c in enumerate(feat_cols) if c not in cat_cols]
    cat_idx  = [i for i, c in enumerate(feat_cols) if c in cat_cols]

    x    = safe_float_array(x)
    x_cf = safe_float_array(x_cf)

    hamming      = sum(1 for i in cat_idx if x[i] != x_cf[i])
    cont_sq      = sum((x_cf[i] - x[i])**2 for i in cont_idx)
    cont_abs     = sum(abs(x_cf[i] - x[i]) for i in cont_idx)
    cont_max     = max((abs(x_cf[i] - x[i]) for i in cont_idx), default=0.0)
    cat_max      = max((1.0 if x[i] != x_cf[i] else 0.0 for i in cat_idx), default=0.0)

    w_cont = (m - h) / m if m > 0 else 0
    w_cat  = h / m if m > 0 else 0

    prox_l2   = np.sqrt(w_cont * cont_sq   + w_cat * hamming)
    prox_l1   =         w_cont * cont_abs  + w_cat * hamming
    prox_linf = max(w_cont * cont_max, w_cat * cat_max)

    vals    = [prox_l2, prox_l1, prox_linf]
    product = 1.0
    for v in vals:
        product *= (v + 1e-10)
    return float(product ** (1.0 / 3.0))


# ─── Metric 2: Sparsity ───────────────────────────────────────────────────────
def compute_sparsity(x, x_cf, feat_cols):
    x    = safe_float_array(x)
    x_cf = safe_float_array(x_cf)
    n       = len(feat_cols)
    changed = sum(1 for i in range(n) if abs(x_cf[i] - x[i]) > 1e-6)
    return changed / n if n > 0 else 0.0


# ─── Metric 3: Plausibility ───────────────────────────────────────────────────
def compute_plausibility(x_cf, kdtree):
    x_cf = safe_float_array(x_cf).reshape(1, -1)
    dist, _ = kdtree.query(x_cf, k=1)
    return float(dist[0][0])


# ─── Metric 4: Diversity ──────────────────────────────────────────────────────
def compute_diversity(cfs_group):
    cfs = [safe_float_array(cf) for cf in cfs_group]
    if len(cfs) < 2:
        return 0.0
    distances = []
    for i in range(len(cfs)):
        for j in range(i + 1, len(cfs)):
            distances.append(np.linalg.norm(cfs[i] - cfs[j]))
    return float(np.mean(distances)) if distances else 0.0


# ─── Normalize metrics ────────────────────────────────────────────────────────
def normalize_list(vals):
    mn, mx = min(vals), max(vals)
    if mx - mn < 1e-10:
        return [0.0] * len(vals)
    return [(v - mn) / (mx - mn) for v in vals]


# ─── Linear Score ─────────────────────────────────────────────────────────────
def linear_score(metrics_norm, weights):
    return sum(weights.get(m, 0.0) * v for m, v in metrics_norm.items())


# ─── Hierarchical Score ───────────────────────────────────────────────────────
def hierarchical_select(all_items, metrics_norm_list, weights, k):
    sorted_metrics = sorted(weights.items(), key=lambda x: x[1], reverse=True)
    selected = set()

    for metric, w in sorted_metrics:
        ki = max(1, int(k * w))
        sorted_idx = sorted(range(len(all_items)),
                            key=lambda i: metrics_norm_list[i][metric])
        for idx in sorted_idx:
            if len(selected) >= k:
                break
            selected.add(idx)

    selected = list(selected)
    # Fill up to k if needed
    if len(selected) < k:
        remaining = [i for i in range(len(all_items)) if i not in set(selected)]
        primary   = sorted_metrics[0][0]
        remaining.sort(key=lambda i: metrics_norm_list[i][primary])
        selected += remaining[:k - len(selected)]

    return selected[:k]


# ─── Process one dataset ──────────────────────────────────────────────────────
def run_kcem(dataset, weights, score_type):
    # Load CFs
    cf_path = os.path.join(CF_DIR, f"{dataset}_counterfactuals.pkl")
    with open(cf_path, "rb") as f:
        data = pickle.load(f)

    cf_data     = data["counterfactuals"]
    X_instances = data["instances"]
    meta        = data["meta"]
    feat_cols   = data["feature_names"]
    cat_cols    = meta.get("cat_cols", [])
    target      = meta["target"]

    # Build KDTree from test set for plausibility
    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, f"{dataset}_test.csv"))
    X_test  = test_df.drop(columns=[target])
    le = LabelEncoder()
    for col in X_test.columns:
        if X_test[col].dtype == "object":
            X_test[col] = le.fit_transform(X_test[col].astype(str))
    kdtree = KDTree(X_test.values.astype(float))

    methods  = list(cf_data.keys())
    all_rows = []

    for inst_idx in X_instances.index:
        x = safe_float_array(X_instances.loc[inst_idx].values)

        # Collect all CFs from all methods
        all_items = []
        for method in methods:
            for cf in cf_data[method].get(inst_idx, []):
                all_items.append({"cf": safe_float_array(cf), "method": method})

        if not all_items:
            continue

        # Raw metrics
        raw_metrics = []
        for item in all_items:
            cf = item["cf"]
            same_method = [i["cf"] for i in all_items if i["method"] == item["method"]]
            raw_metrics.append({
                "proximity":    compute_proximity(x, cf, feat_cols, cat_cols),
                "sparsity":     compute_sparsity(x, cf, feat_cols),
                "plausibility": compute_plausibility(cf, kdtree),
                "diversity":    compute_diversity(same_method),
            })

        # Normalize
        norm_prox  = normalize_list([m["proximity"]    for m in raw_metrics])
        norm_spars = normalize_list([m["sparsity"]     for m in raw_metrics])
        norm_plaus = normalize_list([m["plausibility"] for m in raw_metrics])
        raw_div    = [m["diversity"] for m in raw_metrics]
        div_mn, div_mx = min(raw_div), max(raw_div)
        if div_mx - div_mn > 1e-10:
            norm_div = [1.0 - (v - div_mn) / (div_mx - div_mn) for v in raw_div]
        else:
            norm_div = [0.0] * len(raw_div)

        metrics_norm = []
        for i in range(len(all_items)):
            metrics_norm.append({
                "proximity":    norm_prox[i],
                "sparsity":     norm_spars[i],
                "plausibility": norm_plaus[i],
                "diversity":    norm_div[i],
            })

        # Select top-k
        if score_type == "linear":
            scores     = [linear_score(mn, weights) for mn in metrics_norm]
            top_idx    = list(np.argsort(scores)[:K])
        else:
            top_idx    = hierarchical_select(all_items, metrics_norm, weights, K)

        # Build result rows
        for rank, idx in enumerate(top_idx, 1):
            item   = all_items[idx]
            rm     = raw_metrics[idx]
            score  = linear_score(metrics_norm[idx], weights)
            row = {
                "dataset":      dataset,
                "instance_idx": inst_idx,
                "rank":         rank,
                "method":       item["method"],
                "score":        round(score, 4),
                "proximity":    round(rm["proximity"],    4),
                "sparsity":     round(rm["sparsity"],     4),
                "plausibility": round(rm["plausibility"], 4),
                "diversity":    round(rm["diversity"],    4),
                "score_type":   score_type,
            }
            for fi, col in enumerate(feat_cols):
                row[f"orig_{col}"] = x[fi]
                row[f"cf_{col}"]   = item["cf"][fi]
            all_rows.append(row)

    return pd.DataFrame(all_rows)


# ─── Run all configurations ───────────────────────────────────────────────────
def run_all_configurations():
    configurations = {
        "equal": {"proximity": 0.25,   "sparsity": 0.25,   "plausibility": 0.25,   "diversity": 0.25},
        "prox":  {"proximity": 0.50,   "sparsity": 0.1667, "plausibility": 0.1667, "diversity": 0.1667},
        "spars": {"proximity": 0.1667, "sparsity": 0.50,   "plausibility": 0.1667, "diversity": 0.1667},
        "plaus": {"proximity": 0.1667, "sparsity": 0.1667, "plausibility": 0.50,   "diversity": 0.1667},
        "diver": {"proximity": 0.1667, "sparsity": 0.1667, "plausibility": 0.1667, "diversity": 0.50},
    }

    all_results = {}

    for dataset in DATASETS:
        print(f"\n{'='*55}")
        print(f"  Dataset: {dataset.upper()}")
        print(f"{'='*55}")

        dataset_results = {}

        for config_name, weights in configurations.items():
            for score_type in ["linear", "hierarchical"]:
                key = f"{config_name}_{score_type}"
                print(f"    {config_name:8s} | {score_type:14s}...", end=" ", flush=True)
                try:
                    df = run_kcem(dataset, weights, score_type)
                    dataset_results[key] = df
                    if not df.empty:
                        dist = df.groupby("method")["rank"].count().to_dict()
                        dist_str = " | ".join([f"{m}:{v}" for m, v in dist.items()])
                        print(f"✓  [{dist_str}]")
                    else:
                        print("empty result")
                except Exception as e:
                    print(f"ERROR: {e}")
                    traceback.print_exc()
                    dataset_results[key] = pd.DataFrame()

        all_results[dataset] = dataset_results

        # Save pkl
        pkl_path = os.path.join(RESULTS_DIR, f"{dataset}_kcem_results.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(dataset_results, f)
        print(f"  ✓ Saved: {pkl_path}")

        # Save CSV for equal-weight linear
        eq_df = dataset_results.get("equal_linear", pd.DataFrame())
        if not eq_df.empty:
            csv_path = os.path.join(RESULTS_DIR, f"{dataset}_kcem_equal_linear.csv")
            eq_df.to_csv(csv_path, index=False)
            print(f"  ✓ CSV:   {csv_path}")

    return all_results


# ─── Summary ──────────────────────────────────────────────────────────────────
def print_summary(all_results):
    print(f"\n{'='*55}")
    print("  k-CEM Summary — Equal Weights, Linear Score")
    print(f"{'='*55}")
    print(f"{'Dataset':<12} {'Metric':<14} {'Mean':>8} {'Std':>8}")
    print("-" * 55)
    for dataset in DATASETS:
        df = all_results.get(dataset, {}).get("equal_linear", pd.DataFrame())
        if df.empty:
            print(f"{dataset:<12} (no results)")
            continue
        for metric in ["proximity", "sparsity", "plausibility", "diversity"]:
            print(f"{dataset:<12} {metric:<14} {df[metric].mean():>8.4f} {df[metric].std():>8.4f}")
        print("-" * 55)
    print(f"\n✓ All results saved to results/")
    print(f"  Next step: Run 5_kl_divergence.py")


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Step 4: k-CEM Scoring")
    print("  Metrics: Proximity, Sparsity, Plausibility, Diversity")
    print("  Scores:  Linear + Hierarchical")
    print("=" * 55)
    all_results = run_all_configurations()
    print_summary(all_results)