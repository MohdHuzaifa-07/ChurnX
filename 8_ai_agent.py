"""
Step 8: Groq AI Agent for Third-Party Counterfactual Generation
k-CEM: Churn Counterfactual Explanation System
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from groq import Groq
from sklearn.preprocessing import LabelEncoder
from scipy.special import rel_entr

warnings.filterwarnings("ignore")
load_dotenv()

# ─── Config ───────────────────────────────────────────────────────────────────
PROCESSED_DIR = os.path.join("data", "processed")
CF_DIR        = "counterfactuals"
RESULTS_DIR   = "results"
MODELS_DIR    = "models"
SYNTH_DIR     = "synthetic"

# Groq deprecated llama-3.3-70b-versatile (announced 2026-06-17). Centralized
# here so future deprecations only require changing this one line (or the
# GROQ_MODEL env var) instead of hunting through the file.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

DATASETS = ["credit", "ecommerce", "iranian", "telco"]
DATASET_NAMES = {
    "credit":    "Credit Card Churn",
    "ecommerce": "E-Commerce Churn",
    "iranian":   "Iranian Telecom",
    "telco":     "Telco Churn",
}

# ─── Initialize Groq Client ───────────────────────────────────────────────────
def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file!")
    return Groq(api_key=api_key)


# ─── Helpers ──────────────────────────────────────────────────────────────────
def encode_df(df):
    le = LabelEncoder()
    df = df.copy()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = le.fit_transform(df[col].astype(str))
    return df


def load_model(dataset):
    with open(os.path.join(MODELS_DIR, f"{dataset}_lightgbm.pkl"), "rb") as f:
        obj = pickle.load(f)
    return obj["model"]


def load_meta(dataset):
    with open(os.path.join(PROCESSED_DIR, f"{dataset}_meta.json")) as f:
        return json.load(f)


def load_real_cfs(dataset):
    with open(os.path.join(CF_DIR, f"{dataset}_counterfactuals.pkl"), "rb") as f:
        return pickle.load(f)


def load_synthetic(dataset):
    path = os.path.join(SYNTH_DIR, f"{dataset}_synthetic.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


# ─── Step 1: Agent Analyzes Customer ─────────────────────────────────────────
def agent_analyze_customer(client, customer_profile, feat_cols, dataset_name):
    """
    Agent analyzes customer and identifies which features to change.
    Returns indices of features to modify (not names, to avoid mismatch).
    """
    profile_str = "\n".join([
        f"  Feature[{i}] {col}: {customer_profile[i]:.2f}"
        for i, col in enumerate(feat_cols)
    ])

    prompt = f"""You are an AI churn prevention agent for {dataset_name}.

Customer Profile (with feature indices):
{profile_str}

This customer is predicted to CHURN.

Identify the TOP 3 feature indices (numbers) that are most likely causing churn,
and whether each should increase or decrease to prevent churn.

Respond ONLY in this exact JSON format:
{{
    "churn_reasons": ["reason1", "reason2", "reason3"],
    "feature_changes": [
        {{"index": 0, "direction": "increase"}},
        {{"index": 1, "direction": "decrease"}},
        {{"index": 2, "direction": "increase"}}
    ],
    "overall_strategy": "One sentence retention strategy"
}}

Use only valid feature indices (0 to {len(feat_cols)-1}).
Respond with valid JSON only, nothing else."""

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=600,
        )
        content = response.choices[0].message.content.strip()
        # Extract JSON if wrapped in markdown fences
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()
        # Some models add stray text before/after the JSON object — isolate
        # the outermost {...} block before parsing.
        start = content.find("{")
        end   = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            content = content[start:end + 1]
        analysis = json.loads(content)
    except Exception as e:
        print(f"    Agent analysis fallback: {e}")
        # Fallback: use first 3 features
        analysis = {
            "churn_reasons": ["Feature pattern suggests high churn risk",
                              "Unusual feature values detected",
                              "Profile matches known churner pattern"],
            "feature_changes": [
                {"index": 0, "direction": "decrease"},
                {"index": 1, "direction": "increase"},
                {"index": 2, "direction": "increase"},
            ],
            "overall_strategy": "Adjust key features to match non-churning customer profile."
        }

    return analysis


# ─── Step 2: Agent Generates Counterfactuals ─────────────────────────────────
def agent_generate_cfs(model, customer_profile, feat_cols, cat_cols,
                        synth_df, analysis, n=5):
    """
    Generates CFs using agent's analysis — modifies specific feature indices.
    """
    rng = np.random.RandomState(42)
    x   = np.array(customer_profile, dtype=float)

    # Encode synthetic data for feature ranges
    synth_enc = encode_df(synth_df.copy())
    extra_cols = [c for c in synth_enc.columns if c not in feat_cols]
    X_synth = synth_enc.drop(columns=extra_cols) if extra_cols else synth_enc.copy()
    for col in feat_cols:
        if col not in X_synth.columns:
            X_synth[col] = 0
    X_synth = X_synth[feat_cols]

    # Build feature ranges from the synthetic data, but widen with the
    # customer's own value in case the synthetic sample is degenerate for
    # a column (e.g. every synthetic row happens to have Complain=1, which
    # would otherwise make min==max==1 and make "decrease" impossible).
    feature_ranges = {}
    for i, col in enumerate(feat_cols):
        vals = X_synth[col].tolist() + [x[i]]
        feature_ranges[col] = (float(min(vals)), float(max(vals)))

    # Detect binary-like features (only ever take values in {0,1} across the
    # synthetic sample + this customer). For these we force the guided
    # direction to the true opposite extreme (0 or 1) rather than scaling
    # within whatever range happened to be observed — a partial nudge on a
    # binary feature (e.g. Complain: 1 -> 0.7) never crosses the model's
    # decision threshold.
    binary_like = set()
    for col in feat_cols:
        uniq = set(round(float(v), 6) for v in X_synth[col].unique().tolist())
        if uniq.issubset({0.0, 1.0}):
            binary_like.add(col)

    # Extract agent-suggested feature indices and directions
    feature_changes = analysis.get("feature_changes", [])
    guided_indices  = []
    guided_dirs     = {}
    for fc in feature_changes:
        idx = fc.get("index", 0)
        if isinstance(idx, int) and 0 <= idx < len(feat_cols):
            guided_indices.append(idx)
            guided_dirs[idx] = fc.get("direction", "random")

    # If no valid indices, use random
    if not guided_indices:
        guided_indices = list(range(min(3, len(feat_cols))))
        guided_dirs    = {i: "decrease" for i in guided_indices}

    cfs      = []
    attempts = 0
    max_attempts = 8000  # raised from 3000 — gives the search more room to
                          # flip the prediction when the guided features alone
                          # aren't enough

    while len(cfs) < n and attempts < max_attempts:
        attempts += 1
        x_cf = x.copy()

        # 50% guided, 50% random (was 70/30) — wider exploration helps when
        # the agent-suggested features don't flip the prediction on their own
        if guided_indices and rng.random() < 0.5:
            n_change = rng.randint(1, min(4, len(guided_indices)+1))
            chosen   = list(rng.choice(guided_indices,
                                        min(n_change, len(guided_indices)),
                                        replace=False))
        else:
            n_change = rng.randint(1, max(2, len(feat_cols)//3))
            chosen   = list(rng.choice(len(feat_cols), n_change, replace=False))

        for fi in chosen:
            col      = feat_cols[fi]
            mn, mx   = feature_ranges.get(col, (0.0, 1.0))
            rng_size = mx - mn if mx > mn else 1.0

            if col in cat_cols:
                unique_vals = X_synth[col].unique()
                x_cf[fi]   = rng.choice(unique_vals)
            elif col in binary_like:
                # Force to the true opposite extreme — a partial nudge
                # never crosses the threshold for a binary feature.
                direction = guided_dirs.get(fi, "random")
                if direction == "increase":
                    x_cf[fi] = 1.0
                elif direction == "decrease":
                    x_cf[fi] = 0.0
                else:
                    x_cf[fi] = 1.0 if x_cf[fi] < 0.5 else 0.0
            else:
                direction = guided_dirs.get(fi, "random")
                if direction == "increase":
                    # Push toward the upper part of the observed range —
                    # a small delta (e.g. 0.05-0.35 of range) is too weak
                    # to cross a decision threshold on some features,
                    # since it never gets past the midpoint.
                    x_cf[fi] = float(mn + rng.uniform(0.6, 1.0) * rng_size)
                elif direction == "decrease":
                    x_cf[fi] = float(mn + rng.uniform(0.0, 0.4) * rng_size)
                else:
                    delta = rng.uniform(-0.3 * rng_size, 0.3 * rng_size)
                    x_cf[fi] = float(np.clip(x_cf[fi] + delta, mn, mx))

        # Check prediction flip
        x_df = pd.DataFrame([x_cf], columns=feat_cols)
        try:
            pred = model.predict(x_df)[0]
            if pred == 0:
                cont_idx = [i for i, c in enumerate(feat_cols) if c not in cat_cols]
                prox  = float(np.sqrt(sum((x_cf[i]-x[i])**2 for i in cont_idx)))
                spars = sum(1 for i in range(len(feat_cols))
                            if abs(x_cf[i]-x[i]) > 1e-6) / len(feat_cols)
                changes = {
                    feat_cols[i]: round(float(x_cf[i]-x[i]), 3)
                    for i in range(len(feat_cols))
                    if abs(x_cf[i]-x[i]) > 1e-6
                }
                cfs.append({
                    "cf":        x_cf.copy(),
                    "method":    "AI-Agent",
                    "score":     round(prox*0.5 + spars*0.5, 3),
                    "proximity": round(prox, 3),
                    "sparsity":  round(spars, 3),
                    "changes":   changes,
                })
        except Exception:
            pass

    cfs.sort(key=lambda c: c["score"])
    return cfs[:n]


# ─── Step 3: KL Divergence Comparison ────────────────────────────────────────
def compute_kl_divergence(real_cfs, agent_cfs, feat_cols):
    """Compare In-House vs Agent CFs using KL divergence."""
    if not real_cfs or not agent_cfs:
        return 999.0, {}

    real_arr  = np.array([c["cf"] for c in real_cfs],  dtype=float)
    agent_arr = np.array([c["cf"] for c in agent_cfs], dtype=float)

    feature_kl = {}
    total_kl   = 0.0
    n_valid    = 0

    for fi, col in enumerate(feat_cols):
        real_vals  = real_arr[:, fi]
        agent_vals = agent_arr[:, fi]
        n_bins     = max(5, int(np.ceil(np.log2(max(len(real_vals),2)) + 1)))
        all_vals   = np.concatenate([real_vals, agent_vals])
        bins       = np.linspace(all_vals.min(), all_vals.max()+1e-10, n_bins+1)

        p, _ = np.histogram(real_vals,  bins=bins)
        q, _ = np.histogram(agent_vals, bins=bins)
        p    = p.astype(float) + 1e-10
        q    = q.astype(float) + 1e-10
        p   /= p.sum()
        q   /= q.sum()

        kl = float(np.sum(rel_entr(q, p)))
        feature_kl[col] = round(kl, 4)
        total_kl += kl
        n_valid  += 1

    avg_kl = total_kl / n_valid if n_valid > 0 else 999.0
    return round(avg_kl, 4), feature_kl


# ─── Step 4: Final Decision ───────────────────────────────────────────────────
def make_final_decision(client, real_cfs, agent_cfs, kl_score,
                         feat_cols, analysis, dataset_name):
    """Make final retention decision based on both CF sets."""

    if kl_score < 0.3:
        confidence     = "HIGH"
        confidence_pct = 90
        kl_verdict     = "Both In-House and Third-Party agree strongly"
    elif kl_score < 0.7:
        confidence     = "MEDIUM"
        confidence_pct = 70
        kl_verdict     = "Both methods partially agree"
    else:
        confidence     = "LOW"
        confidence_pct = 40
        kl_verdict     = "Methods disagree — use In-House CFs only"

    # Get top changes
    if agent_cfs:
        top_changes = agent_cfs[0].get("changes", {})
        changes_str = "\n".join([
            f"  - {feat}: {'increase' if val>0 else 'decrease'} by {abs(val):.2f}"
            for feat, val in list(top_changes.items())[:3]
        ]) if top_changes else "  - No specific changes identified"
    else:
        changes_str = "  - No agent CFs generated"

    prompt = f"""You are a churn prevention expert for {dataset_name}.

Summary:
- Churn Reasons: {', '.join(analysis.get('churn_reasons', []))}
- Retention Strategy: {analysis.get('overall_strategy', '')}
- KL Divergence: {kl_score:.4f} ({confidence} confidence)
- Verdict: {kl_verdict}

Top Recommended Changes:
{changes_str}

Write a SHORT final recommendation (3-4 sentences) for the churn manager.
Be specific and actionable. Plain text only, no bullet points."""

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
            max_tokens=200,
        )
        recommendation = response.choices[0].message.content.strip()
    except Exception as e:
        recommendation = (f"Based on the analysis, implement the following strategy: "
                          f"{analysis.get('overall_strategy', 'Review customer profile')}. "
                          f"Confidence level: {confidence} ({confidence_pct}%).")

    return {
        "confidence":     confidence,
        "confidence_pct": confidence_pct,
        "kl_score":       kl_score,
        "kl_verdict":     kl_verdict,
        "recommendation": recommendation,
        "strategy":       analysis.get("overall_strategy", ""),
        "churn_reasons":  analysis.get("churn_reasons", []),
    }


# ─── Main Agent Function ──────────────────────────────────────────────────────
def run_agent(dataset, customer_idx=0):
    """Main function — called from UI."""
    print(f"\n{'='*55}")
    print(f"  AI Agent Running — {DATASET_NAMES[dataset]}")
    print(f"{'='*55}")

    client    = get_groq_client()
    model     = load_model(dataset)
    meta      = load_meta(dataset)
    feat_cols = meta["feature_cols"]
    cat_cols  = meta.get("cat_cols", [])
    synth_df  = load_synthetic(dataset)

    if synth_df is None:
        return {"error": "Synthetic data not found. Run 5_kl_divergence.py first."}

    real_cf_data = load_real_cfs(dataset)
    X_instances  = real_cf_data["instances"]
    cf_raw       = real_cf_data["counterfactuals"]

    inst_keys    = list(X_instances.index)
    customer_idx = min(customer_idx, len(inst_keys)-1)
    inst_idx     = inst_keys[customer_idx]
    customer     = X_instances.loc[inst_idx].values.astype(float)

    print(f"  Customer: CUST_{customer_idx+1:05d}")
    print(f"  Features: {len(feat_cols)}")

    # Step 1
    print(f"\n  [1/5] Agent analyzing customer profile...")
    analysis = agent_analyze_customer(client, customer, feat_cols,
                                       DATASET_NAMES[dataset])
    print(f"  Churn reasons: {analysis.get('churn_reasons', [])}")
    print(f"  Strategy: {analysis.get('overall_strategy', '')}")

    # Step 2
    print(f"\n  [2/5] Agent generating counterfactuals...")
    agent_cfs = agent_generate_cfs(model, customer, feat_cols, cat_cols,
                                    synth_df, analysis, n=5)
    print(f"  Generated: {len(agent_cfs)} counterfactuals")

    # Step 3
    print(f"\n  [3/5] Loading In-House CFs for comparison...")
    real_cfs = []
    for method in cf_raw:
        for cf in cf_raw[method].get(inst_idx, []):
            cf_arr   = np.array(cf, dtype=float)
            cont_idx = [i for i,c in enumerate(feat_cols) if c not in cat_cols]
            prox     = float(np.sqrt(sum((cf_arr[i]-customer[i])**2 for i in cont_idx)))
            spars    = sum(1 for i in range(len(feat_cols))
                           if abs(cf_arr[i]-customer[i])>1e-6) / len(feat_cols)
            real_cfs.append({
                "cf":        cf_arr,
                "method":    method,
                "score":     round(prox*0.5+spars*0.5, 3),
                "proximity": round(prox, 3),
                "sparsity":  round(spars, 3),
                "changes":   {
                    feat_cols[i]: round(float(cf_arr[i]-customer[i]), 3)
                    for i in range(len(feat_cols))
                    if abs(cf_arr[i]-customer[i]) > 1e-6
                }
            })
    real_cfs.sort(key=lambda x: x["score"])
    real_cfs = real_cfs[:5]
    print(f"  In-House CFs: {len(real_cfs)}")

    # Step 4
    print(f"\n  [4/5] Computing KL Divergence...")
    kl_score, feature_kl = compute_kl_divergence(real_cfs, agent_cfs, feat_cols)
    print(f"  KL Divergence: {kl_score:.4f}")

    # Step 5
    print(f"\n  [5/5] Making final decision...")
    decision = make_final_decision(client, real_cfs, agent_cfs, kl_score,
                                    feat_cols, analysis, DATASET_NAMES[dataset])
    print(f"  Confidence: {decision['confidence']} ({decision['confidence_pct']}%)")
    print(f"  Verdict: {decision['kl_verdict']}")

    return {
        "dataset":      dataset,
        "customer_idx": customer_idx,
        "customer":     customer,
        "feat_cols":    feat_cols,
        "cat_cols":     cat_cols,
        "analysis":     analysis,
        "real_cfs":     real_cfs,
        "agent_cfs":    agent_cfs,
        "kl_score":     kl_score,
        "feature_kl":   feature_kl,
        "decision":     decision,
    }


# ─── Test ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Step 8: Groq AI Agent Test")
    print("=" * 55)

    result = run_agent("credit", customer_idx=3)

    if "error" in result:
        print(f"\nError: {result['error']}")
    else:
        print(f"\n{'='*55}")
        print("  RESULTS SUMMARY")
        print(f"{'='*55}")
        print(f"  Dataset:  {DATASET_NAMES[result['dataset']]}")
        print(f"  Customer: CUST_{result['customer_idx']+1:05d}")
        print(f"\n  Churn Reasons:")
        for r in result["analysis"].get("churn_reasons", []):
            print(f"    - {r}")
        print(f"\n  In-House CFs: {len(result['real_cfs'])}")
        for i, cf in enumerate(result["real_cfs"][:3], 1):
            print(f"    {i}. [{cf['method']}] Score={cf['score']} Proximity={cf['proximity']}")
        print(f"\n  AI Agent CFs: {len(result['agent_cfs'])}")
        for i, cf in enumerate(result["agent_cfs"][:3], 1):
            print(f"    {i}. [AI-Agent] Score={cf['score']} Proximity={cf['proximity']}")
            if cf.get("changes"):
                for feat, val in list(cf["changes"].items())[:2]:
                    print(f"       {feat}: {'↑' if val>0 else '↓'} {abs(val):.2f}")
        print(f"\n  KL Divergence: {result['kl_score']:.4f}")
        print(f"  Confidence:    {result['decision']['confidence']} "
              f"({result['decision']['confidence_pct']}%)")
        print(f"  Verdict:       {result['decision']['kl_verdict']}")
        print(f"\n  Final Recommendation:")
        print(f"  {result['decision']['recommendation']}")
        print(f"\n✓ Agent complete! Next: integrate into UI")
