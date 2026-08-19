
ChurnX

Counterfactual Ensemble Method for Interpretable Churn Prediction

An ensemble-based explainability system for customer churn prediction. Instead of only predicting whether a customer will churn, the system generates counterfactual explanations — minimal, realistic changes to a customer's profile that would flip a churn prediction from Churn to Retain — and presents them through an interactive dashboard supporting in-house analysis, privacy-preserving third-party analysis, and an LLM-driven AI Retention Agent.


1. Overview

Churn prediction models are only useful to a retention team if they come with an actionable explanation. This system answers the question: "What would need to change for this customer to 
stay?"

Rather than depending on a single explanation-generation technique, the system combines four counterfactual generation methods into an ensemble and ranks their outputs using a customizable, multi-metric scoring function. It supports three modes of operation:

In-House Mode — full access to real customer data, with live, interactive control over explanation priorities.
Third-Party Mode — privacy-preserving analysis using synthetic data only, statistically aligned with real-data explanations so external analysts never need access to real customer records.
AI Agent Mode — an LLM-driven agent that independently analyzes a customer's profile, proposes its own guided counterfactuals, and cross-validates its recommendations against the ensemble.


2. Core Concepts

Counterfactual Explanation -	  
A modified version of a customer's profile that the model predicts as not churning, differing minimally from the original record.

Ensemble of Generators-
Four independent counterfactual generation methods run for every churning customer, producing a diverse candidate pool.

Multi-Metric Scoring-
Every candidate is scored on four properties: Proximity (closeness to the original), Sparsity (fewest features changed), Plausibility (closeness to a real non-churning customer), and Diversity (variety across the returned set).

Linear Selection Score-
A weighted sum of the four metrics — fully tunable by the user in real time.

Hierarchical Selection Score-
Allocates a guaranteed quota of top-ranked slots per metric before refining, ensuring no single metric dominates the selection.

KL-Divergence Minimization-
When operating on synthetic data, the scoring weights are optimized so the resulting counterfactual feature distributions stay statistically close to what the real-data ensemble would have produced.

SHAP Alignment-
Validates that the features being changed in the counterfactuals actually match what the underlying model considers important, using Kendall's Tau correlation.

AI Retention Agent-
An LLM independently identifies likely churn drivers and generates its own guided counterfactuals, which are compared to the ensemble via KL divergence to produce a confidence-rated recommendation.

3. System Architecture


                ┌─────────────────────┐
                │     Churn Data       │
                └──────────┬──────────┘
                           │
                 Data Preprocessing
                           │
                ┌──────────▼──────────┐
                │  Train / Test Split  │
                └──────────┬──────────┘
                           │
                  Model Training
             (LightGBM / XGBoost / RF / MLP)
                           │
                ┌──────────▼──────────┐
                │  Churn Prediction    │
                │  Model (LightGBM)    │
                └──────────┬──────────┘
                           │
           Counterfactual Generation
        (DiCE + Growing Spheres + CFRL + T-LACE)
                           │
                ┌──────────▼──────────┐
                │  Candidate CF Pool   │
                └──────────┬──────────┘
                           │
              k-CEM Ensemble Scoring
        (Proximity / Sparsity / Plausibility / Diversity)
                           │
              ┌────────────┴────────────┐
              │                         │
     Synthetic Data Generation          │
        + KL-Divergence Tuning          │
              │                         │
              ▼                         ▼
     Third-Party (Synthetic)     In-House (Real Data)
              │                         │
              └────────────┬────────────┘
                           │
              SHAP Alignment Evaluation
                           │
              AI Retention Agent (LLM)
                           │
              ┌────────────▼────────────┐
              │  Interactive Dashboard   │
              │  (In-House / Third-Party │
              │      / AI Agent modes)   │
              └──────────────────────────┘


4. Datasets

The system is validated across four churn prediction domains:
Dataset	                Domain	     Records	    Features	Churn Ratio
Credit Card Churn	     Banking	  10,000	     14	         ~0.20
E-Commerce Churn	     Retail	      5,630	         20	         ~0.20
Iranian Telecom Churn    Telecom	  3,150	         13	         ~0.18
Telco Customer Churn     Telecom	  7,043	         19	         ~0.27


5. Methodology

5.1 Churn Prediction Model

Four classifiers — LightGBM, XGBoost, Random Forest, and an MLP — are benchmarked using 5-fold cross-validated randomized grid search, optimizing ROC AUC and accounting for class imbalance. LightGBM is selected as the reference model based on consistently strong F1-score and Matthews Correlation Coefficient (MCC) performance across all four datasets.


5.2 Counterfactual Generation

For each churning customer, four generation methods independently produce candidate counterfactuals:
DiCE — genetic-algorithm-based perturbation balancing proximity and diversity.
Growing Spheres (GS) — iterative expanding-sphere search around the instance, ranked by L2 proximity.
CFRL — a reinforcement-learning-based generative approach.
T-LACE — constructs a transparent linear latent space and searches within it for a prediction-flipping direction.


5.3 Ensemble Scoring (k-CEM)

Each candidate is scored on four metrics:
Proximity — combined L1/L2/L∞ distance from the original instance.
Sparsity — fraction of features changed.
Plausibility — nearest-neighbor distance to a real record in the dataset, computed via a KD-Tree.
Diversity — average pairwise distance among the returned candidate set.

Two scoring strategies are supported: a linear score (weighted sum, fully tunable) and a hierarchical score (per-metric quota allocation with refinement), giving users flexibility in how explanations are prioritized.


5.4 Privacy-Preserving Mode

For outsourced/third-party analysis:
Synthetic data is generated and benchmarked for statistical fidelity against the real dataset.
The k-CEM scoring weights for the synthetic ensemble are optimized (via trust-region methods over multiple random initializations) to minimize the average KL divergence between synthetic and real counterfactual feature distributions.
This allows external analysts to work entirely with synthetic data while still receiving explanations that are statistically representative of the real customer base.


5.5 Explanation Quality Evaluation

Kendall's Tau correlation is computed between SHAP-based feature importance rankings and the frequency with which each feature is modified across the counterfactual ensemble, confirming that generated explanations target genuinely influential features rather than arbitrary ones.


5.6 AI Retention Agent

An LLM-driven agent extends the system with independent reasoning:
Analyzes a churning customer's profile and identifies the top churn-driving features in natural language.
Generates guided counterfactuals — pushing binary/near-binary features to their opposite extreme, and continuous features toward the far end of their observed range, until the model's prediction flips.
Compares its counterfactuals against the ensemble's using KL divergence across all feature distributions.
Recommends a natural-language retention strategy with a confidence rating (HIGH / MEDIUM / LOW) reflecting how closely its reasoning aligns with the validated ensemble.


6. System Modules

Data Preprocessing-
Cleans, encodes, and splits all datasets into train/test sets with metadata.

Model Training-
Trains and benchmarks LightGBM, XGBoost, Random Forest, and MLP; selects the best-performing model.

Counterfactual Generation-
Runs DiCE, Growing Spheres, CFRL, and T-LACE on churning test customers.

k-CEM Scoring-
Applies linear/hierarchical selection scoring to rank candidate counterfactuals.

Synthetic Data & KL Tuning-
Generates synthetic data and optimizes scoring weights to minimize KL divergence.

Evaluation-
Computes SHAP feature importance and Kendall's Tau alignment.

Interactive Dashboard-
Streamlit application with In-House, Third-Party, and AI Agent modes.

AI Retention Agent-
LLM-powered analysis, guided counterfactual generation, and recommendation engine.



7. Dashboard Features

Customer selection- with full profile view for any churning customer in the dataset.

Live churn probability- with visual confidence indicator.

Adjustable metric weights- (Proximity / Sparsity / Plausibility / Diversity) with real-time     re-ranking.

Top-K counterfactual table- showing exact feature-level changes, proximity, sparsity, and composite score per candidate.

Method distribution view- showing which generation technique contributes most to top-ranked explanations.

KL divergence panel- comparing real vs. synthetic (or ensemble vs. AI Agent) alignment.
SHAP alignment view with Kendall's Tau correlation charts.

AI Agent panel— on-demand LLM analysis, churn-reason cards, guided counterfactual table, and a natural-language retention recommendation.

Reports & export— downloadable CSV of generated counterfactual explanations.



8. Technology Stack
Layer	                        Technology
Language	                     Python
Machine Learning	             LightGBM, XGBoost, scikit-learn
Counterfactual Generation	     DiCE, Growing Spheres (custom), CFRL, T-LACE
Synthetic Data	                 CTGAN
Explainability	                 SHAP, Kendall's Tau
AI Agent	                     LLM API integration
Dashboard	                     Streamlit, Plotly


9. Installation & Setup
# 1. Navigate to the project directory
cd Counterfactual_Churn_Prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your LLM API key (required only for AI Agent mode)
echo GROQ_API_KEY=your_key_here > .env

# 4. Run the pipeline in order
python 1_data_preprocessing.py
python 2_model_training.py
python 3_counterfactual_generation.py
python 4_kcem_scoring.py
python 5_kl_divergence.py
python 6_evaluation.py

# 5. Launch the dashboard
streamlit run 7_ui_dashboard.py