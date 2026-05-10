"""
main.py
=======
End-to-end orchestrator for the Bayesian Heart Disease Risk Predictor.

Run:
    python main.py                    # full pipeline (Bayesian sampling included)
    python main.py --skip-bayesian    # skip MCMC (faster, for quick checks)
    python main.py --draws 500        # fewer samples (faster)

Author: Portfolio Project – Bayesian Heart Disease Risk Predictor
"""

import argparse
import os
import sys
import numpy as np

# ── local modules ──────────────────────────────────────────────────────────
from bayesian_model import (
    load_and_prepare,
    BaselineLogisticRegression,
    BayesianLogisticRegression,
    BayesianVisualizer,
    explain_single_prediction,
    FEATURE_DESCRIPTIONS,
)

OUTPUT_DIR = "results/"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("models/", exist_ok=True)


def print_header(title: str):
    bar = "=" * 60
    print(f"\n{bar}\n  {title}\n{bar}")


def main(args):

    # ──────────────────────────────────────────────────────────────
    # STEP 0 – Feature descriptions (educational)
    # ──────────────────────────────────────────────────────────────
    print_header("STEP 0: Dataset Feature Overview")
    print("  The Cleveland Heart Disease dataset contains 13 clinical features:")
    for feat, desc in FEATURE_DESCRIPTIONS.items():
        print(f"    {feat:<12} → {desc}")

    # ──────────────────────────────────────────────────────────────
    # STEP 1 – Load & preprocess data
    # ──────────────────────────────────────────────────────────────
    print_header("STEP 1: Data Preprocessing")
    X_train, X_test, y_train, y_test, feature_names, scaler = load_and_prepare(
        args.data_path
    )

    # ──────────────────────────────────────────────────────────────
    # STEP 2 – Baseline classical ML
    # ──────────────────────────────────────────────────────────────
    print_header("STEP 2: Classical Baseline – Logistic Regression")
    baseline = BaselineLogisticRegression()
    baseline_metrics = baseline.run(X_train, X_test, y_train, y_test)

    viz = BayesianVisualizer(OUTPUT_DIR)
    viz.plot_training_loss(baseline.losses)

    # ──────────────────────────────────────────────────────────────
    # STEP 3 – Bayesian model (PyMC + NUTS)
    # ──────────────────────────────────────────────────────────────
    print_header("STEP 3: Bayesian Logistic Regression (PyMC + NUTS)")
    print("""
  Bayesian refresher
  ------------------
  Prior       : what we believe about the weights before seeing data.
                  w_i ~ Normal(0, 1)  →  weights are probably small
  Likelihood  : how probable the observations are given the weights.
                  y   ~ Bernoulli(sigmoid(X·w + b))
  Posterior   : updated belief AFTER seeing data  (Bayes' theorem).
                  p(w|y,X)  ∝  p(y|w,X) · p(w)
  NUTS sampler: explores the posterior by following gradient information,
                far more efficient than vanilla Metropolis-Hastings.
  Each sample from NUTS is one plausible "world" where those weights
  could have generated the observed data – uncertainty is quantified
  by the spread across samples.
""")

    bayesian_lr   = BayesianLogisticRegression()
    bayesian_metrics = {}

    if not args.skip_bayesian:
        try:
            idata = bayesian_lr.build_and_sample(
                X_train,
                y_train,
                draws          = args.draws,
                tune           = args.tune,
                chains         = args.chains,
                target_accept  = 0.9,
            )

            # ── STEP 4 – Convergence diagnostics ──────────────────────
            print_header("STEP 4: Convergence Diagnostics")
            bayesian_lr.convergence_summary()
            print("""
  R-hat ≈ 1.00  → chains have converged (values < 1.01 are good)
  ESS (bulk)    → effective sample size; higher = better mixing
""")

            # ── STEP 5 – Predictions with uncertainty ─────────────────
            print_header("STEP 5: Predictions with Uncertainty Quantification")
            bayesian_metrics, preds = bayesian_lr.evaluate(
                X_test, y_test, label="Bayesian LR"
            )

            # Show top-5 most uncertain predictions
            uncertain_idx = np.argsort(preds["p_std"])[::-1][:5]
            print("\n  Top-5 most uncertain predictions (highest posterior std):")
            print(f"  {'#':<5} {'P(disease)':<14} {'95% CI':<22} {'Std':<10} {'True label'}")
            print("  " + "-"*65)
            for i, idx in enumerate(uncertain_idx):
                lo  = preds["p_lower"][idx]
                hi  = preds["p_upper"][idx]
                p   = preds["p_mean"][idx]
                std = preds["p_std"][idx]
                lbl = y_test[idx]
                print(f"  {i+1:<5} {p:<14.1%} [{lo:.1%} – {hi:.1%}]   {std:<10.3f} {lbl}")

            # ── STEP 6 – Visualisations ────────────────────────────────
            print_header("STEP 6: Visualisations")
            viz.plot_posterior_weights(idata, feature_names)
            viz.plot_prediction_uncertainty(preds, y_test)
            viz.plot_uncertainty_histogram(preds)
            viz.plot_model_comparison(baseline_metrics, bayesian_metrics)

            # ── STEP 7 – Single patient demo ──────────────────────────
            print_header("STEP 7: Single-Patient Bayesian Risk Report (Demo)")
            # Example: 55-year-old male with chest pain type 4, high BP, etc.
            demo_patient = np.array([
                55.0,  # age
                1.0,   # sex (male)
                4.0,   # cp (typical angina)
                140.0, # trestbps
                240.0, # chol
                0.0,   # fbs
                2.0,   # restecg
                140.0, # thalach
                1.0,   # exang
                2.5,   # oldpeak
                2.0,   # slope
                1.0,   # ca
                3.0,   # thal
            ])
            explain_single_prediction(
                demo_patient, bayesian_lr, scaler, feature_names
            )

        except ImportError as e:
            print(f"\n[ERROR] {e}")
            print("  Install with:  pip install pymc arviz")
            print("  Skipping Bayesian steps.\n")
    else:
        print("  [--skip-bayesian flag set] Skipping MCMC sampling.\n")
        viz.plot_model_comparison(baseline_metrics, {})

    # ──────────────────────────────────────────────────────────────
    # STEP 8 – Final summary
    # ──────────────────────────────────────────────────────────────
    print_header("STEP 8: Final Comparison Summary")
    print("""
  ┌─────────────────────────┬──────────────────────────────────────────┐
  │ Classical LR            │ Bayesian LR                              │
  ├─────────────────────────┼──────────────────────────────────────────┤
  │ Single point estimate   │ Full posterior distribution over weights │
  │ No uncertainty output   │ Per-prediction 95% credible interval     │
  │ Fast (seconds)          │ Slower (MCMC sampling, minutes)          │
  │ Easy to deploy          │ More complex to deploy                   │
  │ No prior knowledge      │ Can encode domain expertise in priors    │
  │ Overconfident on edges  │ Naturally hedges uncertainty             │
  └─────────────────────────┴──────────────────────────────────────────┘

  Key insight:
  Bayesian models don't just predict — they quantify HOW CONFIDENT
  they are. A patient with P=0.72 ± 0.03 is very different from one
  with P=0.72 ± 0.25. Classical ML cannot express this distinction.
""")
    print(f"  All plots saved to: {OUTPUT_DIR}")
    print("  Pipeline complete ✓\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Bayesian Heart Disease Risk Predictor"
    )
    parser.add_argument("--data-path", default="data/processed.cleveland.data",
                        help="Path to processed Cleveland data file")
    parser.add_argument("--skip-bayesian", action="store_true",
                        help="Skip MCMC sampling (run baseline only)")
    parser.add_argument("--draws",  type=int, default=1000,
                        help="NUTS posterior draws per chain (default 1000)")
    parser.add_argument("--tune",   type=int, default=1000,
                        help="NUTS tuning steps per chain (default 1000)")
    parser.add_argument("--chains", type=int, default=2,
                        help="Number of MCMC chains (default 2)")
    args = parser.parse_args()
    main(args)