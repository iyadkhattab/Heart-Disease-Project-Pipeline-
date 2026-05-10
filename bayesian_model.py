"""
bayesian_model.py
=================
Bayesian Logistic Regression for Heart Disease Risk Prediction
Using PyMC for probabilistic programming and NUTS sampling.

Mathematical formulation:
    w_i ~ Normal(0, 1)          # Prior on weights
    b   ~ Normal(0, 1)          # Prior on bias
    p   = sigmoid(X @ w + b)    # Likelihood link function
    y   ~ Bernoulli(p)          # Likelihood

Author: Portfolio Project – Bayesian Heart Disease Risk Predictor
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

# PyMC for Bayesian inference
try:
    import pymc as pm
    import arviz as az
    PYMC_AVAILABLE = True
except ImportError:
    PYMC_AVAILABLE = False
    print("[WARNING] PyMC / ArviZ not installed. Run: pip install pymc arviz")

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import os

OUTPUT_DIR = "results/"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Data helpers (lean version – reuses the same processed Cleveland data)
# ---------------------------------------------------------------------------

COLUMN_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]

FEATURE_DESCRIPTIONS = {
    'age':      'Age in years',
    'sex':      '1 = male, 0 = female',
    'cp':       'Chest pain type (1–4)',
    'trestbps': 'Resting blood pressure (mm Hg)',
    'chol':     'Serum cholesterol (mg/dl)',
    'fbs':      'Fasting blood sugar > 120 mg/dl (1=true)',
    'restecg':  'Resting ECG results (0–2)',
    'thalach':  'Maximum heart rate achieved',
    'exang':    'Exercise-induced angina (1=yes)',
    'oldpeak':  'ST depression induced by exercise',
    'slope':    'Slope of peak exercise ST segment',
    'ca':       'Number of major vessels coloured by fluoroscopy',
    'thal':     'Thalassemia type',
}


def load_and_prepare(data_path: str = "data/processed.cleveland.data"):
    """
    Load the Cleveland dataset, drop missing values, binarise the target,
    and return a train/test split with StandardScaler already applied.

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
    feature_names                      : list[str]
    scaler                             : fitted StandardScaler
    """
    df = pd.read_csv(data_path, names=COLUMN_NAMES, na_values="?")
    df.dropna(inplace=True)
    df = df.astype(float)

    # Binarise target: 0 = no disease, 1 = disease (values 1–4 → 1)
    df['target'] = (df['target'] > 0).astype(int)

    X = df.drop('target', axis=1).values
    y = df['target'].values
    feature_names = list(df.drop('target', axis=1).columns)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"[Data] {len(df)} samples | {X_train.shape[1]} features")
    print(f"[Data] Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"[Data] Disease prevalence (train): {y_train.mean():.1%}")
    return X_train, X_test, y_train, y_test, feature_names, scaler


# ---------------------------------------------------------------------------
# 2. Baseline Logistic Regression (from scratch + sklearn)
# ---------------------------------------------------------------------------

class BaselineLogisticRegression:
    """
    A clean NumPy-from-scratch logistic regression for pedagogical value,
    plus an sklearn version for benchmark metrics.
    """

    # ---- NumPy scratch implementation ----
    @staticmethod
    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    @staticmethod
    def train_numpy(X, y, lr=0.01, n_iter=1000):
        """Gradient descent logistic regression."""
        n_samples, n_features = X.shape
        w = np.zeros(n_features)
        b = 0.0
        losses = []

        for i in range(n_iter):
            z    = X @ w + b
            p    = BaselineLogisticRegression.sigmoid(z)
            # Binary cross-entropy loss
            loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
            losses.append(loss)

            dw = X.T @ (p - y) / n_samples
            db = np.mean(p - y)
            w -= lr * dw
            b -= lr * db

        return w, b, losses

    def run(self, X_train, X_test, y_train, y_test):
        print("\n[Baseline] Training NumPy logistic regression from scratch …")
        w, b, losses = self.train_numpy(X_train, y_train, lr=0.1, n_iter=2000)

        z_test   = X_test @ w + b
        p_test   = self.sigmoid(z_test)
        y_pred   = (p_test >= 0.5).astype(int)

        metrics_scratch = self._metrics(y_test, y_pred, p_test, label="NumPy Scratch LR")

        print("\n[Baseline] Training sklearn Logistic Regression for benchmark …")
        clf = LogisticRegression(max_iter=1000, random_state=42)
        clf.fit(X_train, y_train)
        y_pred_sk  = clf.predict(X_test)
        p_pred_sk  = clf.predict_proba(X_test)[:, 1]
        metrics_sk = self._metrics(y_test, y_pred_sk, p_pred_sk, label="sklearn LR")

        # Store for later comparison
        self.w_scratch   = w
        self.b_scratch   = b
        self.losses      = losses
        self.clf_sklearn = clf
        self.baseline_metrics = {**metrics_scratch, **metrics_sk}
        return self.baseline_metrics

    @staticmethod
    def _metrics(y_true, y_pred, y_prob, label):
        acc  = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score(y_true, y_pred, zero_division=0)
        f1   = f1_score(y_true, y_pred, zero_division=0)
        auc  = roc_auc_score(y_true, y_prob)
        print(f"  [{label}] Acc={acc:.3f}  Prec={prec:.3f}  Rec={rec:.3f}  "
              f"F1={f1:.3f}  AUC={auc:.3f}")
        return {label: dict(accuracy=acc, precision=prec, recall=rec, f1=f1, auc=auc)}


# ---------------------------------------------------------------------------
# 3. Bayesian Logistic Regression (PyMC + NUTS)
# ---------------------------------------------------------------------------

class BayesianLogisticRegression:
    """
    Full Bayesian logistic regression model using PyMC.

    Bayesian update:
        prior: p(w, b)
        likelihood: p(y | w, b, X)
        posterior: p(w, b | y, X)  ∝  p(y | w, b, X) · p(w, b)

    Priors chosen as weakly-informative Normal(0,1) — they shrink extreme
    weights while allowing the data to dominate if evidence is strong.
    """

    def __init__(self):
        self.model   = None
        self.trace   = None
        self.idata   = None

    def build_and_sample(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        draws:   int = 1000,
        tune:    int = 1000,
        chains:  int = 2,
        target_accept: float = 0.9,
    ):
        """
        Build PyMC model and run NUTS sampling.

        Parameters
        ----------
        draws         : posterior samples per chain
        tune          : warm-up / tuning steps (discarded)
        chains        : number of independent Markov chains
        target_accept : NUTS step-size adaptation target
        """
        if not PYMC_AVAILABLE:
            raise ImportError("Install PyMC: pip install pymc arviz")

        n_features = X_train.shape[1]
        print(f"\n[Bayesian] Building PyMC model ({n_features} features) …")
        print( "[Bayesian] Model structure:")
        print( "           w_i ~ Normal(0, 1)   [weakly informative prior on each weight]")
        print( "           b   ~ Normal(0, 1)   [weakly informative prior on bias]")
        print( "           p   = sigmoid(X @ w + b)  [logistic link]")
        print( "           y   ~ Bernoulli(p)   [binary likelihood]")

        with pm.Model() as self.model:
            # ---- Priors ----
            # Normal(0,1) is weakly informative: says we don't expect huge weights
            # but the data can override this if evidence is strong.
            w = pm.Normal("w", mu=0, sigma=1, shape=n_features)
            b = pm.Normal("b", mu=0, sigma=1)

            # ---- Likelihood link ----
            logit_p = X_train @ w + b          # linear combination
            p       = pm.Deterministic("p", pm.math.sigmoid(logit_p))

            # ---- Likelihood ----
            y_obs = pm.Bernoulli("y_obs", p=p, observed=y_train)

            # ---- Inference: NUTS (No-U-Turn Sampler) ----
            # NUTS is a gradient-based MCMC that auto-tunes step size.
            # It avoids random-walk behaviour of vanilla Metropolis-Hastings.
            print(f"\n[Bayesian] Running NUTS sampler: {chains} chains × {draws} draws "
                  f"(+ {tune} tuning steps) …")
            self.idata = pm.sample(
                draws          = draws,
                tune           = tune,
                chains         = chains,
                target_accept  = target_accept,
                progressbar    = True,
                return_inferencedata = True,
                random_seed    = 42,
            )

        print("[Bayesian] Sampling complete ✓")
        return self.idata

    # ---- Convergence diagnostics ----
    def convergence_summary(self):
        """Print R-hat and ESS for the weight parameters."""
        if self.idata is None:
            print("No trace available."); return
        summary = az.summary(self.idata, var_names=["w", "b"])
        print("\n[Bayesian] Convergence diagnostics (R-hat should be ≈ 1.0):")
        print(summary[["mean", "sd", "hdi_3%", "hdi_97%", "r_hat", "ess_bulk"]].to_string())
        return summary

    # ---- Prediction with uncertainty ----
    def predict_with_uncertainty(self, X_test: np.ndarray):
        """
        For each test sample, draw posterior predictive probabilities and
        compute the mean (point estimate), std, and 95% credible interval.

        Returns
        -------
        dict with keys:
            p_mean   : np.ndarray shape (n_test,)
            p_std    : np.ndarray shape (n_test,)
            p_lower  : np.ndarray shape (n_test,)
            p_upper  : np.ndarray shape (n_test,)
            y_pred   : np.ndarray shape (n_test,)   binary predictions
        """
        if self.idata is None:
            raise ValueError("Must run build_and_sample() first.")

        # Extract posterior samples for w and b
        # Shape: (chains * draws, n_features)
        w_samples = self.idata.posterior["w"].values.reshape(-1, X_test.shape[1])
        b_samples = self.idata.posterior["b"].values.reshape(-1)

        # Compute sigmoid(X @ w.T + b) → shape (n_samples, n_test)
        logits    = X_test @ w_samples.T + b_samples   # (n_test, n_posterior)
        p_samples = 1.0 / (1.0 + np.exp(-logits))      # (n_test, n_posterior)

        p_mean  = p_samples.mean(axis=1)
        p_std   = p_samples.std(axis=1)
        p_lower = np.percentile(p_samples, 2.5,  axis=1)
        p_upper = np.percentile(p_samples, 97.5, axis=1)
        y_pred  = (p_mean >= 0.5).astype(int)

        return dict(
            p_mean=p_mean, p_std=p_std,
            p_lower=p_lower, p_upper=p_upper,
            y_pred=y_pred, p_samples=p_samples
        )

    def evaluate(self, X_test, y_test, label="Bayesian LR"):
        preds = self.predict_with_uncertainty(X_test)
        acc   = accuracy_score(y_test, preds["y_pred"])
        prec  = precision_score(y_test, preds["y_pred"], zero_division=0)
        rec   = recall_score(y_test, preds["y_pred"], zero_division=0)
        f1    = f1_score(y_test, preds["y_pred"], zero_division=0)
        auc   = roc_auc_score(y_test, preds["p_mean"])
        print(f"  [{label}] Acc={acc:.3f}  Prec={prec:.3f}  Rec={rec:.3f}  "
              f"F1={f1:.3f}  AUC={auc:.3f}")
        return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, auc=auc), preds


# ---------------------------------------------------------------------------
# 4. Visualisation
# ---------------------------------------------------------------------------

class BayesianVisualizer:

    def __init__(self, output_dir=OUTPUT_DIR):
        self.out = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # 4a. Posterior distributions of weights
    def plot_posterior_weights(self, idata, feature_names, top_n=8):
        """Plot posterior distributions for the most uncertain weights."""
        if not PYMC_AVAILABLE:
            print("ArviZ not available – skipping posterior plot."); return

        print("\n[Viz] Plotting posterior weight distributions …")
        w_mean = idata.posterior["w"].mean(dim=["chain", "draw"]).values
        top_idx = np.argsort(np.abs(w_mean))[::-1][:top_n]
        selected_vars = [f"w[{i}]" for i in top_idx]

        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
        axes = axes.flatten()

        for ax_i, (var, feat_idx) in enumerate(zip(selected_vars, top_idx)):
            samples = idata.posterior["w"].values[:, :, feat_idx].flatten()
            ax = axes[ax_i]
            ax.hist(samples, bins=40, color="#4C72B0", edgecolor="white", alpha=0.85)
            ax.axvline(0, color="red",    lw=1.5, linestyle="--", label="prior mean")
            ax.axvline(samples.mean(), color="orange", lw=2, label=f"posterior μ={samples.mean():.2f}")
            ax.set_title(feature_names[feat_idx] if feat_idx < len(feature_names) else var,
                         fontsize=10)
            ax.legend(fontsize=7)
            ax.set_xlabel("Weight value")

        plt.suptitle("Posterior Distributions of Top Feature Weights", fontsize=13, fontweight="bold")
        plt.tight_layout()
        path = os.path.join(self.out, "posterior_weights.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Saved → {path}")

    # 4b. Uncertainty plot for test samples
    def plot_prediction_uncertainty(self, preds, y_test, n_show=40):
        """Show predicted probability + 95% CI for the first n_show test samples."""
        print("[Viz] Plotting prediction uncertainty …")

        idx = np.argsort(preds["p_mean"])[:n_show]
        p_mean  = preds["p_mean"][idx]
        p_lower = preds["p_lower"][idx]
        p_upper = preds["p_upper"][idx]
        y_true  = y_test[idx]
        x_pos   = np.arange(len(idx))

        fig, ax = plt.subplots(figsize=(14, 5))
        colors = ["#d62728" if y == 1 else "#2ca02c" for y in y_true]

        ax.scatter(x_pos, p_mean, c=colors, zorder=3, s=40, label="Predicted probability")
        ax.vlines(x_pos, p_lower, p_upper, color="grey", alpha=0.5, linewidth=1.5,
                  label="95% credible interval")
        ax.axhline(0.5, color="black", linestyle="--", lw=1.2, label="Decision threshold 0.5")
        ax.set_xlabel("Test sample (sorted by predicted probability)")
        ax.set_ylabel("P(Heart disease)")
        ax.set_title("Bayesian Predictions with 95% Uncertainty Intervals\n"
                     "(Red = true positive, Green = true negative)", fontsize=12)
        ax.legend(loc="upper left")
        plt.tight_layout()
        path = os.path.join(self.out, "prediction_uncertainty.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Saved → {path}")

    # 4c. ML vs Bayesian comparison
    def plot_model_comparison(self, baseline_metrics: dict, bayesian_metrics: dict):
        """Bar chart comparison of all models."""
        print("[Viz] Plotting model comparison …")

        # flatten baseline_metrics to list of (name, metrics_dict)
        rows = []
        for label, m in baseline_metrics.items():
            rows.append({"Model": label, **m})
        rows.append({"Model": "Bayesian LR", **bayesian_metrics})

        df = pd.DataFrame(rows).set_index("Model")
        metric_cols = ["accuracy", "precision", "recall", "f1", "auc"]
        df = df[metric_cols]

        fig, ax = plt.subplots(figsize=(12, 5))
        x     = np.arange(len(metric_cols))
        width = 0.8 / len(df)
        colors = ["#4C72B0", "#DD8452", "#55A868"]

        for i, (model_name, row) in enumerate(df.iterrows()):
            ax.bar(x + i * width, row.values, width, label=model_name, color=colors[i % len(colors)])

        ax.set_xticks(x + width * (len(df) - 1) / 2)
        ax.set_xticklabels([m.upper() for m in metric_cols])
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Score")
        ax.set_title("Classical ML vs Bayesian Logistic Regression", fontsize=13, fontweight="bold")
        ax.legend()
        plt.tight_layout()
        path = os.path.join(self.out, "model_comparison.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Saved → {path}")

    # 4d. Training loss (NumPy scratch model)
    def plot_training_loss(self, losses):
        print("[Viz] Plotting training loss curve …")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(losses, color="#4C72B0")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Binary cross-entropy loss")
        ax.set_title("NumPy Scratch Logistic Regression – Training Loss")
        plt.tight_layout()
        path = os.path.join(self.out, "training_loss.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Saved → {path}")

    # 4e. Uncertainty distribution histogram
    def plot_uncertainty_histogram(self, preds):
        print("[Viz] Plotting uncertainty (std) histogram …")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(preds["p_std"], bins=30, color="#9467bd", edgecolor="white")
        ax.set_xlabel("Posterior standard deviation (uncertainty)")
        ax.set_ylabel("Count")
        ax.set_title("Distribution of Prediction Uncertainty Across Test Set\n"
                     "(Higher std = model is less confident)")
        plt.tight_layout()
        path = os.path.join(self.out, "uncertainty_histogram.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Saved → {path}")


# ---------------------------------------------------------------------------
# 5. Single-patient predictor (CLI-friendly)
# ---------------------------------------------------------------------------

def explain_single_prediction(patient_features: np.ndarray,
                               bayes_model: BayesianLogisticRegression,
                               scaler: StandardScaler,
                               feature_names: list):
    """
    Given raw (unscaled) features for one patient, print a human-readable
    Bayesian risk report.
    """
    x_scaled = scaler.transform(patient_features.reshape(1, -1))
    preds     = bayes_model.predict_with_uncertainty(x_scaled)

    p    = preds["p_mean"][0]
    std  = preds["p_std"][0]
    low  = preds["p_lower"][0]
    high = preds["p_upper"][0]

    risk_label = "HIGH" if p >= 0.5 else "LOW"
    confidence = "high" if std < 0.10 else ("moderate" if std < 0.20 else "low")

    print("\n" + "="*55)
    print("  Bayesian Heart Disease Risk Report")
    print("="*55)
    for fname, fval in zip(feature_names, patient_features):
        print(f"  {fname:<12}: {fval}")
    print("-"*55)
    print(f"  Risk level        : {risk_label}")
    print(f"  P(heart disease)  : {p:.1%}")
    print(f"  95% credible int. : [{low:.1%}  –  {high:.1%}]")
    print(f"  Uncertainty (std) : {std:.3f}  →  {confidence} confidence")
    print("-"*55)
    print("  Interpretation:")
    if p >= 0.5:
        print(f"  The model estimates a {p:.0%} probability of heart disease.")
    else:
        print(f"  The model estimates only a {p:.0%} probability of heart disease.")
    print(f"  The 95% credible interval [{low:.0%}, {high:.0%}] represents the")
    print(f"  range of plausible probabilities given the posterior distribution.")
    print(f"  A narrow interval means the model is more certain; a wide one")
    print(f"  means the model has limited confidence for this patient profile.")
    print("="*55 + "\n")
