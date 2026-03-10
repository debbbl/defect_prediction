"""
explainability.py
=================
Explainable AI (XAI) analysis for the best-trained SECOM defect model
using SHAP and LIME.

Outputs:
    - SHAP summary plot (global feature importance + direction)
    - SHAP dependence plots for top 5 features
    - SHAP force plot (single Fail prediction, saved as HTML)
    - LIME tabular explanations for 3 sample Fail predictions
    - Feature importance comparison: native vs SHAP
"""

import os
import sys
import warnings
import logging

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import shap
from lime.lime_tabular import LimeTabularExplainer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
XAI_DIR = os.path.join(OUTPUTS_DIR, "xai")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


# ===================================================================
# Loaders
# ===================================================================

def load_model():
    """Load the best trained model."""
    path = os.path.join(MODELS_DIR, "best_model.pkl")
    data = joblib.load(path)
    logger.info(f"  Loaded model: {data['name']}")
    return data["model"], data["name"]


def load_test_data():
    """Load the saved test set and feature names."""
    path = os.path.join(MODELS_DIR, "test_data.pkl")
    data = joblib.load(path)
    logger.info(f"  Loaded test data: {data['X_test'].shape}")
    return data["X_test"], data["y_test"], data["feature_names"]


# ===================================================================
# SHAP Analysis
# ===================================================================

def run_shap_analysis(model, model_name, X_test, feature_names, save_dir):
    """Compute SHAP values and generate all SHAP plots."""
    logger.info("  Computing SHAP values ...")

    # Choose explainer based on model type
    is_tree = hasattr(model, "feature_importances_")
    if is_tree:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
    else:
        # For non-tree models, use KernelExplainer on a subsample
        background = shap.sample(X_test, min(100, X_test.shape[0]))
        explainer = shap.KernelExplainer(model.predict_proba, background)
        shap_values = explainer.shap_values(X_test[:100])
        X_test = X_test[:100]  # match dimensionality

    # For binary classification, take the Fail class (index 1) if list
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    else:
        shap_vals = shap_values

    logger.info(f"  SHAP values shape: {shap_vals.shape}")

    # --- 1. Summary Plot ---
    plt.figure(figsize=(12, 10))
    shap.summary_plot(
        shap_vals,
        X_test,
        feature_names=feature_names,
        max_display=25,
        show=False,
    )
    plt.title(f"SHAP Summary Plot — {model_name}", fontsize=14, pad=20)
    plt.tight_layout()
    path = os.path.join(save_dir, "shap_summary_plot.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved SHAP summary plot → {path}")

    # --- 2. SHAP Bar Plot (mean |SHAP|) ---
    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_vals,
        X_test,
        feature_names=feature_names,
        plot_type="bar",
        max_display=25,
        show=False,
    )
    plt.title(f"SHAP Feature Importance (Mean |SHAP|) — {model_name}", fontsize=14, pad=20)
    plt.tight_layout()
    path = os.path.join(save_dir, "shap_bar_plot.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved SHAP bar plot → {path}")

    # --- 3. Dependence Plots for Top 5 Features ---
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    top5_idx = np.argsort(mean_abs_shap)[::-1][:5]

    for rank, idx in enumerate(top5_idx):
        feat_name = feature_names[idx]
        plt.figure(figsize=(8, 6))
        shap.dependence_plot(
            idx,
            shap_vals,
            X_test,
            feature_names=feature_names,
            show=False,
        )
        plt.title(f"SHAP Dependence — {feat_name} (Rank #{rank+1})", fontsize=12)
        plt.tight_layout()
        path = os.path.join(save_dir, f"shap_dependence_{rank+1}_{feat_name}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()

    logger.info(f"  Saved SHAP dependence plots for top 5 features")

    # --- 4. Force Plot (single Fail prediction) ---
    try:
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fail_indices = np.where(y_pred_proba > 0.5)[0]
        if len(fail_indices) > 0:
            sample_idx = fail_indices[0]
            force_plot = shap.force_plot(
                explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value,
                shap_vals[sample_idx, :],
                X_test[sample_idx, :],
                feature_names=feature_names,
                matplotlib=True,
                show=False,
            )
            path = os.path.join(save_dir, "shap_force_plot_fail.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close()
            logger.info(f"  Saved SHAP force plot → {path}")
        else:
            logger.info("  No Fail predictions found for force plot")
    except Exception as e:
        logger.warning(f"  Force plot failed: {e}")

    return shap_vals


# ===================================================================
# LIME Analysis
# ===================================================================

def run_lime_analysis(model, X_test, y_test, feature_names, save_dir, n_samples=3):
    """Generate LIME explanations for sample Fail predictions."""
    logger.info(f"  Running LIME analysis for {n_samples} Fail predictions ...")

    explainer = LimeTabularExplainer(
        training_data=X_test,
        feature_names=feature_names,
        class_names=["Pass", "Fail"],
        mode="classification",
        random_state=42,
    )

    # Find Fail predictions
    y_pred = model.predict(X_test)
    fail_indices = np.where(y_pred == 1)[0]

    if len(fail_indices) == 0:
        logger.warning("  No Fail predictions found — skipping LIME analysis")
        return

    samples = fail_indices[:n_samples]

    for i, idx in enumerate(samples):
        explanation = explainer.explain_instance(
            X_test[idx],
            model.predict_proba,
            num_features=15,
            top_labels=1,
        )

        # Save as HTML
        html_path = os.path.join(save_dir, f"lime_explanation_fail_{i+1}.html")
        explanation.save_to_file(html_path)
        logger.info(f"  Saved LIME explanation #{i+1} → {html_path}")

        # Also save as figure
        fig = explanation.as_pyplot_figure(label=1)
        fig.set_size_inches(12, 7)
        plt.title(f"LIME Explanation — Fail Sample #{i+1} (Index {idx})", fontsize=13)
        plt.tight_layout()
        path = os.path.join(save_dir, f"lime_explanation_fail_{i+1}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()

    logger.info(f"  LIME analysis complete for {len(samples)} samples")


# ===================================================================
# Feature Importance Comparison (Native vs SHAP)
# ===================================================================

def plot_importance_comparison(
    model, shap_vals, feature_names, save_dir, top_n=20
):
    """Side-by-side comparison: model-native importance vs mean |SHAP|."""
    if not hasattr(model, "feature_importances_"):
        logger.info("  Model has no native feature_importances_ — skipping comparison")
        return

    native_imp = model.feature_importances_
    shap_imp = np.abs(shap_vals).mean(axis=0)

    # Normalize both to [0, 1]
    native_norm = native_imp / (native_imp.max() + 1e-10)
    shap_norm = shap_imp / (shap_imp.max() + 1e-10)

    # Top N by SHAP
    top_idx = np.argsort(shap_norm)[::-1][:top_n]
    names = [feature_names[i] for i in top_idx]

    fig, axes = plt.subplots(1, 2, figsize=(16, 9))

    # Native importance
    axes[0].barh(
        names[::-1],
        native_norm[top_idx][::-1],
        color=sns.color_palette("rocket", top_n),
    )
    axes[0].set_xlabel("Normalised Importance")
    axes[0].set_title("Model-Native Feature Importance")

    # SHAP importance
    axes[1].barh(
        names[::-1],
        shap_norm[top_idx][::-1],
        color=sns.color_palette("mako", top_n),
    )
    axes[1].set_xlabel("Mean |SHAP value|")
    axes[1].set_title("SHAP Feature Importance")

    plt.suptitle(
        f"Feature Importance Comparison (Top {top_n})", fontsize=15, y=1.02
    )
    plt.tight_layout()
    path = os.path.join(save_dir, "importance_comparison_native_vs_shap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved importance comparison → {path}")


# ===================================================================
# Main Pipeline
# ===================================================================

def run_explainability_pipeline():
    """Execute all XAI analyses."""
    os.makedirs(XAI_DIR, exist_ok=True)

    # Load model and test data
    model, model_name = load_model()
    X_test, y_test, feature_names = load_test_data()

    # Truncate feature names for readability in very wide datasets
    short_names = [
        n if len(n) <= 30 else n[:27] + "..." for n in feature_names
    ]

    # ---- SHAP ----
    logger.info("=" * 60)
    logger.info("SHAP ANALYSIS")
    logger.info("=" * 60)
    shap_vals = run_shap_analysis(model, model_name, X_test, short_names, XAI_DIR)

    # ---- LIME ----
    logger.info("=" * 60)
    logger.info("LIME ANALYSIS")
    logger.info("=" * 60)
    run_lime_analysis(model, X_test, y_test, short_names, XAI_DIR, n_samples=3)

    # ---- Comparison ----
    logger.info("=" * 60)
    logger.info("FEATURE IMPORTANCE COMPARISON")
    logger.info("=" * 60)
    plot_importance_comparison(model, shap_vals, short_names, XAI_DIR)

    print(f"\n{'='*60}")
    print(f"Explainability analysis complete.")
    print(f"  All outputs saved to: {XAI_DIR}")
    print(f"{'='*60}")


# ===================================================================
# Entry Point
# ===================================================================
if __name__ == "__main__":
    run_explainability_pipeline()
