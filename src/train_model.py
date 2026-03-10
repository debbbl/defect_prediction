"""
train_model.py
==============
Multi-model benchmarking, hyperparameter tuning, and best-model
selection for the SECOM semiconductor defect-prediction task.

Pipeline Steps:
    1. Run preprocessing pipeline (from data_preprocessing.py)
    2. Stratified 80/20 train-test split
    3. SMOTE oversampling on training set only
    4. Benchmark 5 classifiers with default params
    5. Hyperparameter tuning on top-2 models (RandomizedSearchCV)
    6. Select best model, save artifacts & visualizations
"""

import os
import sys
import warnings
import logging
import time

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV,
)
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE

# Add project root so sibling imports work
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_preprocessing import run_preprocessing_pipeline

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

RANDOM_STATE = 42
TEST_SIZE = 0.20
SMOTE_RANDOM_STATE = 42
CV_FOLDS = 5
N_ITER_SEARCH = 50   # RandomizedSearchCV iterations

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


# ===================================================================
# Model Definitions
# ===================================================================

def get_models() -> dict:
    """Return a dict of model_name → estimator with default params."""
    return {
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            solver="saga",
            penalty="l2",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            probability=True,
            random_state=RANDOM_STATE,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
    }


# ===================================================================
# Hyperparameter Search Spaces
# ===================================================================

PARAM_GRIDS = {
    "XGBoost": {
        "n_estimators": [100, 200, 300, 500, 700],
        "max_depth": [3, 4, 5, 6, 8, 10],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 1.0],
        "gamma": [0, 0.1, 0.3, 0.5, 1.0],
        "reg_alpha": [0, 0.01, 0.1, 1.0],
        "reg_lambda": [0.5, 1.0, 2.0, 5.0],
        "min_child_weight": [1, 3, 5, 7],
    },
    "Random Forest": {
        "n_estimators": [100, 200, 300, 500, 700],
        "max_depth": [5, 8, 10, 15, 20, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", "log2", 0.3, 0.5],
        "class_weight": ["balanced", "balanced_subsample", None],
    },
    "Logistic Regression": {
        "C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        "penalty": ["l1", "l2"],
        "solver": ["saga"],
        "class_weight": ["balanced", None],
    },
    "SVM (RBF)": {
        "C": [0.1, 1.0, 10.0, 100.0],
        "gamma": ["scale", "auto", 0.01, 0.001],
        "class_weight": ["balanced", None],
    },
    "LightGBM": {
        "n_estimators": [100, 200, 300, 500, 700],
        "max_depth": [3, 5, 7, 10, -1],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "num_leaves": [15, 31, 50, 80, 127],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 1.0],
        "reg_alpha": [0, 0.01, 0.1, 1.0],
        "reg_lambda": [0, 0.01, 0.1, 1.0],
        "min_child_samples": [5, 10, 20, 50],
    },
}


# ===================================================================
# Helper Functions
# ===================================================================

def benchmark_models(
    models: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """
    Train each model and compute evaluation metrics on the test set.
    Returns a DataFrame sorted by ROC-AUC descending.
    """
    results = []
    trained_models = {}

    for name, model in models.items():
        logger.info(f"  Training {name} ...")
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        y_pred = model.predict(X_test)
        y_proba = (
            model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba")
            else model.decision_function(X_test)
        )

        roc = roc_auc_score(y_test, y_proba)
        f1 = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred)

        results.append({
            "Model": name,
            "ROC-AUC": roc,
            "F1": f1,
            "Precision": prec,
            "Recall": rec,
            "Train Time (s)": round(train_time, 2),
        })
        trained_models[name] = model
        logger.info(
            f"    {name}  ROC-AUC={roc:.4f}  F1={f1:.4f}  "
            f"Precision={prec:.4f}  Recall={rec:.4f}  ({train_time:.1f}s)"
        )

    df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    return df, trained_models


def tune_model(
    name: str,
    base_model,
    param_grid: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int = CV_FOLDS,
    n_iter: int = N_ITER_SEARCH,
) -> tuple:
    """
    Run RandomizedSearchCV for a single model.
    Returns (best_estimator, best_params, best_score).
    """
    logger.info(f"  Tuning {name} with RandomizedSearchCV ({n_iter} iters, {cv_folds}-fold CV) ...")
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_grid,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=skf,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)

    logger.info(f"    Best CV ROC-AUC: {search.best_score_:.4f}")
    logger.info(f"    Best params: {search.best_params_}")
    return search.best_estimator_, search.best_params_, search.best_score_


# ===================================================================
# Visualisation Helpers
# ===================================================================

def plot_benchmark_comparison(benchmark_df: pd.DataFrame, save_dir: str):
    """Bar chart comparing models on ROC-AUC and F1."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, metric in zip(axes, ["ROC-AUC", "F1"]):
        bars = ax.barh(
            benchmark_df["Model"],
            benchmark_df[metric],
            color=sns.color_palette("viridis", len(benchmark_df)),
            edgecolor="black",
        )
        ax.set_xlabel(metric)
        ax.set_title(f"Model Comparison — {metric}")
        ax.set_xlim(0, 1)
        for bar, val in zip(bars, benchmark_df[metric]):
            ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=10)

    plt.tight_layout()
    path = os.path.join(save_dir, "benchmark_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved benchmark chart → {path}")


def plot_roc_curve(y_test, y_proba, model_name: str, save_dir: str):
    """Plot and save the ROC curve for the best model."""
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve — {model_name}")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, "roc_curve_best_model.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved ROC curve → {path}")


def plot_confusion_matrix(y_test, y_pred, model_name: str, save_dir: str):
    """Plot and save the confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Pass", "Fail"])
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    path = os.path.join(save_dir, "confusion_matrix_best_model.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved confusion matrix → {path}")


def plot_feature_importance(model, feature_names: list, save_dir: str, top_n: int = 25):
    """Plot native feature importance from the best model (tree-based)."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]

        plt.figure(figsize=(10, 8))
        plt.barh(
            [feature_names[i] for i in indices][::-1],
            importances[indices][::-1],
            color=sns.color_palette("magma", top_n),
        )
        plt.xlabel("Feature Importance")
        plt.title(f"Top {top_n} Feature Importances (Best Model)")
        plt.tight_layout()
        path = os.path.join(save_dir, "feature_importance.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"  Saved feature importance → {path}")
    else:
        logger.info("  Model does not provide feature_importances_ — skipping plot.")


# ===================================================================
# Main Pipeline
# ===================================================================

def run_training_pipeline():
    """Execute the full training, benchmarking, and selection pipeline."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # ---- 1. Preprocessing ----
    logger.info("=" * 60)
    logger.info("STEP 1: Data Preprocessing & Feature Engineering")
    logger.info("=" * 60)
    X, y, artifacts = run_preprocessing_pipeline()
    feature_names = artifacts["all_feature_names"]

    # ---- 2. Train / Test Split ----
    logger.info("=" * 60)
    logger.info("STEP 2: Stratified Train/Test Split")
    logger.info("=" * 60)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    logger.info(f"  Train: {X_train.shape}  Test: {X_test.shape}")
    logger.info(f"  Train fail rate: {y_train.mean():.2%}  Test fail rate: {y_test.mean():.2%}")

    # ---- 3. SMOTE on Training Set ----
    logger.info("=" * 60)
    logger.info("STEP 3: SMOTE Oversampling (training set only)")
    logger.info("=" * 60)
    smote = SMOTE(random_state=SMOTE_RANDOM_STATE)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    logger.info(
        f"  Before SMOTE: {X_train.shape[0]} samples  "
        f"(Fail={int(y_train.sum())})"
    )
    logger.info(
        f"  After  SMOTE: {X_train_sm.shape[0]} samples  "
        f"(Fail={int(y_train_sm.sum())})"
    )

    # ---- 4. Benchmark Models ----
    logger.info("=" * 60)
    logger.info("STEP 4: Model Benchmarking (default hyperparameters)")
    logger.info("=" * 60)
    models = get_models()
    benchmark_df, trained_models = benchmark_models(
        models, X_train_sm, y_train_sm, X_test, y_test
    )

    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS (sorted by ROC-AUC)")
    print("=" * 70)
    print(benchmark_df.to_string(index=False))
    print("=" * 70 + "\n")

    # Save benchmark results
    benchmark_df.to_csv(
        os.path.join(OUTPUTS_DIR, "benchmark_results.csv"), index=False
    )
    plot_benchmark_comparison(benchmark_df, OUTPUTS_DIR)

    # ---- 5. Hyperparameter Tuning (top 2 models) ----
    logger.info("=" * 60)
    logger.info("STEP 5: Hyperparameter Tuning (Top 2 Models)")
    logger.info("=" * 60)
    top_2 = benchmark_df.head(2)["Model"].tolist()
    tuned_results = {}

    for name in top_2:
        if name in PARAM_GRIDS:
            base = get_models()[name]
            best_est, best_params, best_cv_score = tune_model(
                name, base, PARAM_GRIDS[name], X_train_sm, y_train_sm
            )
            # Evaluate tuned model on test set
            y_pred = best_est.predict(X_test)
            y_proba = (
                best_est.predict_proba(X_test)[:, 1]
                if hasattr(best_est, "predict_proba")
                else best_est.decision_function(X_test)
            )
            roc = roc_auc_score(y_test, y_proba)
            f1 = f1_score(y_test, y_pred)

            tuned_results[name] = {
                "estimator": best_est,
                "params": best_params,
                "cv_roc_auc": best_cv_score,
                "test_roc_auc": roc,
                "test_f1": f1,
                "y_pred": y_pred,
                "y_proba": y_proba,
            }
            logger.info(
                f"  {name} (tuned)  Test ROC-AUC={roc:.4f}  Test F1={f1:.4f}"
            )

    # ---- 6. Select Best Model ----
    logger.info("=" * 60)
    logger.info("STEP 6: Best Model Selection")
    logger.info("=" * 60)

    if tuned_results:
        best_name = max(tuned_results, key=lambda k: tuned_results[k]["test_roc_auc"])
        best_info = tuned_results[best_name]
        best_model = best_info["estimator"]
        y_pred_best = best_info["y_pred"]
        y_proba_best = best_info["y_proba"]
    else:
        # Fallback: use best from default benchmark
        best_name = benchmark_df.iloc[0]["Model"]
        best_model = trained_models[best_name]
        y_pred_best = best_model.predict(X_test)
        y_proba_best = (
            best_model.predict_proba(X_test)[:, 1]
            if hasattr(best_model, "predict_proba")
            else best_model.decision_function(X_test)
        )

    logger.info(f"  ★ Best Model: {best_name}")
    roc_best = roc_auc_score(y_test, y_proba_best)
    f1_best = f1_score(y_test, y_pred_best)
    logger.info(f"    ROC-AUC : {roc_best:.4f}")
    logger.info(f"    F1-score: {f1_best:.4f}")

    print("\n" + "=" * 70)
    print(f"BEST MODEL: {best_name}")
    print("=" * 70)
    print(classification_report(y_test, y_pred_best, target_names=["Pass", "Fail"]))
    print("=" * 70)

    if tuned_results and best_name in tuned_results:
        print(f"\nBest Hyperparameters:\n{tuned_results[best_name]['params']}\n")

    # ---- 7. Save Model & Plots ----
    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    joblib.dump({"model": best_model, "name": best_name}, model_path)
    logger.info(f"  Saved best model → {model_path}")

    # Save tuning summary
    if tuned_results:
        tuning_summary = []
        for name, info in tuned_results.items():
            tuning_summary.append({
                "Model": name,
                "CV ROC-AUC": info["cv_roc_auc"],
                "Test ROC-AUC": info["test_roc_auc"],
                "Test F1": info["test_f1"],
                "Best Params": str(info["params"]),
            })
        pd.DataFrame(tuning_summary).to_csv(
            os.path.join(OUTPUTS_DIR, "tuning_results.csv"), index=False
        )

    # Plots
    plot_roc_curve(y_test, y_proba_best, best_name, OUTPUTS_DIR)
    plot_confusion_matrix(y_test, y_pred_best, best_name, OUTPUTS_DIR)
    plot_feature_importance(best_model, feature_names, OUTPUTS_DIR)

    # Save test set for explainability module
    joblib.dump(
        {"X_test": X_test, "y_test": y_test, "feature_names": feature_names},
        os.path.join(MODELS_DIR, "test_data.pkl"),
    )
    logger.info("  Saved test data → models/test_data.pkl")

    return best_model, best_name


# ===================================================================
# Entry Point
# ===================================================================
if __name__ == "__main__":
    best_model, best_name = run_training_pipeline()
    print(f"\n✓ Training pipeline complete. Best model: {best_name}")
