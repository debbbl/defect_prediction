"""
data_preprocessing.py
=====================
End-to-end data preprocessing and feature engineering pipeline for the
UCI SECOM semiconductor manufacturing dataset.

Pipeline Steps:
    1. Load CSV, drop Time column, remap target {-1,1} → {0,1}
    2. Drop columns with >50% NaN, median-impute remainder
    3. Remove near-zero-variance features (VarianceThreshold)
    4. Feature Engineering:
       - Row-wise statistical features (mean, std, min, max, skew)
       - Top correlated sensor interaction features
       - PCA components (retain 95% variance)
    5. StandardScaler normalization
    6. Save fitted pipeline → models/preprocessor.pkl
"""

import os
import sys
import warnings
import logging

import numpy as np
import pandas as pd
import joblib
from scipy import stats as sp_stats

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_DIR, "data", "uci-secom.csv", "uci-secom.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

NAN_THRESHOLD = 0.50          # Drop columns with >50% NaN
VARIANCE_THRESHOLD = 0.01     # Near-zero-variance cutoff
PCA_VARIANCE_RATIO = 0.95     # Retain 95% variance for PCA features
TOP_CORR_FEATURES = 10        # Number of top-correlated feature pairs for interactions

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore")


# ===================================================================
# Helper Functions
# ===================================================================

def load_data(path: str) -> pd.DataFrame:
    """Load the SECOM CSV file."""
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path)
    logger.info(f"  Raw shape: {df.shape}")
    return df


def clean_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate features/target.
    Remap Pass/Fail from {-1, 1} → {0, 1} where 1 = Fail.
    Drop the Time column.
    """
    # Target
    target_col = "Pass/Fail"
    y = df[target_col].copy()
    y = y.map({-1: 0, 1: 1})  # 0=Pass, 1=Fail

    # Features — drop Time and target
    drop_cols = [target_col]
    if "Time" in df.columns:
        drop_cols.append("Time")
    X = df.drop(columns=drop_cols)

    logger.info(f"  Target distribution:\n{y.value_counts().to_string()}")
    logger.info(f"  Fail rate: {y.mean():.2%}")
    return X, y


def drop_high_nan_columns(X: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, list]:
    """Drop columns where the fraction of NaN exceeds *threshold*."""
    nan_frac = X.isna().mean()
    cols_to_drop = nan_frac[nan_frac > threshold].index.tolist()
    X_clean = X.drop(columns=cols_to_drop)
    logger.info(
        f"  Dropped {len(cols_to_drop)} columns with >{threshold:.0%} NaN  "
        f"→ {X_clean.shape[1]} columns remaining"
    )
    return X_clean, cols_to_drop


def impute_missing(X: pd.DataFrame) -> tuple[np.ndarray, SimpleImputer]:
    """Median-impute remaining NaN values."""
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)
    logger.info(
        f"  Imputed remaining NaNs (median strategy)  "
        f"→ NaN count after: {np.isnan(X_imputed).sum()}"
    )
    return X_imputed, imputer


def remove_low_variance(
    X: np.ndarray, feature_names: list, threshold: float
) -> tuple[np.ndarray, VarianceThreshold, list]:
    """Remove near-zero-variance features."""
    selector = VarianceThreshold(threshold=threshold)
    X_var = selector.fit_transform(X)
    kept_mask = selector.get_support()
    kept_names = [f for f, m in zip(feature_names, kept_mask) if m]
    logger.info(
        f"  VarianceThreshold({threshold})  "
        f"→ {X_var.shape[1]} features kept (dropped {X.shape[1] - X_var.shape[1]})"
    )
    return X_var, selector, kept_names


def engineer_row_statistics(X: np.ndarray) -> np.ndarray:
    """
    Compute row-wise statistical features across all sensor columns.
    Returns an (n_samples, 5) array: [mean, std, min, max, skew].
    """
    row_mean = np.nanmean(X, axis=1, keepdims=True)
    row_std = np.nanstd(X, axis=1, keepdims=True)
    row_min = np.nanmin(X, axis=1, keepdims=True)
    row_max = np.nanmax(X, axis=1, keepdims=True)
    row_skew = sp_stats.skew(X, axis=1, nan_policy="omit").reshape(-1, 1)
    row_feats = np.hstack([row_mean, row_std, row_min, row_max, row_skew])
    logger.info(f"  Engineered 5 row-wise statistical features")
    return row_feats


def engineer_interaction_features(
    X: np.ndarray, feature_names: list, y: pd.Series, top_n: int
) -> tuple[np.ndarray, list]:
    """
    Create interaction features from the sensor pairs most correlated
    with the target variable.

    For each of the *top_n* features (by absolute correlation with y):
        - pairwise product with the next most correlated feature
        - pairwise ratio   (guarded against division by zero)
    """
    # Compute absolute correlation of each feature with target
    corrs = np.array([
        abs(np.corrcoef(X[:, i], y)[0, 1]) if np.std(X[:, i]) > 0 else 0
        for i in range(X.shape[1])
    ])
    top_idx = np.argsort(corrs)[::-1][:top_n]

    interaction_cols = []
    interaction_names = []
    for i in range(len(top_idx)):
        for j in range(i + 1, min(i + 3, len(top_idx))):  # pairs within neighbours
            a, b = top_idx[i], top_idx[j]
            # Product
            interaction_cols.append((X[:, a] * X[:, b]).reshape(-1, 1))
            interaction_names.append(f"{feature_names[a]}_x_{feature_names[b]}")
            # Ratio
            denom = X[:, b].copy()
            denom[denom == 0] = 1e-8
            interaction_cols.append((X[:, a] / denom).reshape(-1, 1))
            interaction_names.append(f"{feature_names[a]}_div_{feature_names[b]}")

    if interaction_cols:
        interactions = np.hstack(interaction_cols)
    else:
        interactions = np.empty((X.shape[0], 0))

    logger.info(f"  Engineered {interactions.shape[1]} interaction features")
    return interactions, interaction_names


def compute_pca_features(
    X: np.ndarray, variance_ratio: float
) -> tuple[np.ndarray, PCA]:
    """
    Fit PCA to retain *variance_ratio* of total variance and return
    the transformed components as supplemental features.
    """
    pca = PCA(n_components=variance_ratio, svd_solver="full")
    X_pca = pca.fit_transform(X)
    logger.info(
        f"  PCA ({variance_ratio:.0%} variance)  "
        f"→ {X_pca.shape[1]} components"
    )
    return X_pca, pca


def scale_features(X: np.ndarray) -> tuple[np.ndarray, StandardScaler]:
    """Apply StandardScaler."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    logger.info(f"  StandardScaler applied  → final shape {X_scaled.shape}")
    return X_scaled, scaler


# ===================================================================
# Main Pipeline
# ===================================================================

def run_preprocessing_pipeline() -> tuple[np.ndarray, pd.Series, dict]:
    """
    Execute the full preprocessing + feature engineering pipeline.

    Returns
    -------
    X_final : np.ndarray   — processed feature matrix
    y       : pd.Series    — binary target (0=Pass, 1=Fail)
    artifacts : dict        — all fitted transformers for reuse
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # 1. Load & split target
    df = load_data(DATA_PATH)
    X, y = clean_target(df)
    original_columns = X.columns.tolist()

    # 2. Drop high-NaN columns
    X, dropped_cols = drop_high_nan_columns(X, NAN_THRESHOLD)
    remaining_columns = X.columns.tolist()

    # 3. Impute
    X_np, imputer = impute_missing(X)

    # 4. Variance filter
    X_np, var_selector, kept_names = remove_low_variance(
        X_np, remaining_columns, VARIANCE_THRESHOLD
    )

    # 5. Feature engineering — row statistics
    row_stats = engineer_row_statistics(X_np)
    row_stat_names = [
        "row_mean", "row_std", "row_min", "row_max", "row_skew"
    ]

    # 6. Feature engineering — interaction features
    interactions, interaction_names = engineer_interaction_features(
        X_np, kept_names, y, TOP_CORR_FEATURES
    )

    # 7. PCA features (on cleaned sensor data only)
    # Scale before PCA
    pre_pca_scaler = StandardScaler()
    X_for_pca = pre_pca_scaler.fit_transform(X_np)
    X_pca, pca = compute_pca_features(X_for_pca, PCA_VARIANCE_RATIO)
    pca_names = [f"pca_{i}" for i in range(X_pca.shape[1])]

    # 8. Combine all features
    X_combined = np.hstack([X_np, row_stats, interactions, X_pca])
    all_feature_names = kept_names + row_stat_names + interaction_names + pca_names
    logger.info(
        f"  Combined feature matrix: {X_combined.shape}  "
        f"({len(kept_names)} sensor + {len(row_stat_names)} row-stats + "
        f"{len(interaction_names)} interactions + {len(pca_names)} PCA)"
    )

    # 9. Final scaling
    X_final, final_scaler = scale_features(X_combined)

    # 10. Pack artifacts
    artifacts = {
        "dropped_nan_cols": dropped_cols,
        "imputer": imputer,
        "var_selector": var_selector,
        "kept_feature_names": kept_names,
        "pre_pca_scaler": pre_pca_scaler,
        "pca": pca,
        "final_scaler": final_scaler,
        "all_feature_names": all_feature_names,
        "row_stat_names": row_stat_names,
        "interaction_names": interaction_names,
        "pca_names": pca_names,
        "original_columns": original_columns,
        "remaining_columns": remaining_columns,
    }

    # 11. Save
    save_path = os.path.join(MODELS_DIR, "preprocessor.pkl")
    joblib.dump(artifacts, save_path)
    logger.info(f"  Preprocessing pipeline saved → {save_path}")

    return X_final, y, artifacts


# ===================================================================
# Entry Point
# ===================================================================
if __name__ == "__main__":
    X, y, artifacts = run_preprocessing_pipeline()
    print(f"\n{'='*60}")
    print(f"Preprocessing complete.")
    print(f"  Final feature matrix : {X.shape}")
    print(f"  Target distribution  : Pass={int((y==0).sum())}, Fail={int((y==1).sum())}")
    print(f"  Feature groups       :")
    print(f"    Sensor features    : {len(artifacts['kept_feature_names'])}")
    print(f"    Row-wise stats     : {len(artifacts['row_stat_names'])}")
    print(f"    Interaction feats  : {len(artifacts['interaction_names'])}")
    print(f"    PCA components     : {len(artifacts['pca_names'])}")
    print(f"{'='*60}")
