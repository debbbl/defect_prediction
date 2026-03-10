"""
streamlit_app.py
================
Streamlit dashboard for the Wafer Yield Optimization system.

Tabs:
    1. Live Prediction - real-time wafer Pass/Fail from sensor data
    2. Model Performance - benchmark charts, ROC, confusion matrix
    3. Explainability - SHAP and LIME visualisations
    4. Dataset Explorer - raw SECOM data overview
"""

import os
import sys
import json
import time
import warnings

import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
XAI_DIR = os.path.join(OUTPUTS_DIR, "xai")
DATA_PATH = os.path.join(BASE_DIR, "data", "uci-secom.csv", "uci-secom.csv")

FAIL_THRESHOLD_DEFAULT = 0.40


# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Wafer Yield Optimization",
    page_icon=":microscope:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    div[data-testid="stMetric"] label {
        color: #a5b4fc !important;
        font-weight: 500;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #e0e7ff !important;
        font-weight: 700;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(15, 23, 42, 0.6);
        border-radius: 12px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
        color: white !important;
        border-radius: 8px;
    }

    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(99, 102, 241, 0.6);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%);
    }
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #c7d2fe;
    }

    .pass-box {
        background: linear-gradient(135deg, #064e3b 0%, #065f46 100%);
        border: 1px solid #10b981;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(16, 185, 129, 0.2);
    }
    .fail-box {
        background: linear-gradient(135deg, #7f1d1d 0%, #991b1b 100%);
        border: 1px solid #ef4444;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(239, 68, 68, 0.2);
    }
    .result-label {
        font-size: 1.1rem;
        font-weight: 500;
        color: #d1d5db;
        margin-bottom: 4px;
    }
    .result-value {
        font-size: 2.4rem;
        font-weight: 700;
    }
    .pass-value { color: #34d399; }
    .fail-value { color: #f87171; }

    .section-header {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%);
        border-left: 4px solid #8b5cf6;
        padding: 12px 20px;
        border-radius: 0 8px 8px 0;
        margin: 20px 0 16px 0;
        font-size: 1.1rem;
        font-weight: 600;
        color: #e0e7ff;
    }

    .streamlit-expanderHeader {
        font-weight: 600;
        color: #a5b4fc;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ===================================================================
# Model / Data Loading (cached)
# ===================================================================
@st.cache_resource
def load_model_artifacts():
    """Load the best model and preprocessor once."""
    model_data = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    preprocessor = joblib.load(os.path.join(MODELS_DIR, "preprocessor.pkl"))
    return model_data["model"], model_data["name"], preprocessor


@st.cache_data
def load_dataset():
    """Load the raw SECOM CSV."""
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_benchmark():
    """Load benchmark results CSV."""
    path = os.path.join(OUTPUTS_DIR, "benchmark_results.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data
def load_tuning():
    """Load tuning results CSV."""
    path = os.path.join(OUTPUTS_DIR, "tuning_results.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


# ===================================================================
# Inference Pipeline (mirrors app.py)
# ===================================================================
def preprocess_single_sample(sensor_data: dict, preprocessor: dict) -> np.ndarray:
    """Apply saved preprocessing pipeline to a single sensor reading."""
    prep = preprocessor
    remaining_cols = prep["remaining_columns"]
    row = {col: sensor_data.get(col, np.nan) for col in remaining_cols}
    df_row = pd.DataFrame([row], columns=remaining_cols)

    X_imp = prep["imputer"].transform(df_row)
    X_var = prep["var_selector"].transform(X_imp)

    # Row statistics
    row_mean = np.nanmean(X_var, axis=1, keepdims=True)
    row_std = np.nanstd(X_var, axis=1, keepdims=True)
    row_min = np.nanmin(X_var, axis=1, keepdims=True)
    row_max = np.nanmax(X_var, axis=1, keepdims=True)
    row_skew = sp_stats.skew(X_var, axis=1, nan_policy="omit").reshape(-1, 1)
    row_stats = np.hstack([row_mean, row_std, row_min, row_max, row_skew])

    # Interaction features
    kept_names = prep["kept_feature_names"]
    interaction_names = prep["interaction_names"]
    interaction_cols = []
    for name in interaction_names:
        if "_x_" in name:
            parts = name.split("_x_")
            a_name, b_name = parts[0], parts[1]
            a_idx = kept_names.index(a_name) if a_name in kept_names else None
            b_idx = kept_names.index(b_name) if b_name in kept_names else None
            if a_idx is not None and b_idx is not None:
                interaction_cols.append((X_var[0, a_idx] * X_var[0, b_idx]).reshape(1, 1))
            else:
                interaction_cols.append(np.array([[0.0]]))
        elif "_div_" in name:
            parts = name.split("_div_")
            a_name, b_name = parts[0], parts[1]
            a_idx = kept_names.index(a_name) if a_name in kept_names else None
            b_idx = kept_names.index(b_name) if b_name in kept_names else None
            if a_idx is not None and b_idx is not None:
                denom = X_var[0, b_idx] if X_var[0, b_idx] != 0 else 1e-8
                interaction_cols.append((X_var[0, a_idx] / denom).reshape(1, 1))
            else:
                interaction_cols.append(np.array([[0.0]]))

    interactions = np.hstack(interaction_cols) if interaction_cols else np.empty((1, 0))

    # PCA
    X_pca_in = prep["pre_pca_scaler"].transform(X_var)
    X_pca = prep["pca"].transform(X_pca_in)

    # Combine + final scale
    X_combined = np.hstack([X_var, row_stats, interactions, X_pca])
    X_scaled = prep["final_scaler"].transform(X_combined)
    return X_scaled


def get_top_features(model, preprocessor, X_scaled, n=5):
    """Return top N features by weighted importance."""
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame()
    importances = model.feature_importances_
    feature_names = preprocessor.get("all_feature_names", [])
    weighted = importances * np.abs(X_scaled[0])
    top_idx = np.argsort(weighted)[::-1][:n]
    rows = []
    for i in top_idx:
        rows.append({
            "Feature": feature_names[i] if i < len(feature_names) else f"feature_{i}",
            "Importance": round(float(importances[i]), 6),
            "Value": round(float(X_scaled[0, i]), 4),
        })
    return pd.DataFrame(rows)


# ===================================================================
# Sidebar
# ===================================================================
with st.sidebar:
    st.markdown("## Wafer Yield Optimization")
    st.markdown("---")

    try:
        model, model_name, preprocessor = load_model_artifacts()
        model_loaded = True
    except Exception as e:
        model_loaded = False
        st.error(f"Model not loaded: {e}")
        model, model_name, preprocessor = None, "N/A", {}

    st.markdown("### Model Info")
    st.markdown(f"**Algorithm:** {model_name}")
    n_feats = len(preprocessor.get("all_feature_names", []))
    st.markdown(f"**Features:** {n_feats}")

    st.markdown("---")
    threshold = st.slider(
        "Fail Threshold",
        min_value=0.10,
        max_value=0.90,
        value=FAIL_THRESHOLD_DEFAULT,
        step=0.05,
        help="Probability threshold above which a wafer is classified as Fail.",
    )

    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#6b7280; font-size:0.8rem;'>"
        "Semiconductor Defect Prediction<br>"
        "UCI SECOM Dataset</div>",
        unsafe_allow_html=True,
    )


# ===================================================================
# Main Tabs
# ===================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "Live Prediction",
    "Model Performance",
    "Explainability",
    "Dataset Explorer",
])


# -------------------------------------------------------------------
# TAB 1: Live Prediction
# -------------------------------------------------------------------
with tab1:
    st.markdown('<div class="section-header">Real-Time Wafer Defect Prediction</div>', unsafe_allow_html=True)

    col_input, col_result = st.columns([3, 2], gap="large")

    with col_input:
        st.markdown("#### Input Sensor Data")
        input_method = st.radio(
            "Input method",
            ["Use sample from dataset", "Paste JSON"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if input_method == "Use sample from dataset":
            try:
                df_raw = load_dataset()
                sample_type = st.radio(
                    "Sample type",
                    ["Random Pass", "Random Fail"],
                    horizontal=True,
                )
                if sample_type == "Random Fail":
                    subset = df_raw[df_raw["Pass/Fail"] == 1]
                else:
                    subset = df_raw[df_raw["Pass/Fail"] == -1]

                if st.button("Pick Random Sample", use_container_width=True):
                    idx = subset.sample(1).index[0]
                    st.session_state["selected_idx"] = idx

                idx = st.session_state.get("selected_idx", subset.index[0])
                row_data = df_raw.iloc[idx]
                actual_label = "Fail" if row_data["Pass/Fail"] == 1 else "Pass"
                sensor_dict = row_data.drop(["Time", "Pass/Fail"]).to_dict()
                sensor_dict = {str(k): (None if pd.isna(v) else v) for k, v in sensor_dict.items()}

                st.info(f"**Row #{idx}** - Actual label: **{actual_label}**")

            except Exception as e:
                st.error(f"Could not load dataset: {e}")
                sensor_dict = {}
        else:
            json_str = st.text_area(
                "Paste sensor JSON",
                height=200,
                placeholder='{"0": 3030.93, "1": 2564.0, "2": 2187.73, ...}',
            )
            sensor_dict = {}
            if json_str.strip():
                try:
                    sensor_dict = json.loads(json_str)
                    sensor_dict = {str(k): v for k, v in sensor_dict.items()}
                    st.success(f"Parsed {len(sensor_dict)} sensor values")
                except json.JSONDecodeError as e:
                    st.error(f"Invalid JSON: {e}")

    with col_result:
        st.markdown("#### Prediction Result")

        if sensor_dict and model_loaded:
            run_pred = st.button("Run Prediction", use_container_width=True, type="primary")

            if run_pred:
                t0 = time.time()
                try:
                    X_scaled = preprocess_single_sample(sensor_dict, preprocessor)
                    proba = model.predict_proba(X_scaled)[0, 1]
                    prediction = "Fail" if proba >= threshold else "Pass"
                    latency = (time.time() - t0) * 1000

                    # Result card
                    box_class = "fail-box" if prediction == "Fail" else "pass-box"
                    val_class = "fail-value" if prediction == "Fail" else "pass-value"
                    st.markdown(
                        f'<div class="{box_class}">'
                        f'<div class="result-label">Prediction</div>'
                        f'<div class="result-value {val_class}">{prediction}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    st.markdown("")

                    # Probability gauge
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=proba * 100,
                        number={"suffix": "%", "font": {"size": 36, "color": "#e0e7ff"}},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": "#6b7280"},
                            "bar": {"color": "#ef4444" if proba >= threshold else "#10b981"},
                            "bgcolor": "#1e1b4b",
                            "bordercolor": "#374151",
                            "threshold": {
                                "line": {"color": "#fbbf24", "width": 3},
                                "thickness": 0.8,
                                "value": threshold * 100,
                            },
                            "steps": [
                                {"range": [0, threshold * 100], "color": "rgba(16,185,129,0.15)"},
                                {"range": [threshold * 100, 100], "color": "rgba(239,68,68,0.15)"},
                            ],
                        },
                        title={"text": "Fail Probability", "font": {"size": 14, "color": "#a5b4fc"}},
                    ))
                    fig_gauge.update_layout(
                        height=250,
                        margin=dict(t=40, b=10, l=30, r=30),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e0e7ff"),
                    )
                    st.plotly_chart(fig_gauge, use_container_width=True)

                    st.caption(f"Inference time: **{latency:.1f} ms** | Threshold: **{threshold:.0%}**")

                    # Top features
                    if prediction == "Fail":
                        top_df = get_top_features(model, preprocessor, X_scaled, n=8)
                        if not top_df.empty:
                            st.markdown("##### Top Contributing Features")
                            fig_feat = px.bar(
                                top_df,
                                x="Importance",
                                y="Feature",
                                orientation="h",
                                color="Importance",
                                color_continuous_scale=["#6366f1", "#ec4899"],
                            )
                            fig_feat.update_layout(
                                height=300,
                                yaxis=dict(autorange="reversed"),
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                                font=dict(color="#e0e7ff"),
                                coloraxis_showscale=False,
                                margin=dict(l=10, r=10, t=10, b=10),
                            )
                            st.plotly_chart(fig_feat, use_container_width=True)

                except Exception as e:
                    st.error(f"Prediction failed: {e}")
        elif not model_loaded:
            st.warning("Model not loaded. Run `python src/train_model.py` first.")
        else:
            st.info("Select or paste sensor data, then click **Run Prediction**.")


# -------------------------------------------------------------------
# TAB 2: Model Performance
# -------------------------------------------------------------------
with tab2:
    st.markdown('<div class="section-header">Model Benchmarking and Performance</div>', unsafe_allow_html=True)

    bench_df = load_benchmark()
    tune_df = load_tuning()

    # Benchmark table + chart
    if bench_df is not None:
        st.markdown("#### Default Benchmark (5 Models)")
        col_tbl, col_chart = st.columns([2, 3], gap="large")

        with col_tbl:
            display_df = bench_df.copy()
            for c in ["ROC-AUC", "F1", "Precision", "Recall"]:
                if c in display_df.columns:
                    display_df[c] = display_df[c].apply(lambda x: f"{x:.4f}")
            if "Train Time (s)" in display_df.columns:
                display_df["Train Time (s)"] = display_df["Train Time (s)"].apply(lambda x: f"{x:.2f}")
            st.dataframe(display_df, use_container_width=True, hide_index=True)

        with col_chart:
            fig_bench = go.Figure()
            fig_bench.add_trace(go.Bar(
                name="ROC-AUC",
                x=bench_df["Model"],
                y=bench_df["ROC-AUC"],
                marker_color="#6366f1",
                text=bench_df["ROC-AUC"].apply(lambda x: f"{x:.3f}"),
                textposition="outside",
            ))
            fig_bench.add_trace(go.Bar(
                name="F1",
                x=bench_df["Model"],
                y=bench_df["F1"],
                marker_color="#ec4899",
                text=bench_df["F1"].apply(lambda x: f"{x:.3f}"),
                textposition="outside",
            ))
            fig_bench.update_layout(
                barmode="group",
                title="ROC-AUC vs F1 Score Comparison",
                yaxis_title="Score",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e7ff"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                margin=dict(t=60, b=40),
                height=400,
            )
            fig_bench.update_xaxes(gridcolor="rgba(107,114,128,0.2)")
            fig_bench.update_yaxes(gridcolor="rgba(107,114,128,0.2)")
            st.plotly_chart(fig_bench, use_container_width=True)

    # Tuning results
    if tune_df is not None:
        st.markdown("---")
        st.markdown("#### Hyperparameter Tuning (RandomizedSearchCV, 50 iter, 5-fold)")
        st.dataframe(tune_df, use_container_width=True, hide_index=True)

    # Pre-generated plots
    st.markdown("---")
    st.markdown("#### Evaluation Plots")
    img_col1, img_col2, img_col3 = st.columns(3, gap="medium")

    roc_path = os.path.join(OUTPUTS_DIR, "roc_curve_best_model.png")
    cm_path = os.path.join(OUTPUTS_DIR, "confusion_matrix_best_model.png")
    fi_path = os.path.join(OUTPUTS_DIR, "feature_importance.png")

    with img_col1:
        if os.path.exists(roc_path):
            st.image(roc_path, caption="ROC Curve - Best Model", use_container_width=True)
    with img_col2:
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion Matrix", use_container_width=True)
    with img_col3:
        if os.path.exists(fi_path):
            st.image(fi_path, caption="Feature Importance (Top 25)", use_container_width=True)


# -------------------------------------------------------------------
# TAB 3: Explainability
# -------------------------------------------------------------------
with tab3:
    st.markdown('<div class="section-header">Explainable AI - SHAP and LIME</div>', unsafe_allow_html=True)

    if not os.path.exists(XAI_DIR):
        st.warning("XAI outputs not found. Run `python src/explainability.py` first.")
    else:
        # SHAP section
        st.markdown("#### SHAP Analysis")
        shap_summary = os.path.join(XAI_DIR, "shap_summary_plot.png")
        shap_bar = os.path.join(XAI_DIR, "shap_bar_plot.png")

        col_shap1, col_shap2 = st.columns(2, gap="medium")
        with col_shap1:
            if os.path.exists(shap_summary):
                st.image(shap_summary, caption="SHAP Summary Plot", use_container_width=True)
        with col_shap2:
            if os.path.exists(shap_bar):
                st.image(shap_bar, caption="SHAP Bar Plot (Mean |SHAP|)", use_container_width=True)

        # Dependence plots
        with st.expander("SHAP Dependence Plots", expanded=False):
            dep_files = sorted([
                f for f in os.listdir(XAI_DIR)
                if f.startswith("shap_dependence_") and f.endswith(".png")
            ])
            if dep_files:
                cols = st.columns(min(3, len(dep_files)), gap="medium")
                for i, fname in enumerate(dep_files):
                    with cols[i % 3]:
                        st.image(os.path.join(XAI_DIR, fname), caption=fname.replace(".png", ""), use_container_width=True)

        # Force plot
        force_path = os.path.join(XAI_DIR, "shap_force_plot_fail.png")
        if os.path.exists(force_path):
            st.markdown("#### SHAP Force Plot - Fail Prediction")
            st.image(force_path, caption="Force plot for a single Fail sample", use_container_width=True)

        st.markdown("---")

        # LIME section
        st.markdown("#### LIME Analysis")
        lime_files = sorted([
            f for f in os.listdir(XAI_DIR)
            if f.startswith("lime_explanation_") and f.endswith(".png")
        ])
        if lime_files:
            cols = st.columns(min(3, len(lime_files)), gap="medium")
            for i, fname in enumerate(lime_files):
                with cols[i % 3]:
                    st.image(os.path.join(XAI_DIR, fname), caption=fname.replace(".png", ""), use_container_width=True)
        else:
            st.info("No LIME explanation images found.")

        st.markdown("---")

        # Importance comparison
        comp_path = os.path.join(XAI_DIR, "importance_comparison_native_vs_shap.png")
        if os.path.exists(comp_path):
            st.markdown("#### Feature Importance Comparison - Native vs SHAP")
            st.image(comp_path, caption="Model-native importance vs mean |SHAP| values", use_container_width=True)


# -------------------------------------------------------------------
# TAB 4: Dataset Explorer
# -------------------------------------------------------------------
with tab4:
    st.markdown('<div class="section-header">UCI SECOM Dataset Explorer</div>', unsafe_allow_html=True)

    try:
        df_raw = load_dataset()

        # Key metrics
        n_pass = int((df_raw["Pass/Fail"] == -1).sum())
        n_fail = int((df_raw["Pass/Fail"] == 1).sum())
        fail_rate = n_fail / len(df_raw)

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Total Samples", f"{len(df_raw):,}")
        mc2.metric("Sensor Features", f"{df_raw.shape[1] - 2}")
        mc3.metric("Pass / Fail", f"{n_pass} / {n_fail}")
        mc4.metric("Fail Rate", f"{fail_rate:.2%}")

        st.markdown("---")

        col_dist, col_nan = st.columns(2, gap="large")

        with col_dist:
            st.markdown("#### Class Distribution")
            fig_dist = go.Figure(go.Pie(
                labels=["Pass", "Fail"],
                values=[n_pass, n_fail],
                marker=dict(colors=["#10b981", "#ef4444"]),
                hole=0.55,
                textinfo="label+percent",
                textfont=dict(size=14, color="#e0e7ff"),
            ))
            fig_dist.update_layout(
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e7ff"),
                margin=dict(t=20, b=20),
                showlegend=False,
                annotations=[dict(
                    text="<b>{:,}</b><br>samples".format(len(df_raw)),
                    x=0.5, y=0.5, font_size=16, showarrow=False,
                    font_color="#a5b4fc",
                )],
            )
            st.plotly_chart(fig_dist, use_container_width=True)

        with col_nan:
            st.markdown("#### Missing Data Profile")
            nan_pct = df_raw.drop(columns=["Time", "Pass/Fail"]).isna().mean() * 100
            nan_top = nan_pct.sort_values(ascending=False).head(20)
            fig_nan = px.bar(
                x=nan_top.values,
                y=[str(c) for c in nan_top.index],
                orientation="h",
                labels={"x": "Missing %", "y": "Sensor"},
                color=nan_top.values,
                color_continuous_scale=["#6366f1", "#f43f5e"],
            )
            fig_nan.update_layout(
                height=320,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e0e7ff"),
                coloraxis_showscale=False,
                yaxis=dict(autorange="reversed"),
                margin=dict(l=10, r=10, t=10, b=40),
            )
            st.plotly_chart(fig_nan, use_container_width=True)

        # Data preview
        st.markdown("---")
        st.markdown("#### Data Preview")
        st.dataframe(df_raw.head(100), use_container_width=True, height=400)

        # Descriptive stats
        with st.expander("Descriptive Statistics"):
            st.dataframe(df_raw.describe().T, use_container_width=True)

    except Exception as e:
        st.error(f"Error loading dataset: {e}")
