# 🔬 Wafer Yield Optimization & Automated Defect Detection

![Python](https://img.shields.io/badge/Python-3.12-3776ab?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-f7931e?style=for-the-badge&logo=scikit-learn&logoColor=white)

> End-to-end ML system for semiconductor defect prediction using the **UCI SECOM** manufacturing dataset. Detects wafer failures from 590 sensor readings with a tuned **LightGBM** model, explainable AI (SHAP + LIME), and a production-ready Streamlit dashboard.

---

## 📐 Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     SECOM Sensor Data                        │
│                   (590 features × 1567 rows)                 │
└──────────────┬───────────────────────────────────────────────┘
               ▼
┌──────────────────────────────┐
│   Data Preprocessing         │
│   ─ NaN filtering (>50%)     │
│   ─ Median imputation        │
│   ─ Variance threshold       │
│   ─ Feature engineering      │
│     (row stats, interactions, │
│      PCA components)         │
│   ─ StandardScaler           │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│   Model Training & Selection │
│   ─ 5-model benchmark        │
│   ─ SMOTE class balancing     │
│   ─ RandomizedSearchCV tuning │
│   ─ Best: LightGBM (AUC 0.77)│
└──────────┬──────────┬────────┘
           ▼          ▼
┌──────────────┐  ┌───────────────┐
│  FastAPI     │  │  Streamlit    │
│  REST API    │  │  Dashboard    │
│  (port 8000) │  │  (port 8501)  │
└──────────────┘  └───────────────┘
           ▼
┌──────────────────────────────┐
│  Explainable AI (XAI)        │
│  ─ SHAP summary & dependence │
│  ─ LIME instance explanations │
│  ─ Feature importance compare │
└──────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Component            | Technology                                               |
|----------------------|----------------------------------------------------------|
| **Language**         | Python 3.12                                              |
| **ML Models**        | LightGBM, XGBoost, Random Forest, Logistic Regression, SVM |
| **Preprocessing**    | scikit-learn, imbalanced-learn (SMOTE)                   |
| **Explainability**   | SHAP, LIME                                               |
| **Dashboard**        | Streamlit, Plotly                                        |
| **API**              | FastAPI, Uvicorn                                         |
| **Containerization** | Docker, Docker Compose                                   |
| **Visualisation**    | Matplotlib, Seaborn, Plotly                              |

---

## 📁 Project Structure

```
defect_prediction/
├── data/
│   └── uci-secom.csv/uci-secom.csv   # UCI SECOM dataset
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py          # Phase 1: preprocessing + feature engineering
│   ├── train_model.py                 # Phase 2: benchmarking, tuning, model selection
│   ├── explainability.py              # Phase 3: SHAP + LIME analysis
│   └── app.py                         # Phase 4: FastAPI backend
├── models/
│   ├── best_model.pkl                 # Tuned LightGBM model
│   ├── preprocessor.pkl               # Fitted preprocessing pipeline
│   └── test_data.pkl                  # Saved test set for XAI
├── outputs/
│   ├── benchmark_results.csv
│   ├── tuning_results.csv
│   ├── benchmark_comparison.png
│   ├── roc_curve_best_model.png
│   ├── confusion_matrix_best_model.png
│   ├── feature_importance.png
│   └── xai/                           # SHAP + LIME visualisations (11 files)
├── streamlit_app.py                   # Streamlit dashboard
├── test_api.py                        # API endpoint test script
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+ (recommended 3.12)
- pip
- Docker & Docker Compose (optional, for containerised deployment)

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/defect_prediction.git
cd defect_prediction

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### Download Data

Place the UCI SECOM dataset at `data/uci-secom.csv/uci-secom.csv`. You can download it from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/179/secom).

---

## ▶️ Usage

### 1. Train the Model (Phase 1 + 2)

```bash
python src/train_model.py
```

This runs the full pipeline:
- Preprocessing & feature engineering → `models/preprocessor.pkl`
- 5-model benchmark → `outputs/benchmark_results.csv`
- Hyperparameter tuning (top 2 models) → `outputs/tuning_results.csv`
- Best model saved → `models/best_model.pkl`

### 2. Run Explainability Analysis (Phase 3)

```bash
python src/explainability.py
```

Generates SHAP and LIME visualisations in `outputs/xai/`.

### 3. Launch the Streamlit Dashboard

```bash
streamlit run streamlit_app.py
```

Open **http://localhost:8501** in your browser.

### 4. Launch the FastAPI Server

```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000
```

API docs available at **http://localhost:8000/docs**.

### 5. Docker Deployment

```bash
docker compose up --build
```

---

## 📊 Benchmark Results

### Default Benchmark (5 Models)

| Model               | ROC-AUC | F1    | Precision | Recall |
|---------------------|---------|-------|-----------|--------|
| Random Forest       | 0.7983  | 0.000 | 0.000     | 0.000  |
| **LightGBM**        | 0.7708  | 0.160 | 0.500     | 0.095  |
| XGBoost             | 0.7549  | 0.000 | 0.000     | 0.000  |
| Logistic Regression | 0.6363  | 0.226 | 0.171     | 0.333  |
| SVM (RBF)           | 0.5748  | 0.083 | 0.333     | 0.048  |

### After Hyperparameter Tuning

| Model               | CV ROC-AUC | Test ROC-AUC |
|---------------------|------------|--------------|
| **LightGBM ★**     | **0.9994** | **0.7743**   |
| Random Forest       | 0.9992     | 0.7354       |

**Best Model:** LightGBM with `n_estimators=700, max_depth=5, learning_rate=0.2, num_leaves=127, subsample=0.8, colsample_bytree=0.5`

---

## 🧠 Key Features

- **Feature Engineering** — row-wise statistics, interaction features (products/ratios of top-correlated sensors), PCA components (95% variance retained)
- **Class Imbalance Handling** — SMOTE oversampling on training data only
- **Explainable AI** — SHAP (global + local), LIME (instance-level), feature importance comparison
- **Real-time Inference** — < 50ms latency per prediction
- **Production Ready** — FastAPI + Docker containerisation, health checks, CORS

---

## 📜 License

This project is licensed under the MIT License.

---

## 📚 References

- **Dataset:** [UCI SECOM Dataset](https://archive.ics.uci.edu/dataset/179/secom) — McCann & Johnston, 2008
- **SHAP:** Lundberg, S. M., & Lee, S. I. (2017). *A unified approach to interpreting model predictions*. NeurIPS.
- **LIME:** Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). *"Why should I trust you?"*. KDD.
