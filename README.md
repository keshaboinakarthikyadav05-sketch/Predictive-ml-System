<div align="center">

# Predictive ML System — Intelligent Loan Risk Prediction

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-189AB4?style=flat-square)](https://xgboost.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend_UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)

**An end-to-end machine learning pipeline for loan risk classification featuring EDA, scikit-learn preprocessing, multi-model benchmarking, hyperparameter tuning, evaluation reports, a FastAPI inference service, and a Streamlit web interface.**

> *Educational machine-learning demo — predicts the dataset's `loan_status` target class (`0` or `1`) and does **not** make real-world lending or approval decisions.*

</div>

---

## Project Objectives

- Build a reproducible, leak-free tabular classification pipeline using `ColumnTransformer` and `Pipeline`.
- Benchmark multiple classifiers (**Logistic Regression**, **Random Forest**, and **XGBoost**) on class-imbalanced loan data using Accuracy, Precision, Recall, F1 Score, and ROC-AUC.
- Perform hyperparameter optimization via `RandomizedSearchCV` with 5-fold cross-validation.
- Serve predictions cleanly through a validated **FastAPI** REST API (`pydantic` schema validation + `/health` endpoint).
- Provide an interactive **Streamlit** frontend for real-time educational inference.

---

## Actual Implemented Features

- **Exploratory Data Analysis (`src/analyze_data.py`, `src/inspect_data.py`)**: Numerical/categorical summaries, anomaly checks (e.g., age > 100, employment experience > age, credit history > age), target class distribution, correlation heatmap, and categorical crosstabs.
- **Leak-Free Preprocessing (`src/preprocessing.py`)**: Median imputation + `StandardScaler` for numerical features, most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical features, stratified 80/20 train/test split (`random_state=42`).
- **Model Training & Comparison (`src/train.py`)**: Trains Logistic Regression (`class_weight="balanced"`), Random Forest (`class_weight="balanced"`), and XGBoost; saves metrics to `models/model_comparison.csv` and selects the best model by F1 score (`models/best_model.pkl`).
- **Hyperparameter Optimization (`src/optimize.py`)**: Runs 5-fold `RandomizedSearchCV` (15 iterations, F1 scoring) over a Random Forest pipeline and saves `models/optimized_model.pkl`.
- **Evaluation & Visualization (`src/evaluate.py`)**: Generates classification report, Confusion Matrix, ROC Curve, Precision-Recall Curve, and Top-15 Feature Importances saved under `reports/`.
- **Inference API (`api/main.py`)**: FastAPI app loading `models/optimized_model.pkl` with Pydantic validation for all 13 applicant features, `GET /`, `GET /health`, `POST /predict`, and Swagger docs at `/docs`. Vercel entrypoint configured in `pyproject.toml`.
- **Web Interface (`FRONTEND/app.py`)**: Streamlit form collecting all 13 features, calling the FastAPI `/predict` endpoint, and displaying predicted class and class-1 probability progress bar.

---

## Model Benchmark Results

Results verified from `models/model_comparison.csv`:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| --- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 85.99% | 0.6257 | **0.9195** | 0.7447 | 0.9562 |
| Random Forest | 89.14% | 0.6938 | 0.9155 | 0.7894 | 0.9730 |
| **XGBoost** *(best F1 in `train.py`)* | **93.11%** | **0.8966** | 0.7800 | **0.8342** | **0.9760** |

> **Note:** `src/train.py` selects and saves **XGBoost** as `models/best_model.pkl`. `src/optimize.py` currently tunes **Random Forest** and saves `models/optimized_model.pkl`, which `api/main.py` loads for inference.

---

## Visualizations & Evaluation Reports

### Exploratory Data Analysis
| Correlation Heatmap | Target Distribution |
| :---: | :---: |
| ![Correlation Heatmap](correlation_heatmap.png) | ![Target Distribution](target_distribution.png) |

### Model Evaluation
| Confusion Matrix | ROC Curve |
| :---: | :---: |
| ![Confusion Matrix](reports/confusion_matrix.png) | ![ROC Curve](reports/roc_curve.png) |

| Precision-Recall Curve | Top 15 Feature Importances |
| :---: | :---: |
| ![Precision-Recall Curve](reports/precision_recall_curve.png) | ![Feature Importance](reports/feature_importance.png) |

---

## Architecture

```mermaid
flowchart LR
    A[data/loan_data.csv] --> B[src/analyze_data.py<br/>EDA & Plots]
    A --> C[src/preprocessing.py<br/>ColumnTransformer Pipeline]
    C --> D[src/train.py<br/>LR · RF · XGBoost]
    D --> E[models/best_model.pkl<br/>model_comparison.csv]
    E --> F[src/evaluate.py<br/>reports/*.png]
    C --> G[src/optimize.py<br/>RandomizedSearchCV RF]
    G --> H[models/optimized_model.pkl]
    H --> I[api/main.py<br/>FastAPI /predict]
    J[FRONTEND/app.py<br/>Streamlit UI] -->|HTTP POST| I
```

---

## Project Structure

```text
Predictive-ml-System/
├── api/
│   └── main.py                  # FastAPI inference service (GET /, /health, POST /predict)
├── FRONTEND/
│   └── app.py                   # Streamlit web UI calling the FastAPI backend
├── models/
│   ├── best_model.pkl           # Best baseline pipeline selected by F1 (XGBoost)
│   ├── model_comparison.csv     # Saved evaluation metrics table
│   └── optimized_model.pkl      # Tuned Random Forest pipeline loaded by api/main.py
├── reports/
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── precision_recall_curve.png
│   └── roc_curve.png
├── src/
│   ├── analyze_data.py          # EDA & anomaly checks
│   ├── evaluate.py              # Metric plots & feature importances
│   ├── inspect_data.py          # Quick dataset inspection helper
│   ├── optimize.py              # 5-fold RandomizedSearchCV tuning (Random Forest)
│   ├── preprocessing.py         # Imputation, scaling, encoding, stratified split
│   └── train.py                 # Multi-model training & comparison
├── correlation_heatmap.png      # Generated EDA heatmap
├── target_distribution.png      # Generated target class chart
├── pyproject.toml               # Vercel Python entrypoint config
├── requirements.txt             # Python dependencies
└── .gitignore
```

---

## Prerequisites & Dataset Note

- **Python 3.11+**
- **Dataset (`data/loan_data.csv`)**: Ignored via `.gitignore` and not committed to this repository. Running the inference API & UI works out of the box using the committed `models/optimized_model.pkl`. To re-run training/EDA scripts (`src/*.py`), place a compatible CSV at `data/loan_data.csv` containing the 13 input features and target column `loan_status`.

---

## Installation & Execution

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/keshaboinakarthikyadav05-sketch/Predictive-ml-System.git
cd Predictive-ml-System

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the FastAPI Backend
```bash
uvicorn api.main:app --reload --port 8000
```
- API root: `http://127.0.0.1:8000/`
- Health check: `http://127.0.0.1:8000/health`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 3. Run the Streamlit Frontend (New Terminal)
```bash
streamlit run FRONTEND/app.py
```

### 4. Sample Prediction Request
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "person_age": 25,
    "person_gender": "male",
    "person_education": "Bachelor",
    "person_income": 50000,
    "person_emp_exp": 2,
    "person_home_ownership": "RENT",
    "loan_amnt": 10000,
    "loan_intent": "PERSONAL",
    "loan_int_rate": 10.5,
    "loan_percent_income": 0.2,
    "cb_person_cred_hist_length": 3.0,
    "credit_score": 680,
    "previous_loan_defaults_on_file": "No"
  }'
```

### 5. Re-run Training & Evaluation *(requires `data/loan_data.csv`)*
```bash
python src/analyze_data.py
python src/train.py
python src/evaluate.py
python src/optimize.py
```

---

## Troubleshooting

- **`Could not connect to FastAPI`**: Ensure `uvicorn api.main:app --port 8000` is running before clicking **Predict** in Streamlit.
- **`Model not found: models/optimized_model.pkl`**: Run commands from the repository root so relative paths resolve properly.
- **scikit-learn version mismatch warnings when loading `.pkl`**: Install the pinned version in `requirements.txt` (`scikit-learn==1.9.1`).
- **`FileNotFoundError: data/loan_data.csv`**: Add the training dataset under `data/loan_data.csv` before running scripts inside `src/`.

---

## Future Improvements

- Tune **XGBoost** directly in `src/optimize.py` (currently tunes Random Forest while `train.py` selects XGBoost as best baseline).
- Move large model artifacts out of Git into a model registry or Git LFS / release assets.
- Make `API_URL` in `FRONTEND/app.py` configurable via an environment variable for cloud deployments.
- Add automated unit & API tests (`pytest` + FastAPI `TestClient`) and CI workflow.
- Standardize directory naming (`FRONTEND/` → `frontend/`) and move root EDA images into `reports/`.
- Add SHAP explainability and MLflow experiment tracking.

---

## Author

**Keshaboina Karthik** — [GitHub](https://github.com/keshaboinakarthikyadav05-sketch) · [LinkedIn](https://www.linkedin.com/in/keshaboina-karthik-yadav-200510o)
