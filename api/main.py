
from pathlib import Path
import logging

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Locate model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "optimized_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Intelligent Loan Risk Prediction API",
    description="Educational ML prediction API",
    version="1.0.0"
)


# Input validation
class LoanData(BaseModel):
    person_age: float = Field(gt=0, le=120)
    person_gender: str
    person_education: str
    person_income: float = Field(gt=0)
    person_emp_exp: int = Field(ge=0)
    person_home_ownership: str
    loan_amnt: float = Field(gt=0)
    loan_intent: str
    loan_int_rate: float = Field(ge=0)
    loan_percent_income: float = Field(ge=0)
    cb_person_cred_hist_length: float = Field(ge=0)
    credit_score: int = Field(ge=300, le=850)
    previous_loan_defaults_on_file: str


@app.get("/")
def home():
    return {
        "message": "Loan Risk Prediction API is running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(data: LoanData):
    try:
        input_df = pd.DataFrame([data.model_dump()])

        prediction = int(model.predict(input_df)[0])

        classes = list(model.classes_)
        class_1_index = classes.index(1)

        probability = float(
            model.predict_proba(input_df)[0][class_1_index]
        )

        return {
            "predicted_class": prediction,
            "class_1_probability": round(probability, 4),
            "message": "Prediction generated successfully"
        }

    except Exception:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check server logs."
        )
