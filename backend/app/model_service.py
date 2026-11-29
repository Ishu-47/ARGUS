import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = (
    Path(__file__).resolve().parents[2]/"ml"/"models"/"fraud_model.joblib"

)

artifacts = joblib.load(MODEL_PATH)

model = artifacts["model"]
threshold = artifacts["threshold"]
input_type = artifacts["input_type"]
feature_names = artifacts["feature_names"]
model_name = artifacts["model_name"]
scaler = artifacts.get("scaler")


def predict_transaction(transaction: dict):
    df = pd.DataFrame([transaction])
    df = df[feature_names]

    if input_type == "scaled":
        df = scaler.transform(df)

    probability = float(model.predict_proba(df)[0][1])

    prediction = (
        "FRAUD" if probability >= threshold
        else "LEGITIMATE"
    )

    if probability >= 0.80:
        risk = "HIGH"
    elif probability >= 0.40:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "prediction": prediction,
        "fraud_probability": round(probability, 6),
        "risk_level": risk,
        "threshold": threshold,
        "model_name": model_name
    }

    