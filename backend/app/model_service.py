import joblib
import pandas as pd
import numpy as np
from pathlib import Path

MODEL_PATH = (
    Path(__file__).resolve().parents[2]/"ml"/"models"/"fraud_model.joblib"

)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Copy your fraud_model.joblib into Argus/ml/models/"
    )

artifacts = joblib.load(MODEL_PATH)

model = artifacts["model"]
threshold = artifacts["threshold"]
input_type = artifacts["input_type"]
feature_names = artifacts["feature_names"]
model_name = artifacts["model_name"]
scaler = artifacts.get("scaler")

explainer = None
try:
    import shap
    explainer = shap.TreeExplainer(model)
except Exception as exc:
    print(f"SHAP initialization skipped: {exc}")

def prepare_features(features: dict):
    missing = [name for name in feature_names if name not in features]
    extra = [name for name in features if name not in feature_names]

    if missing:
            raise ValueError(f"Missing features: {', '.join(missing)}")
    if extra:
            raise ValueError(f"Unexpected features: {', '.join(extra)}")

    frame = pd.DataFrame([[float(features[name]) for name in feature_names]],
                             columns=feature_names)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("All feature values must be finite numbers.")
    if input_type == "scaled":
        frame = scaler.transform(frame)
    return frame

def explain_prediction(frame):
    if explainer is None:
          return []
    try:
        values = explainer.shap_values(frame)
        if isinstance(values, list):
            vals = np.asarray(values[1])[0]
        else:
            vals = np.asarray(values)
            if vals.ndim == 3:
                vals = vals[0, :, 1]
            elif vals.ndim == 2:
                vals = vals[0]
        ranked = sorted(
            zip(feature_names, vals),
            key=lambda item: abs(float(item[1])),
            reverse=True
        )[:5]
        return [
            {
                "feature": name,
                "contribution": round(float(value), 6),
                "direction": "increases_fraud_risk" if value > 0 else "decreases_fraud_risk"
            }
            for name, value in ranked
        ]
    except Exception as exc:
        print(f"SHAP explanation failed: {exc}")
        return []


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

    