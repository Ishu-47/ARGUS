from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io
import numpy as np

from app.schemas import TransactionRequest, PredictionResponse, BatchPredictionResponse
from app.model_service import (
    predict_transaction,
    feature_names,
    model_name,
    threshold,
    input_type,
    scaler,
    model
)

app = FastAPI(title="Argus Fraud Detection API",
              description="Explainable credit card fraud detection",
              version="1.0.0"
              )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"name": "Argus", "status": "online", "model": model_name}

@app.get("/api/health")
def health():
    return {"status": "healthy", "model": model_name, "threshold": threshold}

@app.get("/api/features")
def get_features():
    return {"features": feature_names}

@app.post("/api/predict", response_model=PredictionResponse)
def predict(request: TransactionRequest):
    try:
        return predict_transaction(request.features)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))

@app.post("/api/predict/csv", response_model=BatchPredictionResponse)
async def predict_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")

    try:
        content = await file.read()
        if not content:
            raise ValueError("The selected CSV file is empty.")
        if len(content) > 200 * 1024 * 1024:
            raise ValueError("CSV is larger than 200 MB. Please upload a smaller file.")

        df = pd.read_csv(io.BytesIO(content))
        if df.empty:
            raise ValueError("The uploaded CSV contains no transactions.")

        missing = [name for name in feature_names if name not in df.columns]
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")
        if len(df) > 300_000:
            raise ValueError("CSV contains more than 300,000 rows. Please split it into smaller files.")

        # Ignore extra columns such as the dataset's Class target column.
        features_df = df.loc[:, feature_names].copy()
        for column in feature_names:
            features_df[column] = pd.to_numeric(features_df[column], errors="coerce")
        values = features_df.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("CSV contains missing, non-numeric, or infinite feature values.")

        if input_type == "scaled":
            if scaler is None:
                raise RuntimeError("This model requires a scaler, but none was saved.")
            values = scaler.transform(values)

        # Predict in batches; do not run expensive per-row SHAP explanations here.
        probabilities = []
        for start in range(0, len(values), 10_000):
            chunk = values[start:start + 10_000]
            probabilities.extend(model.predict_proba(chunk)[:, 1].tolist())

        predictions = ["FRAUD" if p >= threshold else "LEGITIMATE" for p in probabilities]
        fraud_count = predictions.count("FRAUD")

        # Return a small preview instead of a huge response for large datasets.
        preview_limit = 100
        results = []
        for prediction, probability in zip(predictions[:preview_limit], probabilities[:preview_limit]):
            risk = "HIGH" if probability >= 0.80 else "MEDIUM" if probability >= 0.40 else "LOW"
            results.append({
                "prediction": prediction,
                "fraud_probability": round(float(probability), 6),
                "risk_level": risk,
                "threshold": threshold,
                "model_name": model_name,
                "explanations": [],
            })

        return {
            "total": len(predictions),
            "fraud_count": fraud_count,
            "legitimate_count": len(predictions) - fraud_count,
            "returned_count": len(results),
            "truncated": len(predictions) > preview_limit,
            "results": results,
        }
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
