from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io

from app.schemas import TransactionRequest, PredictionResponse, BatchPredictionResponse
from app.model_service import predict_transaction, feature_names, model_name, threshold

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
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file.")
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        missing = [name for name in feature_names if name not in df.columns]
        if missing:
            raise ValueError(f"CSV is missing columns: {', '.join(missing)}")
        results = [
            predict_transaction(row[feature_names].to_dict())
            for _, row in df.iterrows()
        ]
        fraud_count = sum(r["prediction"] == "FRAUD" for r in results)
        return {
            "total": len(results),
            "fraud_count": fraud_count,
            "legitimate_count": len(results) - fraud_count,
            "results": results
        }
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc))