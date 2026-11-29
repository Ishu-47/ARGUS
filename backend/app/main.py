from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import(
    TransactionRequest,
    PredictionResponse
)

from app.model_service import predict_transaction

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
    return {"message": "Argus API is running"}

@app.post("/api/predict", response_model=PredictionResponse)
def predict(request: TransactionRequest):
    return predict_transaction(request.model_dump())