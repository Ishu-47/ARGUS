from pydantic import BaseModel, Field
from typing import Any


class TransactionRequest(BaseModel):
    Time: float = Field(ge=0)
    Amount: float = Field(ge=0)

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

class PredictionResponse(BaseModel):
    prediction: str
    fraud_probability: float
    risk_level: str
    threshold: float
    model_name: str
    explanations: list[dict[str, Any]] = []

class BatchPredictionResponse(BaseModel):
    total: int
    fraud_count: int
    legitimate_count: int
    results: list[PredictionResponse]