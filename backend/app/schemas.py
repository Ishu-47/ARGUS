from pydantic import BaseModel, Field, ConfigDict


class TransactionRequest(BaseModel):
    
    features: dict[str, float]


class PredictionResponse(BaseModel):
    prediction: str
    fraud_probability: float
    risk_level: str
    threshold: float
    model_name: str
    explanations: list[dict] = Field(default_factory=list)


class BatchPredictionResponse(BaseModel):
    total: int
    fraud_count: int
    legitimate_count: int
    results: list[PredictionResponse]
