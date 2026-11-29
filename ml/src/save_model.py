import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

best_model = joblib.load(MODEL_DIR / "best_rf.joblib")

best_threshold = 0.2098798397931969

artifacts = {
    "model": best_model,
    "model_name": "Tuned Random Forest",
    "threshold": best_threshold,
    "input_type": "unscaled",
    "feature_names": [
        "Time",
        *[f"V{i}" for i in range(1, 29)],
        "Amount"
    ]
}

output_path = MODEL_DIR / "fraud_model.joblib"

joblib.dump(artifacts, output_path)

print("Model saved:", output_path)
