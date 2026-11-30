# Argus — Explainable Credit Card Fraud Detection

Argus is a machine learning-powered credit card fraud detection system that identifies potentially fraudulent transactions using a tuned Random Forest classifier. It provides real-time transaction analysis, batch CSV screening, fraud probability estimation, and model explainability through SHAP.

The project focuses on building an end-to-end ML application, from exploratory data analysis and handling class imbalance to model evaluation, API development, and an interactive React dashboard.

## Features

- **Fraud Detection:** Classifies transactions as legitimate or fraudulent using a tuned Random Forest model.
- **Fraud Probability:** Provides a probability score for every analyzed transaction.
- **Risk Assessment:** Categorizes transactions into LOW, MEDIUM, and HIGH risk levels.
- **Batch CSV Analysis:** Uploads CSV files to analyze multiple transactions in a single request.
- **Explainable Predictions:** Uses SHAP to understand the contribution of individual features to model predictions.
- **Interactive Dashboard:** Provides a React-based interface for transaction analysis and visualization.
- **REST API:** Uses FastAPI to expose prediction, health-check, feature information, and CSV analysis endpoints.

## Tech Stack

| Component | Technologies |
|---|---|
| Frontend | React, Vite, JavaScript, CSS |
| Backend | Python, FastAPI |
| Machine Learning | Scikit-learn, NumPy, Pandas |
| Model Explainability | SHAP |
| Model Persistence | Joblib |
| Data Visualization | Matplotlib, Seaborn |
| Data Processing | Imbalanced-learn |

## Machine Learning Approach

The project uses the Credit Card Fraud Detection dataset, containing 284,807 transactions, of which only 492 are fraudulent.

The dataset is highly imbalanced, making accuracy alone an unreliable evaluation metric.

The ML workflow includes:

1. Exploratory Data Analysis (EDA) to understand transaction distributions, feature relationships, and class imbalance.
2. Data preprocessing and train-test splitting using stratification.
3. Experimentation with class-weighted Logistic Regression and SMOTE to address class imbalance.
4. Training and hyperparameter tuning of a Random Forest classifier.
5. Evaluation using precision, recall, F1-score, ROC-AUC, and PR-AUC.
6. Classification threshold selection using validation data.
7. Model explainability using SHAP.

## Model Performance

The final tuned Random Forest model achieved the following results on the held-out test set:

| Metric | Score |
|---|---:|
| Accuracy | 99.95% |
| Precision | 89.16% |
| Recall | 77.89% |
| F1-Score | 83.15% |
| ROC-AUC | 92.37% |
| PR-AUC | 80.67% |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,642 | 9 |
| Actual Fraud | 21 | 74 |

The model successfully identified 74 out of 95 fraudulent transactions while generating only 9 false positive predictions.

The classification threshold was selected using validation data rather than relying on the default 0.5 threshold.

## Project Structure

```text
Argus/
│
├── ml/
│   ├── data/
│   ├── models/
│   │   └── fraud_model.joblib
│   ├── notebooks/
│   │   └── fraud_analysis.ipynb
│   └── src/
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── schemas.py
│   │   └── model_service.py
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── index.html
│
└── README.md
```

## Running Locally

### Prerequisites

- Python
- Node.js and npm

### 1. Clone the repository

```bash
git clone https://github.com/Ishu-47/Argus.git
cd Argus
```

### 2. Start the Backend

```bash
cd backend

python -m venv venv
```

Activate the virtual environment:

**Windows:**

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start FastAPI:

```bash
uvicorn app.main:app --reload
```

Backend runs at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 3. Start the Frontend

Open another terminal:

```bash
cd frontend

npm install
npm run dev
```

Open the local URL displayed by Vite in your terminal.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API status and model information |
| GET | `/api/health` | Backend health check |
| GET | `/api/features` | Returns required model features |
| POST | `/api/predict` | Predicts an individual transaction |
| POST | `/api/predict/csv` | Performs batch CSV analysis |

## Dataset

The project uses the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

Dataset characteristics:

- 284,807 transactions.
- 492 fraudulent transactions.
- 284,315 legitimate transactions.
- 30 input features.
- 1 target variable: `Class`.

The features `V1` through `V28` are anonymized PCA-transformed features. `Time` represents elapsed time, and `Amount` represents the transaction amount.

## Key Learnings

- Handling highly imbalanced classification problems.
- Understanding the precision-recall trade-off in fraud detection.
- Applying SMOTE and class weighting.
- Hyperparameter tuning and classification threshold optimization.
- Evaluating classification models beyond accuracy.
- Integrating machine learning models with FastAPI.
- Building batch inference pipelines.
- Applying SHAP for model interpretability.
- Connecting a machine learning backend with a React frontend.

## Disclaimer

Argus is an educational and portfolio project developed for demonstrating machine learning, explainable AI, and full-stack integration. Its predictions should not be treated as definitive financial or fraud decisions.