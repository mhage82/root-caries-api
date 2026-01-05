from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import json
import numpy as np
import os

app = FastAPI(title="Root Caries Risk API")

# --- CORS (allow your website to call the API) ---
# Replace with your real domain if you want to restrict further
ALLOWED_ORIGINS = [
    "https://www.thinkandinvent.com",
    "https://thinkandinvent.com",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

# --- Load model + metadata ---
MODEL_PATH = os.path.join("model", "root_caries_logreg.joblib")
META_PATH = os.path.join("model", "metadata.json")

model = joblib.load(MODEL_PATH)
with open(META_PATH, "r", encoding="utf-8") as f:
    meta = json.load(f)

FEATURE_ORDER = meta["feature_order"]
THRESHOLD = float(meta["threshold"])


class PredictRequest(BaseModel):
    age: int
    is_female: bool
    smoker: bool
    missing_teeth: int
    filled_teeth: int
    income_poverty_ratio: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: PredictRequest):
    input_dict = {
        "age": data.age,
        "is_female": int(data.is_female),
        "smoker": int(data.smoker),
        "missing_teeth": data.missing_teeth,
        "filled_teeth": data.filled_teeth,
        "income_poverty_ratio": data.income_poverty_ratio,
    }

    X = np.array([[input_dict[f] for f in FEATURE_ORDER]], dtype=float)
    prob = float(model.predict_proba(X)[0, 1])

    return {
        "probability": round(prob, 6),
        "threshold": THRESHOLD,
        "above_threshold": prob >= THRESHOLD,
    }
