from functools import lru_cache
import joblib
from fastapi import FastAPI, HTTPException
from src.api.schemas.delay import PredictRequest
from src.data.ingestion import load_events
from src.models.delay.predict import predict

app = FastAPI(title="Railway Delay API")

@lru_cache
def resources():
    return joblib.load("artifacts/delay.joblib"), load_events()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict_delay(req: PredictRequest):
    bundle, events = resources()
    try:
        return predict(bundle, events, **req.model_dump())
    except KeyError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))
