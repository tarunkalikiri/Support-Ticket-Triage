from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import time
import numpy as np

app = FastAPI()
model = joblib.load("model.pkl")

class Ticket(BaseModel):
    subject: str
    description: str

@app.post("/predict")
def predict(ticket: Ticket):
    start = time.time()

    text = ticket.subject + " " + ticket.description

    probs = model.predict_proba([text])[0]
    idx = probs.argmax()

    category = model.classes_[idx]
    confidence = round(float(probs[idx]), 2)
    latency = round((time.time() - start) * 1000, 2)

    return {
        "category": category,
        "confidence": confidence,
        "latency_ms": latency
    }
