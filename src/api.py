import os
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class PredictRequest(BaseModel):
    text: str = Field(..., description="Input text to analyze")


class PredictResponse(BaseModel):
    sentiment: str = Field(..., description="Predicted sentiment label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score for the prediction")


def _get_device() -> torch.device:
    device_pref = os.getenv("DEVICE", "cpu").lower()
    if device_pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _load_artifacts(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    return tokenizer, model


app = FastAPI(title="Sentiment Analysis API", version="1.0.0")

TOKENIZER = None
MODEL = None
DEVICE: Optional[torch.device] = None
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "256"))


@app.on_event("startup")
def _startup() -> None:
    global TOKENIZER, MODEL, DEVICE
    model_path = os.getenv("MODEL_PATH", "/app/model_output")
    DEVICE = _get_device()

    try:
        TOKENIZER, MODEL = _load_artifacts(model_path)
        MODEL.to(DEVICE)
    except Exception as e:
        # Keep the server up so /health can still respond; /predict will return 503.
        TOKENIZER, MODEL = None, None
        print(f"[startup] Failed to load model artifacts from {model_path}: {e}")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="Field 'text' must be a non-empty string.")

    if TOKENIZER is None or MODEL is None or DEVICE is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Train the model to populate model_output/ and rebuild the API image.",
        )

    inputs = TOKENIZER(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        logits = MODEL(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

    pred_idx = int(probs.argmax())
    sentiment = "negative" if pred_idx == 0 else "positive"
    confidence = float(probs[pred_idx])

    return {"sentiment": sentiment, "confidence": confidence}
