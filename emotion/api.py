"""FastAPI service for the emotion classifier."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .dataset import EMOTIONS, load_bundled_corpus
from .model import EmotionClassifier
from .training import train

_DEFAULT_MODEL_PATH = os.environ.get("EMOTION_MODEL_PATH", "emotion.pkl")

app = FastAPI(
    title="text-emotion-classifier",
    version="0.1.0",
    description="Text emotion classification across joy/sadness/anger/fear/surprise/love.",
)

_classifier: Optional[EmotionClassifier] = None


def _get_classifier() -> EmotionClassifier:
    global _classifier
    if _classifier is None:
        path = Path(_DEFAULT_MODEL_PATH)
        if not path.exists():
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Classifier not found at {path}. Call POST /train first or set "
                    "EMOTION_MODEL_PATH and mount the model."
                ),
            )
        _classifier = EmotionClassifier.load(path)
    return _classifier


class TrainRequest(BaseModel):
    test_size: float = Field(default=0.25, ge=0.05, le=0.5)
    seed: int = Field(default=0)
    save_to: Optional[str] = None


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1)


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=512)


class PredictResponse(BaseModel):
    text: str
    emotion: str
    confidence: float
    distribution: dict[str, float]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, object]:
    path = Path(_DEFAULT_MODEL_PATH)
    body: dict[str, object] = {
        "emotions": list(EMOTIONS),
        "model_path": str(path),
    }
    if not path.exists():
        body["loaded"] = False
        return body
    classifier = _get_classifier()
    body["loaded"] = True
    body["classes"] = classifier.classes_
    return body


@app.post("/train")
def train_endpoint(body: TrainRequest) -> dict[str, object]:
    global _classifier
    data = load_bundled_corpus()
    classifier, result = train(data, test_size=body.test_size, random_state=body.seed)
    path = Path(body.save_to) if body.save_to else Path(_DEFAULT_MODEL_PATH)
    classifier.save(path)
    _classifier = classifier
    return {
        "saved_to": str(path),
        "test_accuracy": result.test_accuracy,
        "per_emotion_accuracy": result.per_emotion_accuracy or {},
    }


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest) -> PredictResponse:
    classifier = _get_classifier()
    p = classifier.predict_one(body.text)
    return PredictResponse(
        text=body.text,
        emotion=p.emotion,
        confidence=p.confidence,
        distribution=p.distribution,
    )


@app.post("/predict/batch")
def predict_batch(body: BatchPredictRequest) -> dict[str, list[PredictResponse]]:
    classifier = _get_classifier()
    preds = classifier.predict_batch(body.texts)
    results = [
        PredictResponse(
            text=text,
            emotion=p.emotion,
            confidence=p.confidence,
            distribution=p.distribution,
        )
        for text, p in zip(body.texts, preds)
    ]
    return {"results": results}
