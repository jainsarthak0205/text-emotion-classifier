"""FastAPI tests for the emotion classifier."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from emotion import api as api_module
from emotion.dataset import EMOTIONS


@pytest.fixture
def client(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(api_module, "_classifier", None)
    monkeypatch.setattr(api_module, "_DEFAULT_MODEL_PATH", str(tmp_path / "m.pkl"))
    return TestClient(api_module.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_info_before_training(client):
    body = client.get("/info").json()
    assert body["loaded"] is False
    assert set(body["emotions"]) == set(EMOTIONS)


def test_predict_without_model_returns_409(client):
    r = client.post("/predict", json={"text": "hello"})
    assert r.status_code == 409


def test_train_then_predict_routes_to_emotion(client):
    r = client.post("/train", json={"test_size": 0.25, "seed": 0})
    assert r.status_code == 200
    body = r.json()
    assert body["test_accuracy"] > 0.5

    r = client.post(
        "/predict",
        json={"text": "absolutely thrilled and over the moon today"},
    )
    assert r.status_code == 200
    payload = r.json()
    assert payload["emotion"] == "joy"
    assert payload["confidence"] > 0.2
    assert pytest.approx(sum(payload["distribution"].values()), abs=1e-6) == 1.0


def test_predict_batch(client):
    client.post("/train", json={"test_size": 0.25, "seed": 0})
    r = client.post(
        "/predict/batch",
        json={
            "texts": [
                "adoring my partner more than ever today",
                "outraged and disgusted by this whole situation",
                "heartbroken and weeping over the news",
            ]
        },
    )
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) == 3
    emotions = [r["emotion"] for r in results]
    assert "love" in emotions
    assert "anger" in emotions
    assert "sadness" in emotions


def test_predict_rejects_empty_text(client):
    client.post("/train", json={"test_size": 0.25, "seed": 0})
    r = client.post("/predict", json={"text": ""})
    assert r.status_code == 422


def test_info_after_train(client):
    client.post("/train", json={"test_size": 0.25, "seed": 0})
    body = client.get("/info").json()
    assert body["loaded"] is True
    assert set(body["classes"]) == set(EMOTIONS)
