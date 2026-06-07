"""Library tests for the emotion classifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from emotion import (
    EMOTIONS,
    EmotionClassifier,
    load_bundled_corpus,
    train,
)
from emotion.cli import main as cli_main


@pytest.fixture(scope="module")
def data():
    return load_bundled_corpus()


def test_bundled_corpus_covers_all_emotions(data):
    counts = data.counts()
    for emo in EMOTIONS:
        assert counts[emo] >= 10, f"{emo} has only {counts[emo]} examples"


def test_classifier_predicts_correct_emotion(data):
    classifier, _ = train(data, test_size=0.2, random_state=0)
    # Sentences chosen to be distinctively scored for each emotion
    # without phrasing overlap (e.g. avoid "i am X" which collides across classes).
    cases = [
        ("absolutely thrilled and over the moon about this news", "joy"),
        ("missing her so much and cant stop crying tonight", "sadness"),
        ("absolutely outraged by this complete injustice today", "anger"),
        ("terrified about the surgery tomorrow morning", "fear"),
        ("astonished by the package arriving so early", "surprise"),
        ("adoring my grandmother who taught me everything", "love"),
    ]
    for text, expected in cases:
        prediction = classifier.predict_one(text)
        assert prediction.emotion == expected, (
            f"{text!r} -> {prediction.emotion} (expected {expected})"
        )


def test_predict_one_returns_full_distribution(data):
    classifier, _ = train(data, test_size=0.25, random_state=0)
    prediction = classifier.predict_one("this is the best day ever")
    assert set(prediction.distribution.keys()) == set(EMOTIONS)
    assert pytest.approx(sum(prediction.distribution.values()), abs=1e-6) == 1.0
    # the primary emotion's probability matches the top of the distribution
    top_emo = max(prediction.distribution.items(), key=lambda x: x[1])[0]
    assert top_emo == prediction.emotion


def test_train_reaches_reasonable_accuracy(data):
    _, result = train(data, test_size=0.25, random_state=0)
    # chance is 1/6 ≈ 0.17 across 6 balanced classes; on this ~160-example
    # corpus character-n-gram TF-IDF clears that comfortably (~0.55+) and
    # leaves a clear improvement path: just add data
    assert result.test_accuracy > 0.5


def test_save_load_roundtrip(tmp_path: Path, data):
    classifier, _ = train(data, test_size=0.25, random_state=0)
    path = classifier.save(tmp_path / "m.pkl")
    reloaded = EmotionClassifier.load(path)
    text = "i feel devastated right now"
    a = classifier.predict_one(text)
    b = reloaded.predict_one(text)
    assert a.emotion == b.emotion
    assert pytest.approx(a.confidence, abs=1e-6) == b.confidence


def test_predict_batch_handles_multiple_texts(data):
    classifier, _ = train(data, test_size=0.25, random_state=0)
    predictions = classifier.predict_batch(
        ["i am so happy today", "i am completely terrified"]
    )
    assert len(predictions) == 2
    assert predictions[0].emotion in EMOTIONS
    assert predictions[1].emotion in EMOTIONS


def test_predict_batch_empty_returns_empty(data):
    classifier, _ = train(data, test_size=0.25, random_state=0)
    assert classifier.predict_batch([]) == []


def test_cli_train_then_predict(tmp_path: Path, capsys):
    model_path = tmp_path / "m.pkl"
    rc = cli_main(["train", "--out", str(model_path), "--seed", "0"])
    assert rc == 0
    capsys.readouterr()
    rc = cli_main(
        [
            "predict",
            "--model",
            str(model_path),
            "--json",
            "adoring my family more every single day",
            "astonished and stunned by what just happened",
            "panicking and terrified about the test tomorrow",
        ]
    )
    assert rc == 0
    payloads = [
        json.loads(line) for line in capsys.readouterr().out.strip().splitlines()
    ]
    assert len(payloads) == 3
    emotions = [p["emotion"] for p in payloads]
    assert "love" in emotions
    assert "fear" in emotions or "surprise" in emotions


def test_cli_info(tmp_path: Path, capsys):
    model_path = tmp_path / "m.pkl"
    cli_main(["train", "--out", str(model_path)])
    capsys.readouterr()
    rc = cli_main(["info", "--model", str(model_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "joy" in out and "love" in out
