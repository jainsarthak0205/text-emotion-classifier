"""TF-IDF + calibrated linear SVC emotion classifier with persistence."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


@dataclass
class ClassifierConfig:
    analyzer: str = "char_wb"
    ngram_range: tuple[int, int] = (3, 5)
    min_df: int = 1
    max_features: int | None = 30_000
    C: float = 4.0
    random_state: int = 0


@dataclass
class Prediction:
    emotion: str
    confidence: float
    distribution: dict[str, float]  # all emotions -> probability


class EmotionClassifier:
    """TF-IDF (word 1-2 grams) + multinomial logistic regression.

    LogisticRegression natively produces well-calibrated multinomial
    probabilities — no extra calibration wrapper needed, which matters
    on small corpora where an internal CV would shred the training set.
    """

    def __init__(self, config: ClassifierConfig | None = None) -> None:
        self.config = config or ClassifierConfig()
        self.pipeline: Pipeline = self._build()
        self.classes_: list[str] = []

    def _build(self) -> Pipeline:
        return Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer=self.config.analyzer,
                        lowercase=True,
                        ngram_range=self.config.ngram_range,
                        min_df=self.config.min_df,
                        max_features=self.config.max_features,
                        sublinear_tf=True,
                        strip_accents="unicode",
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=self.config.C,
                        max_iter=2000,
                        random_state=self.config.random_state,
                        class_weight="balanced",
                    ),
                ),
            ]
        )

    def fit(self, texts: list[str], labels: list[str]) -> "EmotionClassifier":
        self.pipeline.fit(list(texts), list(labels))
        self.classes_ = list(self.pipeline.named_steps["clf"].classes_)
        return self

    def predict_proba(self, texts) -> np.ndarray:
        items = [texts] if isinstance(texts, str) else list(texts)
        return np.asarray(self.pipeline.predict_proba(items), dtype=float)

    def predict_one(self, text: str) -> Prediction:
        probs = self.predict_proba([text])[0]
        idx = int(np.argmax(probs))
        return Prediction(
            emotion=self.classes_[idx],
            confidence=float(probs[idx]),
            distribution={self.classes_[i]: float(probs[i]) for i in range(len(self.classes_))},
        )

    def predict_batch(self, texts: Iterable[str]) -> list[Prediction]:
        items = list(texts)
        if not items:
            return []
        probs = self.predict_proba(items)
        out: list[Prediction] = []
        for row in probs:
            idx = int(np.argmax(row))
            out.append(
                Prediction(
                    emotion=self.classes_[idx],
                    confidence=float(row[idx]),
                    distribution={self.classes_[i]: float(row[i]) for i in range(len(self.classes_))},
                )
            )
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "pipeline": self.pipeline,
                    "config": self.config.__dict__,
                    "classes": self.classes_,
                },
                f,
            )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "EmotionClassifier":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        config = ClassifierConfig(**payload["config"])
        model = cls(config)
        model.pipeline = payload["pipeline"]
        model.classes_ = list(payload["classes"])
        return model
