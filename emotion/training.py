"""Training + evaluation utilities."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from .dataset import EMOTIONS, EmotionDataset
from .model import ClassifierConfig, EmotionClassifier


@dataclass
class TrainResult:
    test_accuracy: float = float("nan")
    classification_report: str = ""
    per_emotion_accuracy: dict[str, float] | None = None


def evaluate(
    classifier: EmotionClassifier,
    texts: list[str],
    labels: list[str],
) -> TrainResult:
    preds = [p.emotion for p in classifier.predict_batch(texts)]
    acc = float(accuracy_score(labels, preds))
    per_emo: dict[str, float] = {}
    for emo in EMOTIONS:
        idx = [i for i, lab in enumerate(labels) if lab == emo]
        if not idx:
            continue
        correct = sum(1 for i in idx if preds[i] == emo)
        per_emo[emo] = correct / len(idx)
    report = classification_report(
        labels, preds, labels=EMOTIONS, digits=3, zero_division=0
    )
    return TrainResult(
        test_accuracy=acc,
        classification_report=report,
        per_emotion_accuracy=per_emo,
    )


def train(
    data: EmotionDataset,
    *,
    test_size: float = 0.25,
    random_state: int = 0,
    config: ClassifierConfig | None = None,
    verbose: bool = False,
) -> tuple[EmotionClassifier, TrainResult]:
    X_tr, X_te, y_tr, y_te = train_test_split(
        data.texts,
        data.labels,
        test_size=test_size,
        random_state=random_state,
        stratify=data.labels,
    )
    classifier = EmotionClassifier(config or ClassifierConfig()).fit(X_tr, y_tr)
    result = evaluate(classifier, X_te, y_te)
    if verbose:
        print(f"test accuracy: {result.test_accuracy:.4f}")
        if result.per_emotion_accuracy:
            for emo, acc in sorted(result.per_emotion_accuracy.items()):
                print(f"  {emo:10s} {acc:.3f}")
        print("\n" + result.classification_report)
    return classifier, result
