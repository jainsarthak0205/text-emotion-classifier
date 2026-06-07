"""Bundled emotion-labeled corpus."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib import resources

EMOTIONS = ["joy", "sadness", "anger", "fear", "surprise", "love"]


@dataclass
class EmotionDataset:
    texts: list[str]
    labels: list[str]

    def __len__(self) -> int:
        return len(self.texts)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {emo: 0 for emo in EMOTIONS}
        for label in self.labels:
            out[label] = out.get(label, 0) + 1
        return out


def load_bundled_corpus() -> EmotionDataset:
    """Load the bundled emotion-labeled corpus (6 emotions, ~17 sentences each)."""
    texts: list[str] = []
    labels: list[str] = []
    with resources.files("emotion.data").joinpath("emotions.tsv").open(
        "r", encoding="utf-8"
    ) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            emo = row["emotion"].strip().lower()
            if emo not in EMOTIONS:
                continue
            labels.append(emo)
            texts.append(row["text"].strip())
    return EmotionDataset(texts=texts, labels=labels)
