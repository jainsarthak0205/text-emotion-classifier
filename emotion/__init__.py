"""emotion — text emotion classification across six emotions."""

from .dataset import load_bundled_corpus, EmotionDataset, EMOTIONS
from .model import EmotionClassifier, ClassifierConfig, Prediction
from .training import train, evaluate, TrainResult

__all__ = [
    "load_bundled_corpus",
    "EmotionDataset",
    "EMOTIONS",
    "EmotionClassifier",
    "ClassifierConfig",
    "Prediction",
    "train",
    "evaluate",
    "TrainResult",
]
__version__ = "0.1.0"
