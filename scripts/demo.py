"""Train and classify a handful of test sentences."""

from __future__ import annotations

from emotion import EmotionClassifier, load_bundled_corpus, train


SAMPLES = [
    "i am thrilled and over the moon about this news",
    "i miss my dad so much sometimes the day just hurts",
    "i cant believe how rude the customer service was today",
    "the test results come back tomorrow and i am terrified",
    "i never expected to see her at the restaurant tonight",
    "you mean absolutely everything to me",
]


def main() -> None:
    data = load_bundled_corpus()
    classifier, result = train(data, test_size=0.25, random_state=0, verbose=True)
    print("\n=== Sample predictions ===")
    for text in SAMPLES:
        prediction = classifier.predict_one(text)
        ordered = sorted(prediction.distribution.items(), key=lambda x: -x[1])[:3]
        top3 = ", ".join(f"{emo}={p:.2f}" for emo, p in ordered)
        print(f"  [{prediction.emotion:8s} {prediction.confidence:.2%}]  {text}    [top3: {top3}]")


if __name__ == "__main__":
    main()
