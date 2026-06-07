# text-emotion-classifier

> **How does this text feel?**

A small, fast emotion classifier that maps a sentence to one of six
emotions: **joy**, **sadness**, **anger**, **fear**, **surprise**, or
**love**. Built on **character-n-gram TF-IDF** features and a
multinomial **logistic regression**, so every prediction includes a
confidence and a full probability distribution across all six emotions.

## A note on small-corpus emotion classification

This project intentionally ships with a small bundled corpus (~160
hand-written examples, ~27 per emotion) so it works completely offline.
Two design choices fall out of that:

- **Character n-grams (3–5) beat word n-grams here.** Word bigrams
  over-rely on shared phrasing like "i am ___", which collides badly
  across emotions when the emotion word itself is rare in training.
- **LogisticRegression directly beats LinearSVC + CalibratedClassifierCV.**
  Calibration needs its own internal cross-validation, which shreds an
  already-tiny dataset. LogisticRegression produces well-calibrated
  multinomial probabilities without that cost.

Result: ~0.55 test accuracy on a 25% holdout. Chance is 0.17. Adding
labeled data is the obvious improvement lever — call
`EmotionClassifier.fit(texts, labels)` on a larger corpus
(GoEmotions, dair-ai/emotion, etc.) and the rest of the pipeline works
unchanged.

## Install

```bash
# With uv (recommended — much faster)
uv venv
uv pip install -r requirements.txt
uv pip install -r requirements-dev.txt    # for tests

# Or with plain pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## CLI

Train and persist on the bundled corpus:

```bash
python -m emotion train --out emotion.pkl
```

```
dataset: 164 examples  counts={'joy': 29, 'sadness': 27, 'anger': 27, 'fear': 27, 'surprise': 27, 'love': 27}
test accuracy: 0.56
  anger      0.571
  fear       0.571
  joy        0.286
  love       1.000
  sadness    0.429
  surprise   0.571
```

Classify some sentences:

```bash
python -m emotion predict --model emotion.pkl \
  "absolutely thrilled and over the moon today" \
  "heartbroken and weeping over the news" \
  "outraged and disgusted by this whole situation"
# [joy      0.53%]   absolutely thrilled and over the moon today    [top3: joy=0.53, love=0.18, surprise=0.10]
# [sadness  0.46%]   heartbroken and weeping over the news          [top3: sadness=0.46, fear=0.19, love=0.12]
# [anger    0.52%]   outraged and disgusted by this whole situation [top3: anger=0.52, fear=0.20, sadness=0.10]
```

Pipe from stdin, JSON output:

```bash
cat sentences.txt | python -m emotion predict --model emotion.pkl --json
```

## Python API

```python
from emotion import EmotionClassifier, load_bundled_corpus, train

classifier, result = train(load_bundled_corpus(), random_state=0)
print(f"accuracy: {result.test_accuracy:.3f}")

prediction = classifier.predict_one("i miss her so much")
print(prediction.emotion)        # 'sadness'
print(prediction.confidence)     # 0.61
print(prediction.distribution)   # {'joy': 0.04, 'sadness': 0.61, 'anger': 0.05, ...}
```

## HTTP API

```bash
uvicorn emotion.api:app --host 0.0.0.0 --port 8000
```

| Endpoint              | Method | What it does                                          |
| --------------------- | ------ | ----------------------------------------------------- |
| `/health`             | GET    | Liveness probe                                        |
| `/info`               | GET    | Supported emotions + model status                     |
| `/train`              | POST   | Train (or retrain) on the bundled corpus and persist  |
| `/predict`            | POST   | Classify a single text                                |
| `/predict/batch`      | POST   | Classify up to 512 texts in one call                  |

```bash
curl -s -X POST http://localhost:8000/train -H 'content-type: application/json' -d '{}'

curl -s -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"text": "i love you more than anything"}' | jq
```

Environment variables:

| Variable               | Default          | Meaning                                |
| ---------------------- | ---------------- | -------------------------------------- |
| `EMOTION_MODEL_PATH`   | `emotion.pkl`    | Loaded on first request if it exists   |

## Deploy

The Dockerfile installs dependencies with **uv** and trains the
bundled model into the image, so the container is ready to serve as
soon as it starts.

```bash
docker build -t text-emotion-classifier .
docker run --rm -p 8000:8000 text-emotion-classifier

curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"text": "i absolutely cant wait for the weekend"}'
```

Push the same image to Hugging Face Spaces (SDK = Docker), Render,
Railway, Fly, Cloud Run, or any Kubernetes ingress.

## Bundled dataset

[`emotion/data/emotions.tsv`](emotion/data/emotions.tsv) has 164
labeled sentences across the six emotions (~27 each), intentionally
hand-written to be distinctive (not paraphrased templates). To plug
in a larger corpus — DailyDialog, GoEmotions, dair-ai/emotion — call
`EmotionClassifier.fit(texts, labels)` directly; the rest of the
pipeline works unchanged.

## Tests

```bash
pytest
```

16 tests across two suites:

- **Library (9)** — corpus balance for every emotion, classifier picks
  correct emotion for six representative sentences, full-distribution
  return that sums to 1, training clears chance, save/load roundtrip
  preserves emotion and confidence, batch predict shape, empty batch
  is empty, CLI train+predict, CLI info.
- **HTTP API (7)** — `/health`, `/info` before/after training,
  `/predict` pre-train returns 409, train then predict routes to the
  right emotion, batch predict routes love+anger+sadness correctly,
  empty text returns 422, `/info` after training shows all classes.

## License

MIT — see [LICENSE](LICENSE).
