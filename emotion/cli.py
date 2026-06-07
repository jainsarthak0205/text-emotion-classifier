"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import EMOTIONS, load_bundled_corpus
from .model import EmotionClassifier
from .training import train


def _cmd_train(args: argparse.Namespace) -> int:
    data = load_bundled_corpus()
    print(f"dataset: {len(data)} examples  counts={data.counts()}")
    classifier, result = train(
        data, test_size=args.test_size, random_state=args.seed, verbose=True
    )
    out = Path(args.out)
    classifier.save(out)
    print(f"\nsaved classifier to {out}  (test_accuracy={result.test_accuracy:.4f})")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    classifier = EmotionClassifier.load(args.model)
    texts = args.text or [line.strip() for line in sys.stdin if line.strip()]
    if not texts:
        print("provide text args or pipe via stdin", file=sys.stderr)
        return 2
    predictions = classifier.predict_batch(texts)
    for text, prediction in zip(texts, predictions):
        if args.json:
            print(
                json.dumps(
                    {
                        "text": text,
                        "emotion": prediction.emotion,
                        "confidence": round(prediction.confidence, 4),
                        "distribution": {k: round(v, 4) for k, v in prediction.distribution.items()},
                    }
                )
            )
        else:
            ordered = sorted(prediction.distribution.items(), key=lambda x: -x[1])[:3]
            top3 = ", ".join(f"{emo}={p:.2f}" for emo, p in ordered)
            print(f"[{prediction.emotion:8s} {prediction.confidence:.2%}]  {text}    [top3: {top3}]")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    classifier = EmotionClassifier.load(args.model)
    print(f"model:    {args.model}")
    print(f"emotions: {EMOTIONS}")
    print(f"classes available in trained model: {classifier.classes_}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="emotion",
        description="Text emotion classification across joy/sadness/anger/fear/surprise/love.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("train", help="train on the bundled corpus and persist")
    p_tr.add_argument("--out", default="emotion.pkl")
    p_tr.add_argument("--test-size", type=float, default=0.25)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.set_defaults(func=_cmd_train)

    p_pr = sub.add_parser("predict", help="classify one or more texts")
    p_pr.add_argument("--model", default="emotion.pkl")
    p_pr.add_argument("--json", action="store_true")
    p_pr.add_argument("text", nargs="*")
    p_pr.set_defaults(func=_cmd_predict)

    p_in = sub.add_parser("info", help="describe a saved classifier")
    p_in.add_argument("--model", default="emotion.pkl")
    p_in.set_defaults(func=_cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
