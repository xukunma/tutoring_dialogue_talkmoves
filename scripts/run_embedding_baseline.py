from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from talkmoves.data import (  # noqa: E402
    assert_no_intervention_overlap,
    build_labeled_tutor_frame,
    load_anchored_dialogues,
    split_by_intervention,
)
from talkmoves.evaluation import metric_row, per_class_table, top_confusions  # noqa: E402
from talkmoves.features import build_embedding_classifier, encode_sentence_transformer  # noqa: E402


C_VALUES = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
CLASSIFIERS = ["logistic_regression", "linear_svc"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen SentenceTransformer embedding baselines."
    )
    parser.add_argument("--output-dir", default="outputs", help="Directory for aggregate metrics.")
    parser.add_argument(
        "--model-name",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model name.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Only evaluate dev. Test is a sanity check, not a tuning target.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    messages = load_anchored_dialogues()
    frame = build_labeled_tutor_frame(messages)
    splits = split_by_intervention(frame)
    assert_no_intervention_overlap(splits)

    X_train = encode_sentence_transformer(
        splits.train["embedding_input"],
        model_name=args.model_name,
        batch_size=args.batch_size,
    )
    X_dev = encode_sentence_transformer(
        splits.dev["embedding_input"],
        model_name=args.model_name,
        batch_size=args.batch_size,
    )
    y_train = splits.train["label"].to_numpy()
    y_dev = splits.dev["label"].to_numpy()

    rows = []
    models = {}
    dev_predictions = {}

    for classifier in CLASSIFIERS:
        for C in C_VALUES:
            model_name = f"all-MiniLM-L6-v2_previous_tutor_{classifier}_C{C}"
            model = build_embedding_classifier(classifier=classifier, C=C)
            model.fit(X_train, y_train)
            pred = model.predict(X_dev)
            rows.append(
                metric_row(
                    model=model_name,
                    split="dev",
                    y_true=y_dev,
                    y_pred=pred,
                    C=C,
                    representation="sentence_transformer_previous_tutor",
                    classifier=classifier,
                )
            )
            models[model_name] = model
            dev_predictions[model_name] = pred

    leaderboard = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    leaderboard.to_csv(output_dir / "embedding_dev_leaderboard.csv", index=False)

    best = leaderboard.iloc[0]
    best_name = best["model"]
    best_dev_pred = dev_predictions[best_name]
    per_class_table(y_dev, best_dev_pred).to_csv(
        output_dir / "embedding_best_dev_per_class.csv",
        index=False,
    )
    top_confusions(splits.dev, best_dev_pred).to_csv(
        output_dir / "embedding_best_dev_top_confusions.csv",
        index=False,
    )

    if not args.skip_test:
        X_test = encode_sentence_transformer(
            splits.test["embedding_input"],
            model_name=args.model_name,
            batch_size=args.batch_size,
        )
        y_test = splits.test["label"].to_numpy()
        test_pred = models[best_name].predict(X_test)
        test_metrics = pd.DataFrame(
            [
                metric_row(
                    model=best_name,
                    split="test_sanity",
                    y_true=y_test,
                    y_pred=test_pred,
                    C=float(best["C"]),
                    representation="sentence_transformer_previous_tutor",
                    classifier=best["classifier"],
                )
            ]
        )
        test_metrics.to_csv(output_dir / "embedding_test_sanity_metrics.csv", index=False)

    print(leaderboard.to_string(index=False))
    print(f"\nBest embedding dev model: {best_name}")
    print(f"Wrote aggregate outputs to {output_dir}")


if __name__ == "__main__":
    main()

