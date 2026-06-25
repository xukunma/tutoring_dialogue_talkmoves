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
    label_support_table,
    load_anchored_dialogues,
    split_by_intervention,
)
from talkmoves.evaluation import (  # noqa: E402
    metric_row,
    per_class_table,
    top_confusions,
    write_json,
)
from talkmoves.features import build_tfidf_context_linear_svc  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the TF-IDF context + LinearSVC talk-move baseline."
    )
    parser.add_argument("--output-dir", default="outputs", help="Directory for aggregate metrics.")
    parser.add_argument("--C", type=float, default=0.1, help="LinearSVC regularization parameter.")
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

    model_name = f"tfidf_previous_tutor_numeric_linear_svc_C{args.C}"
    model = build_tfidf_context_linear_svc(C=args.C)
    model.fit(splits.train, splits.train["label"])

    dev_pred = model.predict(splits.dev)
    rows = [
        metric_row(
            model=model_name,
            split="dev",
            y_true=splits.dev["label"],
            y_pred=dev_pred,
            C=args.C,
            representation="tfidf_current_previous_numeric",
            classifier="LinearSVC",
        )
    ]

    per_class_table(splits.dev["label"], dev_pred).to_csv(
        output_dir / "tfidf_dev_per_class.csv",
        index=False,
    )
    top_confusions(splits.dev, dev_pred).to_csv(
        output_dir / "tfidf_dev_top_confusions.csv",
        index=False,
    )

    if not args.skip_test:
        test_pred = model.predict(splits.test)
        rows.append(
            metric_row(
                model=model_name,
                split="test_sanity",
                y_true=splits.test["label"],
                y_pred=test_pred,
                C=args.C,
                representation="tfidf_current_previous_numeric",
                classifier="LinearSVC",
            )
        )
        per_class_table(splits.test["label"], test_pred).to_csv(
            output_dir / "tfidf_test_sanity_per_class.csv",
            index=False,
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "tfidf_baseline_metrics.csv", index=False)
    write_json(
        output_dir / "tfidf_split_summary.json",
        {
            "rows": {
                "train": len(splits.train),
                "dev": len(splits.dev),
                "test": len(splits.test),
            },
            "interventions": {
                "train": len(splits.train_ids),
                "dev": len(splits.dev_ids),
                "test": len(splits.test_ids),
            },
        },
    )
    label_support_table(frame, splits).to_csv(output_dir / "label_support.csv", index=False)

    print(metrics.to_string(index=False))
    print(f"\nWrote aggregate outputs to {output_dir}")


if __name__ == "__main__":
    main()

