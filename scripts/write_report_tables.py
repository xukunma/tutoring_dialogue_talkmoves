from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
REPORT_PATH = PROJECT_ROOT / "reports" / "results_summary.md"


def main() -> None:
    lines = [
        "# Results Summary",
        "",
        "This page summarizes aggregate experiment results only. It does not include raw dialogue text.",
        "",
    ]

    tfidf_path = OUTPUT_DIR / "tfidf_baseline_metrics.csv"
    if tfidf_path.exists():
        tfidf_metrics = pd.read_csv(tfidf_path)
        lines.extend(render_headline_section(tfidf_metrics))
        lines.extend(render_per_class_section())
        lines.extend(render_confusion_section())

    embedding_path = OUTPUT_DIR / "embedding_dev_leaderboard.csv"
    if embedding_path.exists():
        embedding = pd.read_csv(embedding_path)
        lines.extend(render_embedding_section(embedding))

    if not tfidf_path.exists() and not embedding_path.exists():
        raise SystemExit("No output tables found. Run a baseline script first.")

    REPORT_PATH.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_PATH.relative_to(PROJECT_ROOT)}")


def render_headline_section(metrics: pd.DataFrame) -> list[str]:
    compact = metrics[["split", "accuracy", "macro_f1", "weighted_f1"]].copy()
    compact["split"] = compact["split"].map(
        {
            "dev": "Dev",
            "test_sanity": "Test sanity",
        }
    ).fillna(compact["split"])
    compact = compact.rename(
        columns={
            "split": "Split",
            "accuracy": "Accuracy",
            "macro_f1": "Macro F1",
            "weighted_f1": "Weighted F1",
        }
    )

    return [
        "## Headline Result",
        "",
        "**Best reproducible baseline:** TF-IDF current tutor message + previous message + numeric structural features, trained with `LinearSVC(C=0.1, class_weight=\"balanced\")`.",
        "",
        dataframe_to_markdown(compact, float_digits=3),
        "",
        "The test split is reported as a sanity check, not as a model-selection target.",
        "",
    ]


def render_per_class_section() -> list[str]:
    dev_path = OUTPUT_DIR / "tfidf_dev_per_class.csv"
    test_path = OUTPUT_DIR / "tfidf_test_sanity_per_class.csv"
    if not dev_path.exists():
        return []

    dev = pd.read_csv(dev_path)[["label", "f1", "support"]].rename(
        columns={"label": "Label", "f1": "Dev F1", "support": "Dev n"}
    )

    if test_path.exists():
        test = pd.read_csv(test_path)[["label", "f1", "support"]].rename(
            columns={"label": "Label", "f1": "Test F1", "support": "Test n"}
        )
        table = dev.merge(test, on="Label", how="left")
    else:
        table = dev

    table = table.sort_values("Dev F1")
    return [
        "## Per-Class Performance",
        "",
        "The weakest labels are shown first. Low-support labels should be interpreted cautiously.",
        "",
        dataframe_to_markdown(table, float_digits=3),
        "",
    ]


def render_confusion_section() -> list[str]:
    path = OUTPUT_DIR / "tfidf_dev_top_confusions.csv"
    if not path.exists():
        return []

    confusions = pd.read_csv(path).head(8).rename(
        columns={
            "label": "True label",
            "predicted_label": "Predicted label",
            "count": "Count",
        }
    )
    return [
        "## Top Development-Set Confusions",
        "",
        "These aggregate counts point to the main label-boundary problems.",
        "",
        dataframe_to_markdown(confusions, float_digits=0),
        "",
    ]


def render_embedding_section(embedding: pd.DataFrame) -> list[str]:
    keep_columns = [
        "classifier",
        "C",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "f1_revoicing",
        "f1_getting_student_to_relate",
        "f1_restating",
    ]
    available = [column for column in keep_columns if column in embedding.columns]
    compact = embedding[available].head(6).copy()
    compact = compact.rename(
        columns={
            "classifier": "Classifier",
            "accuracy": "Accuracy",
            "macro_f1": "Macro F1",
            "weighted_f1": "Weighted F1",
            "f1_revoicing": "Revoicing F1",
            "f1_getting_student_to_relate": "Relate F1",
            "f1_restating": "Restating F1",
        }
    )
    return [
        "## Optional Frozen Embedding Baseline",
        "",
        "The embedding experiment is included as a negative result: frozen sentence embeddings did not outperform the TF-IDF context baseline.",
        "",
        dataframe_to_markdown(compact, float_digits=3),
        "",
    ]


def dataframe_to_markdown(table: pd.DataFrame, float_digits: int = 3) -> str:
    columns = list(table.columns)
    rows = [[format_value(value, float_digits=float_digits) for value in row] for row in table.to_numpy()]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def format_value(value, float_digits: int = 3) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.{float_digits}f}"
    text = str(value)
    if text.startswith("<") and text.endswith(">"):
        return f"`{text}`"
    return text.replace("|", "\\|")


if __name__ == "__main__":
    main()
