from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score


TRACKED_LABELS = [
    "<None>",
    "<Revoicing>",
    "<Getting Student to Relate>",
    "<Restating>",
    "<Press for Reasoning>",
]


def safe_label_key(label: str) -> str:
    return label.strip("<>").lower().replace(" ", "_").replace("-", "_")


def metric_row(model: str, split: str, y_true, y_pred, **extra) -> dict:
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    row = {
        "model": model,
        "split": split,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        **extra,
    }
    for label in TRACKED_LABELS:
        values = report.get(label)
        row[f"f1_{safe_label_key(label)}"] = (
            None if values is None else values["f1-score"]
        )
        row[f"support_{safe_label_key(label)}"] = (
            0 if values is None else int(values["support"])
        )
    return row


def per_class_table(y_true, y_pred) -> pd.DataFrame:
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    rows = []
    for label, values in report.items():
        if label in {"accuracy", "macro avg", "weighted avg"}:
            continue
        rows.append(
            {
                "label": label,
                "precision": values["precision"],
                "recall": values["recall"],
                "f1": values["f1-score"],
                "support": int(values["support"]),
            }
        )
    return pd.DataFrame(rows).sort_values("f1")


def top_confusions(frame: pd.DataFrame, predictions, n: int = 15) -> pd.DataFrame:
    errors = frame[["label"]].copy()
    errors["predicted_label"] = predictions
    errors = errors[errors["label"] != errors["predicted_label"]]
    return (
        errors.groupby(["label", "predicted_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(n)
    )


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

