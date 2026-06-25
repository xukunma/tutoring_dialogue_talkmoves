from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split


DATASET_ID = "Eedi/Question-Anchored-Tutoring-Dialogues-2k"
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "char_len",
    "word_len",
    "question_mark_count",
    "contains_number",
    "contains_math_symbol",
    "message_position",
    "previous_is_tutor",
]


@dataclass(frozen=True)
class SplitFrames:
    train: pd.DataFrame
    dev: pd.DataFrame
    test: pd.DataFrame
    train_ids: set[int]
    dev_ids: set[int]
    test_ids: set[int]


def load_anchored_dialogues(dataset_id: str = DATASET_ID) -> pd.DataFrame:
    """Load QATD-2k anchored dialogues from Hugging Face."""
    dataset = load_dataset(dataset_id, "anchored-dialogues")
    messages = pd.concat(
        [
            split.to_pandas().assign(HFSplit=split_name)
            for split_name, split in dataset.items()
        ],
        ignore_index=True,
    )
    messages["MessageString"] = messages["MessageString"].fillna("").astype(str)
    return messages


def build_labeled_tutor_frame(messages: pd.DataFrame) -> pd.DataFrame:
    """Create the tutor-message classification frame without exporting raw text."""
    frame = messages.copy()
    frame["_row_order"] = np.arange(len(frame))

    ordered = frame.sort_values(["InterventionId", "MessageSequence"]).reset_index(drop=True)
    ordered["previous_message_text"] = (
        ordered.groupby("InterventionId")["MessageString"].shift(1).fillna("").astype(str)
    )
    ordered["previous_is_tutor"] = (
        ordered.groupby("InterventionId")["IsTutor"].shift(1).fillna(-1).astype(int)
    )

    frame = (
        ordered.sort_values("_row_order")
        .drop(columns=["_row_order"])
        .reset_index(drop=True)
    )

    tutor_frame = frame[
        (frame["IsTutor"] == 1)
        & frame["TalkMovePrediction"].notna()
        & frame["MessageString"].str.len().gt(0)
    ].copy()

    tutor_frame["text"] = tutor_frame["MessageString"].astype(str)
    tutor_frame["label"] = tutor_frame["TalkMovePrediction"].astype(str)
    tutor_frame["char_len"] = tutor_frame["text"].str.len()
    tutor_frame["word_len"] = tutor_frame["text"].str.split().str.len()
    tutor_frame["question_mark_count"] = tutor_frame["text"].str.count(r"\?")
    tutor_frame["contains_number"] = tutor_frame["text"].str.contains(r"\d").astype(int)
    tutor_frame["contains_math_symbol"] = (
        tutor_frame["text"].str.contains(r"[=+\-*/^<>]").astype(int)
    )
    tutor_frame["message_position"] = tutor_frame["MessageSequence"].astype(float)
    tutor_frame["embedding_input"] = tutor_frame.apply(_format_embedding_input, axis=1)

    return tutor_frame


def split_by_intervention(
    frame: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> SplitFrames:
    """Use a 60/20/20 split by InterventionId to reduce dialogue leakage."""
    unique_ids = pd.Series(frame["InterventionId"]).drop_duplicates()
    train_ids, temp_ids = train_test_split(
        unique_ids,
        test_size=0.40,
        random_state=random_state,
    )
    dev_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.50,
        random_state=random_state,
    )

    train_id_set = set(train_ids)
    dev_id_set = set(dev_ids)
    test_id_set = set(test_ids)

    return SplitFrames(
        train=frame[frame["InterventionId"].isin(train_id_set)].copy(),
        dev=frame[frame["InterventionId"].isin(dev_id_set)].copy(),
        test=frame[frame["InterventionId"].isin(test_id_set)].copy(),
        train_ids=train_id_set,
        dev_ids=dev_id_set,
        test_ids=test_id_set,
    )


def label_support_table(frame: pd.DataFrame, splits: SplitFrames) -> pd.DataFrame:
    rows = []
    labels = sorted(frame["label"].unique())
    for split_name, split_frame in {
        "train": splits.train,
        "dev": splits.dev,
        "test": splits.test,
    }.items():
        counts = split_frame["label"].value_counts()
        for label in labels:
            rows.append(
                {
                    "split": split_name,
                    "label": label,
                    "support": int(counts.get(label, 0)),
                }
            )
    return pd.DataFrame(rows)


def assert_no_intervention_overlap(splits: SplitFrames) -> None:
    assert splits.train_ids.isdisjoint(splits.dev_ids)
    assert splits.train_ids.isdisjoint(splits.test_ids)
    assert splits.dev_ids.isdisjoint(splits.test_ids)


def _format_embedding_input(row: pd.Series) -> str:
    previous = str(row["previous_message_text"]).strip() or "<START_OF_DIALOGUE>"
    current = str(row["text"]).strip()
    return f"Previous message: {previous}\nTutor message: {current}"

