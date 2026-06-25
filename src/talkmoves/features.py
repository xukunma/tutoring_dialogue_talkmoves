from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from talkmoves.data import NUMERIC_FEATURES, RANDOM_STATE


def build_tfidf_context_linear_svc(C: float = 0.1) -> Pipeline:
    """Best public baseline: current text + previous text + numeric features."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "current_text",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20_000),
                "text",
            ),
            (
                "previous_text",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=10_000),
                "previous_message_text",
            ),
            ("numeric", StandardScaler(with_mean=False), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        [
            ("features", preprocessor),
            (
                "clf",
                LinearSVC(
                    C=C,
                    class_weight="balanced",
                    dual="auto",
                    max_iter=5000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_embedding_classifier(classifier: str, C: float) -> Pipeline:
    """Build a linear classifier for dense sentence embeddings."""
    if classifier == "logistic_regression":
        clf = LogisticRegression(
            C=C,
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    elif classifier == "linear_svc":
        clf = LinearSVC(
            C=C,
            class_weight="balanced",
            dual="auto",
            max_iter=5000,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError("classifier must be 'logistic_regression' or 'linear_svc'")

    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def encode_sentence_transformer(
    texts,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 64,
) -> np.ndarray:
    """Encode text with a frozen SentenceTransformer model."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for embedding experiments. "
            "Install with: python -m pip install -r requirements-embeddings.txt"
        ) from exc

    model = SentenceTransformer(model_name)
    return model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

