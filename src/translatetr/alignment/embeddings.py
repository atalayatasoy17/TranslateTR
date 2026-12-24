"""Multilingual sentence embeddings for document alignment."""

import numpy as np
from sentence_transformers import SentenceTransformer

from translatetr.alignment.aligner import (
    Span,
    SpanEmbeddings,
)

MODEL_NAME = "sentence-transformers/LaBSE"
MODEL_REVISION = "836121a0533e5664b21c7aacc5d22951f2b8b25b"


class SentenceEmbedder:
    """Generate normalized multilingual sentence embeddings."""

    def __init__(
        self,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")

        self.batch_size = batch_size

        self.model = SentenceTransformer(
            MODEL_NAME,
            revision=MODEL_REVISION,
            device=device,
        )

    @property
    def max_length(self) -> int:
        return self.model.max_seq_length

    def token_lengths(
        self,
        texts: list[str],
    ) -> list[int]:
        """Calculate token lengths without truncation."""

        if not texts:
            return []

        encoded = self.model.tokenizer(
            texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )

        return [len(ids) for ids in encoded["input_ids"]]

    def encode(
        self,
        texts: list[str],
    ) -> np.ndarray:
        """Generate L2-normalized embeddings."""

        if not texts:
            raise ValueError("Text list cannot be empty.")

        if any(not text.strip() for text in texts):
            raise ValueError("Empty text detected.")

        lengths = self.token_lengths(texts)

        if max(lengths) > self.max_length:
            raise ValueError(
                f"Input exceeds model limit: {max(lengths)} > {self.max_length} tokens."
            )

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        if not np.isfinite(embeddings).all():
            raise ValueError("Invalid embedding values.")

        return embeddings

    def encode_spans(
        self,
        spans: dict[Span, str],
    ) -> SpanEmbeddings:
        """Generate embeddings for consecutive sentence spans."""

        if not spans:
            return {}

        keys = list(spans)
        texts = list(spans.values())

        embeddings = self.encode(texts)

        return dict(zip(keys, embeddings, strict=True))
