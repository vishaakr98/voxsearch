from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from app.settings import get_settings
from app.nodes.chunking.chunk import Chunk


def resolve_device(preference: str) -> str:
    if preference != "auto":
        return preference
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Embedder:
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.device = resolve_device(device or settings.embedding_device)
        self.batch_size = batch_size or settings.embedding_batch_size
        if settings.offline_models:
            # Loading otherwise makes ~25 requests to the model hub to revalidate the cache,
            # which is the service's only outbound traffic and its only startup dependency.
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self._model = SentenceTransformer(self.model_name, device=self.device)

    @property
    def dimension(self) -> int:
        return self._model.get_embedding_dimension()

    @property
    def max_input_tokens(self) -> int:
        return self._model.max_seq_length

    @property
    def tokenizer(self):
        """The model's own tokenizer. Chunking must count with this one, or the chunker's
        budget and the model's limit disagree and chunks truncate silently."""
        return self._model.tokenizer

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def encode_chunks(self, chunks: Sequence[Chunk]) -> np.ndarray:
        self.assert_within_input_limit([c.text for c in chunks])
        return self.encode([c.text for c in chunks])

    def assert_within_input_limit(self, texts: Sequence[str]) -> None:
        """The model truncates silently past max_seq_length, which would index only part of
        a chunk while the database stores all of it. Fail loudly instead."""
        tokenizer = self._model.tokenizer
        for position, text in enumerate(texts):
            length = len(tokenizer.encode(text, add_special_tokens=True))
            if length > self.max_input_tokens:
                raise ValueError(
                    f"chunk {position} is {length} tokens, exceeding the "
                    f"{self.max_input_tokens}-token limit of {self.model_name}; "
                    f"lower VOXSEARCH_CHUNK_SIZE_TOKENS"
                )
