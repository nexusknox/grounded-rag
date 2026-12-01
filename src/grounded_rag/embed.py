"""Text embeddings behind one small interface.

Two providers:

* FastEmbedEmbedder (default): BAAI/bge-small-en-v1.5, a 384-dimension open model run
  locally with ONNX Runtime through fastembed. No API key and no GPU; the model (about
  67 MB) is downloaded on first use.
* HashingEmbedder: hashes words into a fixed-size vector. It is NOT a semantic model:
  two texts are close only if they share words. It exists so the pipeline can run in
  tests and offline development without downloading a model, and is never the default.

Each provider also counts tokens the way its model does and states a chunk size in
those tokens, so chunks are sized for the model that will embed them.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Protocol

from grounded_rag.chunk import count_words

if TYPE_CHECKING:
    from tokenizers import Tokenizer


class Embedder(Protocol):
    model: str
    dimensions: int
    chunk_size: int  # chunk budget in this embedder's own units, heading path included
    # Cosine similarity a sentence needs with the question to be used in an answer.
    # Similarity scales differ between models, so each model has its own value.
    min_answer_similarity: float

    def count(self, text: str) -> int:
        """Size of the text in the model's units, without special tokens."""
        ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


_TOKEN = re.compile(r"\w+")


class HashingEmbedder:
    """Deterministic word-hashing vectors for tests and offline use; not semantic."""

    def __init__(
        self, dimensions: int = 256, chunk_size: int = 180, min_answer_similarity: float = 0.25
    ) -> None:
        self.model = f"hashing-{dimensions}"
        self.dimensions = dimensions
        self.chunk_size = chunk_size
        self.min_answer_similarity = min_answer_similarity

    def count(self, text: str) -> int:
        return count_words(text)

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "big") % self.dimensions
            vector[slot] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:  # no word characters (or they cancelled out): fixed unit vector,
            vector[0] = 1.0  # because a zero vector has no cosine distance
            return vector
        return [v / norm for v in vector]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FastEmbedEmbedder:
    """A local open embedding model run with fastembed (ONNX Runtime)."""

    MAX_TOKENS = 512  # bge-small-en-v1.5 input limit, special tokens included

    def __init__(
        self,
        model: str = "BAAI/bge-small-en-v1.5",
        chunk_size: int = 256,
        batch_size: int = 32,
        min_answer_similarity: float = 0.7,
    ) -> None:
        if chunk_size > self.MAX_TOKENS - 2:  # [CLS] and [SEP] are added to every input
            raise ValueError(
                f"chunk_size must leave room for 2 special tokens in {self.MAX_TOKENS}"
            )
        self.model = model
        self.chunk_size = chunk_size
        self.batch_size = batch_size
        # Calibrated on a small set (tests/test_model.py): questions the documents answer
        # scored 0.76-0.83, an unrelated one 0.51, and 0.6 let at least one unanswerable
        # but on-topic question through. The evaluation suite measures refusal accuracy
        # on a larger set.
        self.min_answer_similarity = min_answer_similarity
        self._embedding: Any = None
        self._tokenizer: Tokenizer | None = None
        self.dimensions = self._load().embedding_size

    def _load(self) -> Any:
        if self._embedding is None:
            from fastembed import TextEmbedding  # noqa: PLC0415 - heavy import, done once

            self._embedding = TextEmbedding(self.model)
        return self._embedding

    def _tokens(self) -> Tokenizer:
        # The same model's tokenizer through the public tokenizers API, with truncation
        # off: fastembed's own copy truncates at 512, which would hide oversized chunks.
        if self._tokenizer is None:
            from huggingface_hub import hf_hub_download  # noqa: PLC0415
            from tokenizers import Tokenizer  # noqa: PLC0415

            # hf_hub_download reuses a cached file and honours HF_HUB_OFFLINE=1, so a
            # container that fetched the model at build time needs no network.
            tokenizer = Tokenizer.from_file(hf_hub_download(self.model, "tokenizer.json"))
            tokenizer.no_truncation()
            tokenizer.no_padding()
            self._tokenizer = tokenizer
        return self._tokenizer

    def count(self, text: str) -> int:
        return _cached_count(self._tokens(), text)

    def count_with_special_tokens(self, text: str) -> int:
        return len(self._tokens().encode(text).ids)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._load().passage_embed(list(texts), batch_size=self.batch_size)
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return [float(v) for v in next(iter(self._load().query_embed(text)))]


@lru_cache(maxsize=65536)
def _cached_count(tokenizer: Tokenizer, text: str) -> int:
    # Chunking counts every word of a long block separately; most words repeat.
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def make_embedder(name: str) -> Embedder:
    if name == "fastembed":
        return FastEmbedEmbedder()
    if name == "hashing":
        return HashingEmbedder()
    raise ValueError(f"unknown embedder {name!r}; use 'fastembed' or 'hashing'")
