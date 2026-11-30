"""Embedders that run offline: the hashing test double and provider selection."""

import math

import pytest

from grounded_rag.embed import FastEmbedEmbedder, HashingEmbedder, make_embedder


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hashing_vectors_are_unit_length_and_deterministic() -> None:
    embedder = HashingEmbedder(dimensions=64)
    first, second = embedder.embed_passages(["Refunds take 14 days.", "Refunds take 14 days."])
    assert first == second == embedder.embed_query("Refunds take 14 days.")
    assert len(first) == 64
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0)


def test_hashing_vectors_reflect_shared_words_only() -> None:
    embedder = HashingEmbedder()
    query = embedder.embed_query("refund window")
    same_words, other_words = embedder.embed_passages(
        ["The refund window is 14 days.", "Orders ship in two days."]
    )
    assert cosine(query, same_words) > cosine(query, other_words)


def test_text_without_words_still_gets_a_unit_vector() -> None:
    vector = HashingEmbedder(dimensions=8).embed_query("— … !!")
    assert vector == [1.0, 0, 0, 0, 0, 0, 0, 0]


def test_provider_selection() -> None:
    assert isinstance(make_embedder("hashing"), HashingEmbedder)
    with pytest.raises(ValueError, match="unknown embedder 'openai'"):
        make_embedder("openai")


def test_fastembed_chunk_size_must_leave_room_for_special_tokens() -> None:
    # Checked before anything is downloaded.
    with pytest.raises(ValueError, match="room for 2 special tokens"):
        FastEmbedEmbedder(chunk_size=511)
