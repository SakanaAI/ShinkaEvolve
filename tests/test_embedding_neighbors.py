import warnings

import pytest

from shinka.embed.embedding import EmbeddingClient


def _make_client_with_embedding(vector: list[float]) -> EmbeddingClient:
    client = object.__new__(EmbeddingClient)

    def _fake_get_embedding(_query: str):
        return vector, 0.0

    client.get_embedding = _fake_get_embedding  # type: ignore[method-assign]
    return client


def test_get_closest_k_neighbors_ignores_zero_norm_embeddings():
    client = _make_client_with_embedding([1.0, 0.0, 0.0])
    embeddings = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        indices, sims = client.get_closest_k_neighbors("query", embeddings, top_k=2)

    assert indices == [1, 2]
    assert sims == [pytest.approx(1.0), pytest.approx(0.0)]
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_get_closest_k_neighbors_handles_zero_norm_query():
    client = _make_client_with_embedding([0.0, 0.0, 0.0])
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        indices, sims = client.get_closest_k_neighbors("query", embeddings, top_k=1)

    assert indices == [1]
    assert sims == [0.0]
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize("top_k", [0, -1])
def test_get_closest_k_neighbors_non_positive_top_k_returns_empty(top_k: int):
    client = _make_client_with_embedding([1.0, 0.0])
    embeddings = [[1.0, 0.0], [0.0, 1.0]]

    indices, sims = client.get_closest_k_neighbors("query", embeddings, top_k=top_k)

    assert indices == []
    assert sims == []


def test_get_closest_k_neighbors_empty_embeddings():
    client = _make_client_with_embedding([1.0, 0.0])

    assert client.get_closest_k_neighbors("query", [], top_k=3) == ([], [])
    assert client.get_closest_k_neighbors("query", [], top_k="random") == ([], [])


def test_get_closest_k_neighbors_rejects_bool_top_k():
    client = _make_client_with_embedding([1.0, 0.0])
    with pytest.raises(ValueError, match="top_k"):
        client.get_closest_k_neighbors("query", [[1.0, 0.0]], top_k=True)
