import tracemalloc

import numpy as np
import pytest
from sklearn.mixture import GaussianMixture

from shinka.embed import EmbeddingClient


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> EmbeddingClient:
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    return EmbeddingClient(model_name="text-embedding-3-small")


def _unit_vectors_around_four_lineages(
    programs: int, dimensions: int
) -> list[list[float]]:
    rng = np.random.default_rng(programs)
    lineages = rng.standard_normal((4, dimensions))
    points = lineages[np.arange(programs) % 4]
    points = points + 0.7 * rng.standard_normal((programs, dimensions))
    return (points / np.linalg.norm(points, axis=1, keepdims=True)).tolist()


@pytest.mark.parametrize("programs", [4, 25, 60, 200])
def test_clusters_are_those_of_the_embeddings_as_given(
    client: EmbeddingClient, programs: int
) -> None:
    embeddings = _unit_vectors_around_four_lineages(programs, dimensions=96)
    model = GaussianMixture(n_components=4, random_state=42).fit(embeddings)

    clusters = client.get_embedding_clusters(embeddings)

    assert list(clusters) == list(model.predict(embeddings))


@pytest.mark.parametrize("embeddings", [[], [0.5] * 96])
def test_input_that_is_not_a_list_of_vectors_keeps_its_error(
    client: EmbeddingClient, embeddings: list[float]
) -> None:
    with pytest.raises(ValueError, match="Expected 2D array"):
        client.get_embedding_clusters(embeddings)


def test_a_few_programs_do_not_take_hundreds_of_megabytes(
    client: EmbeddingClient,
) -> None:
    embeddings = _unit_vectors_around_four_lineages(programs=20, dimensions=1536)

    tracemalloc.start()
    client.get_embedding_clusters(embeddings)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert peak < 20_000_000
