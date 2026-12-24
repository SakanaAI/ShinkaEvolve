import asyncio
from pathlib import Path

import numpy as np
import pytest

from shinka.edit.async_apply import get_code_embedding_async


class LetterShares:
    def __init__(self) -> None:
        self.longest_input = 0
        self.received_inputs: list[list[str]] = []

    def _vector(self, text: str) -> list[float]:
        self.longest_input = max(self.longest_input, len(text))
        return [text.count(letter) / len(text) for letter in "ab"]

    async def embed_async(self, code: str | list[str]) -> tuple[list, float]:
        if isinstance(code, str):
            self.received_inputs.append([code])
            return self._vector(code), 0.5
        self.received_inputs.append(list(code))
        return [self._vector(text) for text in code], 0.5


class SyncLetterShares:
    def __init__(self) -> None:
        self.received_inputs: list[list[str]] = []

    def _vector(self, text: str) -> list[float]:
        return [text.count(letter) / len(text) for letter in "ab"]

    def get_embedding(self, code: str | list[str]) -> tuple[list, float]:
        if isinstance(code, str):
            self.received_inputs.append([code])
            return self._vector(code), 0.25
        self.received_inputs.append(list(code))
        return [self._vector(text) for text in code], 0.25


class ClientAfterApiError:
    async def embed_async(self, code: str | list[str]) -> tuple[list, float]:
        return ([] if isinstance(code, str) else [[]]), 0.5


class FixedResponseClient:
    def __init__(self, response: object, cost: float = 0.5) -> None:
        self._response = response
        self._cost = cost

    async def embed_async(self, code: str | list[str]) -> tuple[object, float]:
        return self._response, self._cost


def _embed(path: Path, code: str, client: object) -> tuple[list | None, float]:
    path.write_text(code, encoding="utf-8")
    return asyncio.run(get_code_embedding_async(str(path), client))


def test_code_outside_the_evolve_region_is_left_out(tmp_path: Path) -> None:
    fixed = "a" * 12_000
    code = f"{fixed}\n# EVOLVE-BLOCK-START\nbbb\n# EVOLVE-BLOCK-END\n{fixed}\n"

    embedding, _ = _embed(tmp_path / "main.py", code, LetterShares())

    assert embedding is not None
    assert embedding[0] == 0.0
    assert embedding[1] > 0.0


def test_multiple_evolve_blocks_include_only_evolvable_regions(tmp_path: Path) -> None:
    client = LetterShares()
    code = (
        "IMMUTABLE_BEFORE = 'aaaa'\n"
        "# EVOLVE-BLOCK-START\n"
        "aaa\n"
        "# EVOLVE-BLOCK-END\n"
        "IMMUTABLE_BETWEEN = 'aaaa'\n"
        "# EVOLVE-BLOCK-START\n"
        "b\n"
        "# EVOLVE-BLOCK-END\n"
        "IMMUTABLE_AFTER = 'aaaa'\n"
    )

    embedding, cost = _embed(tmp_path / "main.py", code, client)

    assert embedding is not None
    assert cost == 0.5
    assert len(client.received_inputs) == 1
    embedded_text = "".join(client.received_inputs[0])
    assert "IMMUTABLE_BEFORE" not in embedded_text
    assert "IMMUTABLE_BETWEEN" not in embedded_text
    assert "IMMUTABLE_AFTER" not in embedded_text
    assert "aaa" in embedded_text
    assert "b" in embedded_text
    assert embedding[0] == pytest.approx(3 * embedding[1])


def test_a_program_without_markers_is_embedded_whole(tmp_path: Path) -> None:
    embedding, cost = _embed(tmp_path / "main.py", "aaab", LetterShares())

    assert embedding == [0.75, 0.25]
    assert cost == 0.5


def test_the_embedding_of_a_long_program_describes_all_of_it(tmp_path: Path) -> None:
    client = LetterShares()

    embedding, _ = _embed(tmp_path / "main.py", "a" * 20_000 + "b" * 5_000, client)

    expected = np.array([0.8, 0.2])
    expected = expected / np.linalg.norm(expected)
    assert embedding == pytest.approx(expected.tolist())
    assert np.linalg.norm(embedding) == pytest.approx(1.0)
    assert client.longest_input <= 10_000


def test_long_evolvable_block_is_chunked_and_unit_normalized(tmp_path: Path) -> None:
    client = LetterShares()
    fixed = "b" * 12_000
    evolvable = "a" * 12_000 + "b" * 3_000
    code = f"{fixed}\n# EVOLVE-BLOCK-START\n{evolvable}\n# EVOLVE-BLOCK-END\n{fixed}\n"

    embedding, cost = _embed(tmp_path / "main.py", code, client)

    expected = np.array([0.8, 0.2])
    expected = expected / np.linalg.norm(expected)
    assert embedding == pytest.approx(expected.tolist())
    assert np.linalg.norm(embedding) == pytest.approx(1.0)
    assert client.longest_input <= 10_000
    assert cost == 0.5


def test_sync_get_embedding_client_fallback(tmp_path: Path) -> None:
    client = SyncLetterShares()

    embedding, cost = _embed(tmp_path / "main.py", "aaab", client)

    assert embedding == [0.75, 0.25]
    assert cost == 0.25
    assert client.received_inputs == [["aaab"]]


def test_a_failed_request_gives_no_embedding(tmp_path: Path) -> None:
    embedding, cost = _embed(tmp_path / "main.py", "a" * 25_000, ClientAfterApiError())

    assert embedding is None
    assert cost == 0.5


@pytest.mark.parametrize(
    "response",
    [
        [],
        [[1.0, 0.0]],
        [[1.0, 0.0], []],
        ["bad", "response"],
        [[1.0, 0.0], [0.5]],
        None,
    ],
)
def test_invalid_embedding_responses_return_none_and_preserve_cost(
    tmp_path: Path, response: object
) -> None:
    client = FixedResponseClient(response, cost=0.75)

    embedding, cost = _embed(tmp_path / "main.py", "a" * 15_000, client)

    assert embedding is None
    assert cost == 0.75


def test_empty_or_whitespace_evolve_block_falls_back_to_full_file(
    tmp_path: Path,
) -> None:
    client = LetterShares()
    code = "aaab\n# EVOLVE-BLOCK-START\n   \n\t\n# EVOLVE-BLOCK-END\n"

    embedding, cost = _embed(tmp_path / "main.py", code, client)

    assert embedding is not None
    assert cost == 0.5
    assert client.received_inputs == [[code.strip()]]


@pytest.mark.parametrize("content", ["", "   \n\t  "])
def test_empty_or_whitespace_file_returns_none_with_zero_cost(
    tmp_path: Path, content: str
) -> None:
    client = LetterShares()

    embedding, cost = _embed(tmp_path / "main.py", content, client)

    assert embedding is None
    assert cost == 0.0
    assert client.received_inputs == []


def test_whitespace_only_chunks_are_skipped(tmp_path: Path) -> None:
    client = LetterShares()
    code = "a" * 10_000 + " " * 10_000 + "b" * 10_000

    embedding, cost = _embed(tmp_path / "main.py", code, client)

    expected = np.array([0.5, 0.5])
    expected = expected / np.linalg.norm(expected)
    assert embedding == pytest.approx(expected.tolist())
    assert np.linalg.norm(embedding) == pytest.approx(1.0)
    assert cost == 0.5
    assert len(client.received_inputs) == 1
    assert len(client.received_inputs[0]) == 2
