import asyncio
from pathlib import Path

import pytest

from shinka.edit.async_apply import get_code_embedding_async


class LetterShares:
    def __init__(self) -> None:
        self.longest_input = 0

    def _vector(self, text: str) -> list[float]:
        self.longest_input = max(self.longest_input, len(text))
        return [text.count(letter) / len(text) for letter in "ab"]

    async def embed_async(self, code: str | list[str]) -> tuple[list, float]:
        if isinstance(code, str):
            return self._vector(code), 0.5
        return [self._vector(text) for text in code], 0.5


class ClientAfterApiError:
    async def embed_async(self, code: str | list[str]) -> tuple[list, float]:
        return ([] if isinstance(code, str) else [[]]), 0.5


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


def test_a_program_without_markers_is_embedded_whole(tmp_path: Path) -> None:
    embedding, cost = _embed(tmp_path / "main.py", "aaab", LetterShares())

    assert embedding == [0.75, 0.25]
    assert cost == 0.5


def test_the_embedding_of_a_long_program_describes_all_of_it(tmp_path: Path) -> None:
    client = LetterShares()

    embedding, _ = _embed(tmp_path / "main.py", "a" * 20_000 + "b" * 5_000, client)

    assert embedding == pytest.approx([0.8, 0.2])
    assert client.longest_input <= 10_000


def test_a_failed_request_gives_no_embedding(tmp_path: Path) -> None:
    embedding, cost = _embed(tmp_path / "main.py", "a" * 25_000, ClientAfterApiError())

    assert not embedding
    assert cost == 0.5
