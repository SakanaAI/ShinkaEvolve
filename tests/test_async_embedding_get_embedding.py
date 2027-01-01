import asyncio
import warnings

import pytest

from shinka.embed.embedding import AsyncEmbeddingClient


def _make_async_client(embed_async):
    client = object.__new__(AsyncEmbeddingClient)
    client.embed_async = embed_async  # type: ignore[method-assign]
    return client


def test_get_embedding_inside_running_loop_raises_without_calling_embed_async():
    calls = 0

    async def _embed_async(_code):
        nonlocal calls
        calls += 1
        return [1.0, 2.0], 0.0

    client = _make_async_client(_embed_async)

    async def _caller():
        with pytest.raises(RuntimeError, match="Cannot call get_embedding"):
            client.get_embedding("hello")

    asyncio.run(_caller())
    assert calls == 0


@pytest.mark.parametrize("with_existing_loop", [False, True])
def test_get_embedding_does_not_retry_embed_async_on_runtime_error(
    with_existing_loop: bool,
):
    calls = 0

    async def _embed_async(_code):
        nonlocal calls
        calls += 1
        raise RuntimeError("upstream transport error")

    client = _make_async_client(_embed_async)

    if with_existing_loop:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            with pytest.raises(RuntimeError, match="upstream transport error"):
                client.get_embedding("hello")
        finally:
            loop.close()
            asyncio.set_event_loop(None)
    else:
        asyncio.set_event_loop(None)
        with pytest.raises(RuntimeError, match="upstream transport error"):
            client.get_embedding("hello")

    assert calls == 1


def test_get_embedding_does_not_leave_closed_event_loop_bound():
    asyncio.set_event_loop(None)

    async def _embed_async(code):
        return [float(len(code)), 1.0], 0.0

    client = _make_async_client(_embed_async)

    assert client.get_embedding("first") == ([5.0, 1.0], 0.0)
    assert client.get_embedding("second") == ([6.0, 1.0], 0.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            current_loop = asyncio.get_event_loop()
        except RuntimeError:
            current_loop = None

    assert current_loop is None or not current_loop.is_closed()


def test_get_embedding_reuses_existing_open_loop_without_closing_it():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        async def _embed_async(code):
            return [float(len(code))], 0.0

        client = _make_async_client(_embed_async)
        assert client.get_embedding("abc") == ([3.0], 0.0)
        assert not loop.is_closed()
    finally:
        loop.close()
        asyncio.set_event_loop(None)
