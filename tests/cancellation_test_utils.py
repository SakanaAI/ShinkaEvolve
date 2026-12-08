"""Read a cancellation where it is raised, not where its task is awaited."""

import asyncio
from typing import Any, Awaitable, List


async def observing_cancellation(
    awaitable: Awaitable[Any], seen: List[asyncio.CancelledError]
) -> Any:
    """Await `awaitable`; record the cancellation it raises, then re-raise it.

    Wrap the coroutine a test puts in a task. What the awaiter of that task
    catches is not the same on every Python: before 3.11 a cancelled task
    raises a new plain `CancelledError` and keeps the one its coroutine raised
    only as `__context__`, so a subclass and the usage it carries are not on
    the exception the awaiter sees.
    """
    try:
        return await awaitable
    except asyncio.CancelledError as exc:
        seen.append(exc)
        raise
