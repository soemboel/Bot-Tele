from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

BatchKey = tuple[int, int]  # (chat_id, user_id)
BatchCallback = Callable[[int, int, str, list[str]], Awaitable[None]]


def _looks_incomplete(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if len(stripped) <= 14 and not stripped.endswith(("?", "!")):
        return True
    return stripped.endswith(("...", ",", ":", "-"))


@dataclass(slots=True)
class _PendingBatch:
    user_name: str
    messages: list[str] = field(default_factory=list)
    timer_task: asyncio.Task[None] | None = None
    active_task: asyncio.Task[None] | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class MessageDebouncer:
    """Batches rapid consecutive messages from a user into one human-like turn."""

    def __init__(
        self,
        *,
        debounce_seconds: float = 2.2,
        incomplete_grace_seconds: float = 1.2,
        max_batch_size: int = 12,
    ) -> None:
        self.debounce_seconds = debounce_seconds
        self.incomplete_grace_seconds = incomplete_grace_seconds
        self.max_batch_size = max_batch_size
        self._batches: dict[BatchKey, _PendingBatch] = {}

    async def enqueue(
        self,
        *,
        chat_id: int,
        user_id: int,
        user_name: str,
        text: str,
        on_flush: BatchCallback,
    ) -> None:
        """Add an incoming message and (re)schedule the debounce flush timer."""
        key: BatchKey = (chat_id, user_id)
        batch = self._batches.get(key)
        if batch is None:
            batch = _PendingBatch(user_name=user_name)
            self._batches[key] = batch
        else:
            batch.user_name = user_name

        batch.messages.append(text)

        if batch.timer_task is not None and not batch.timer_task.done():
            batch.timer_task.cancel()

        delay = self.debounce_seconds
        if _looks_incomplete(text):
            delay += self.incomplete_grace_seconds

        if len(batch.messages) >= self.max_batch_size:
            delay = 0.05

        batch.timer_task = asyncio.create_task(
            self._wait_and_flush(key, delay, on_flush)
        )

    async def _wait_and_flush(
        self, key: BatchKey, delay: float, on_flush: BatchCallback
    ) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return

        batch = self._batches.get(key)
        if batch is None:
            return

        async with batch.lock:
            if not batch.messages:
                return
            messages = list(batch.messages)
            user_name = batch.user_name
            batch.messages.clear()

            # Wait if a previous response for this user is still actively streaming
            if batch.active_task is not None and not batch.active_task.done():
                try:
                    await batch.active_task
                except Exception:
                    pass

            chat_id, user_id = key
            batch.active_task = asyncio.create_task(
                on_flush(chat_id, user_id, user_name, messages)
            )
            try:
                await batch.active_task
            except Exception:
                logger.exception("Error while flushing message batch for %s", key)

    async def shutdown(self) -> None:
        """Cancel pending timers and await all timer and active response tasks."""
        tasks: list[asyncio.Task[None]] = []
        for batch in self._batches.values():
            if batch.timer_task is not None and not batch.timer_task.done():
                batch.timer_task.cancel()
                tasks.append(batch.timer_task)
            if batch.active_task is not None and not batch.active_task.done():
                tasks.append(batch.active_task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._batches.clear()
