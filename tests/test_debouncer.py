from __future__ import annotations

import asyncio

from bot.telegram_app.debouncer import MessageDebouncer


async def test_debouncer_batches_consecutive_messages() -> None:
    debouncer = MessageDebouncer(debounce_seconds=0.08, incomplete_grace_seconds=0.05)
    flushed: list[tuple[int, int, str, list[str]]] = []

    async def on_flush(chat_id: int, user_id: int, user_name: str, msgs: list[str]) -> None:
        flushed.append((chat_id, user_id, user_name, msgs))

    await debouncer.enqueue(
        chat_id=100, user_id=1, user_name="Alex", text="hey mia", on_flush=on_flush
    )
    await asyncio.sleep(0.03)
    await debouncer.enqueue(
        chat_id=100, user_id=1, user_name="Alex", text="i feel sad", on_flush=on_flush
    )

    await asyncio.sleep(0.22)
    await debouncer.shutdown()

    assert len(flushed) == 1
    assert flushed[0][3] == ["hey mia", "i feel sad"]


async def test_debouncer_isolates_different_users() -> None:
    debouncer = MessageDebouncer(debounce_seconds=0.05, incomplete_grace_seconds=0.0)
    flushed: dict[int, list[str]] = {}

    async def on_flush(chat_id: int, user_id: int, user_name: str, msgs: list[str]) -> None:
        flushed[user_id] = msgs

    await debouncer.enqueue(
        chat_id=100, user_id=1, user_name="A", text="hi there!", on_flush=on_flush
    )
    await debouncer.enqueue(
        chat_id=100, user_id=2, user_name="B", text="hello there!", on_flush=on_flush
    )

    await asyncio.sleep(0.15)
    await debouncer.shutdown()

    assert flushed == {1: ["hi there!"], 2: ["hello there!"]}


async def test_debouncer_shutdown_cancels_and_awaits_pending_timers() -> None:
    debouncer = MessageDebouncer(debounce_seconds=5.0, incomplete_grace_seconds=0.0)
    flushed = False

    async def on_flush(chat_id: int, user_id: int, user_name: str, msgs: list[str]) -> None:
        nonlocal flushed
        flushed = True

    await debouncer.enqueue(
        chat_id=100, user_id=1, user_name="A", text="hello there!", on_flush=on_flush
    )
    batch = debouncer._batches[(100, 1)]
    timer_task = batch.timer_task
    assert timer_task is not None and not timer_task.done()

    await debouncer.shutdown()

    assert timer_task.done()
    assert timer_task.cancelled()
    assert not flushed
    assert debouncer._batches == {}
