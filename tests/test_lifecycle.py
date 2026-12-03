from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

from telegram.request import HTTPXRequest

from bot.roleplay.state_parser import BubbleDelta, StreamEvent
from bot.telegram_app.streamer import TelegramBubbleStreamer
from main import _drain_and_close_loop


async def test_streamer_cancels_typing_task_on_cancellation() -> None:
    bot = MagicMock()
    bot.send_chat_action = AsyncMock()
    streamer = TelegramBubbleStreamer(bot, chat_id=123, is_private_chat=True)

    async def hanging_events() -> AsyncIterator[StreamEvent]:
        yield BubbleDelta(bubble_index=0, text="hi")
        await asyncio.sleep(10.0)

    task = asyncio.create_task(streamer.stream_events(hanging_events()))
    await asyncio.sleep(0.05)
    task.cancel()

    try:
        await task
    except asyncio.CancelledError:
        pass

    assert task.cancelled()


def test_drain_and_close_loop_cancels_pending_httpx_request_cleanly() -> None:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    req = HTTPXRequest(read_timeout=10.0, connect_timeout=10.0)

    async def start_pending_request() -> asyncio.Task[object]:
        async def handle_client(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                await asyncio.sleep(10.0)
            finally:
                writer.close()

        server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        await req.initialize()
        task = asyncio.create_task(req.post(f"http://127.0.0.1:{port}/test"))
        await asyncio.sleep(0.05)
        assert not task.done()
        server.close()
        return task

    try:
        pending_task = loop.run_until_complete(start_pending_request())
        loop.run_until_complete(req.shutdown())
        _drain_and_close_loop()

        assert loop.is_closed()
        assert pending_task.done()
        assert pending_task.cancelled()
    finally:
        asyncio.set_event_loop(None)
