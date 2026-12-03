from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import AsyncIterator

from telegram import Bot, Message
from telegram.constants import ChatAction
from telegram.error import BadRequest, RetryAfter, TelegramError

from bot.roleplay.state_parser import BubbleComplete, BubbleDelta, StreamEvent

logger = logging.getLogger(__name__)


class TelegramBubbleStreamer:
    """Streams multi-bubble AI replies in real time using Telegram drafts or edits."""

    def __init__(
        self,
        bot: Bot,
        chat_id: int,
        *,
        is_private_chat: bool,
        stream_mode: str = "auto",
        edit_interval_sec: float = 0.55,
        typing_pause_min_sec: float = 0.5,
        typing_pause_max_sec: float = 1.3,
    ) -> None:
        self.bot = bot
        self.chat_id = chat_id
        self.edit_interval_sec = edit_interval_sec
        self.typing_pause_min_sec = typing_pause_min_sec
        self.typing_pause_max_sec = typing_pause_max_sec

        if stream_mode == "draft":
            self.use_draft = True
        elif stream_mode == "edit":
            self.use_draft = False
        else:
            self.use_draft = is_private_chat and hasattr(bot, "send_message_draft")

        self._draft_base = random.randint(1000, 1_000_000_000)

    async def _send_typing(self) -> None:
        try:
            await self.bot.send_chat_action(chat_id=self.chat_id, action=ChatAction.TYPING)
        except TelegramError:
            pass

    async def _typing_keepalive(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            await self._send_typing()
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=4.0)
            except asyncio.TimeoutError:
                continue

    async def stream_events(self, events: AsyncIterator[StreamEvent]) -> int:
        """Render streamed bubble events to Telegram. Returns number of bubbles sent."""
        stop_typing = asyncio.Event()
        typing_task = asyncio.create_task(self._typing_keepalive(stop_typing))

        active_index: int | None = None
        active_chunks: list[str] = []
        active_msg: Message | None = None
        last_push_at = 0.0
        bubbles_sent = 0

        try:
            async for event in events:
                if isinstance(event, BubbleDelta):
                    if active_index is None:
                        active_index = event.bubble_index
                        if bubbles_sent > 0:
                            pause = random.uniform(
                                self.typing_pause_min_sec, self.typing_pause_max_sec
                            )
                            await self._send_typing()
                            await asyncio.sleep(pause)

                    active_chunks.append(event.text)
                    now = time.monotonic()
                    current_text = "".join(active_chunks)

                    if now - last_push_at >= self.edit_interval_sec and len(current_text) >= 4:
                        active_msg = await self._push_intermediate(
                            bubble_index=event.bubble_index,
                            text=current_text,
                            active_msg=active_msg,
                        )
                        last_push_at = time.monotonic()

                elif isinstance(event, BubbleComplete):
                    await self._finalize_bubble(
                        text=event.full_text,
                        active_msg=active_msg,
                    )
                    bubbles_sent += 1
                    active_index = None
                    active_chunks.clear()
                    active_msg = None
                    last_push_at = 0.0
        finally:
            stop_typing.set()
            if not typing_task.done():
                typing_task.cancel()
            await asyncio.gather(typing_task, return_exceptions=True)

        return bubbles_sent

    async def _push_intermediate(
        self,
        *,
        bubble_index: int,
        text: str,
        active_msg: Message | None,
    ) -> Message | None:
        if self.use_draft:
            draft_id = self._draft_base + bubble_index
            try:
                await self.bot.send_message_draft(
                    chat_id=self.chat_id,
                    draft_id=draft_id,
                    text=text[:4096],
                )
                return None
            except BadRequest as exc:
                logger.debug("send_message_draft unavailable, falling back to edit: %s", exc)
                self.use_draft = False
            except RetryAfter as exc:
                await asyncio.sleep(min(float(exc.retry_after), 2.0))
                return None
            except TelegramError as exc:
                logger.debug("Draft streaming fallback triggered: %s", exc)
                self.use_draft = False

        preview = f"{text[:4090]} ▍"
        if active_msg is None:
            try:
                return await self.bot.send_message(chat_id=self.chat_id, text=preview)
            except RetryAfter as exc:
                await asyncio.sleep(min(float(exc.retry_after), 2.0))
                return None
            except TelegramError:
                return None

        try:
            await self.bot.edit_message_text(
                chat_id=self.chat_id,
                message_id=active_msg.message_id,
                text=preview,
            )
        except BadRequest as exc:
            if "not modified" not in str(exc).lower():
                logger.debug("Intermediate edit skipped: %s", exc)
        except RetryAfter as exc:
            await asyncio.sleep(min(float(exc.retry_after), 2.0))
        except TelegramError:
            pass
        return active_msg

    async def _finalize_bubble(
        self, *, text: str, active_msg: Message | None
    ) -> None:
        if not text:
            return

        # Telegram messages have a 4096-char limit; split cleanly if exceptionally long
        chunks = [text[i : i + 4096] for i in range(0, len(text), 4096)]

        if active_msg is not None:
            first, *rest = chunks
            try:
                await self.bot.edit_message_text(
                    chat_id=self.chat_id,
                    message_id=active_msg.message_id,
                    text=first,
                )
            except BadRequest as exc:
                if "not modified" not in str(exc).lower():
                    await self.bot.send_message(chat_id=self.chat_id, text=first)
            except RetryAfter as exc:
                await asyncio.sleep(float(exc.retry_after))
                await self.bot.edit_message_text(
                    chat_id=self.chat_id,
                    message_id=active_msg.message_id,
                    text=first,
                )
            for extra in rest:
                await self.bot.send_message(chat_id=self.chat_id, text=extra)
            return

        for chunk in chunks:
            try:
                await self.bot.send_message(chat_id=self.chat_id, text=chunk)
            except RetryAfter as exc:
                await asyncio.sleep(float(exc.retry_after))
                await self.bot.send_message(chat_id=self.chat_id, text=chunk)
