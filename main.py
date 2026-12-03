from __future__ import annotations

import asyncio
import logging

from telegram.ext import Application
from telegram.request import HTTPXRequest

from bot.config import Settings
from bot.llm.base import ProviderRegistry
from bot.roleplay.engine import RoleplayEngine
from bot.storage import SQLiteStorage
from bot.telegram_app.debouncer import MessageDebouncer
from bot.telegram_app.handlers import BotHandlers


def configure_logging(level_name: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level_name, logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def build_application(settings: Settings) -> Application:
    storage = SQLiteStorage(settings.database_path)
    providers = ProviderRegistry(
        configs=settings.providers,
        default_provider=settings.main_provider,
        memory_provider=settings.memory_provider,
    )
    engine = RoleplayEngine(settings=settings, storage=storage, providers=providers)
    debouncer = MessageDebouncer(
        debounce_seconds=settings.debounce_seconds,
        incomplete_grace_seconds=settings.incomplete_grace_seconds,
    )
    handlers = BotHandlers(
        settings=settings,
        storage=storage,
        providers=providers,
        engine=engine,
        debouncer=debouncer,
    )

    async def post_init(_: Application) -> None:
        await storage.init()
        logging.getLogger(__name__).info(
            "Bot ready. Main provider=%s | Available=%s",
            settings.main_provider,
            ", ".join(providers.available_names()),
        )

    async def post_stop(_: Application) -> None:
        # Drain debounced turns and background tasks before bot.shutdown() closes HTTPXRequest.
        await debouncer.shutdown()
        await engine.shutdown()

    async def post_shutdown(_: Application) -> None:
        await debouncer.shutdown()
        await engine.shutdown()
        await providers.aclose()
        await storage.close()

    request = HTTPXRequest(
        connect_timeout=settings.telegram_connect_timeout,
        read_timeout=settings.telegram_read_timeout,
        write_timeout=settings.telegram_write_timeout,
        proxy=settings.telegram_proxy,
    )
    get_updates_request = HTTPXRequest(
        connect_timeout=settings.telegram_connect_timeout,
        read_timeout=max(settings.telegram_read_timeout, 30.0),
        write_timeout=settings.telegram_write_timeout,
        proxy=settings.telegram_proxy,
    )

    app = (
        Application.builder()
        .token(settings.telegram_bot_token)
        .request(request)
        .get_updates_request(get_updates_request)
        .post_init(post_init)
        .post_stop(post_stop)
        .post_shutdown(post_shutdown)
        .build()
    )
    handlers.register(app)
    return app


def _drain_and_close_loop() -> None:
    """Cancel and await any remaining tasks before closing the event loop."""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        return

    if loop.is_closed():
        return

    async def _drain() -> None:
        current = asyncio.current_task()
        while True:
            pending = [
                task
                for task in asyncio.all_tasks()
                if task is not current and not task.done()
            ]
            if not pending:
                break
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    try:
        loop.run_until_complete(_drain())
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.run_until_complete(loop.shutdown_default_executor())
    finally:
        loop.close()


def main() -> None:
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    app = build_application(settings)
    try:
        app.run_polling(
            bootstrap_retries=settings.telegram_bootstrap_retries,
            drop_pending_updates=True,
            close_loop=False,
        )
    finally:
        _drain_and_close_loop()


if __name__ == "__main__":
    main()
