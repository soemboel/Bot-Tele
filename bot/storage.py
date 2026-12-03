from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from dataclasses import asdict
from pathlib import Path

from bot.models import (
    ChatMessage,
    ChatSessionState,
    MemoryItem,
    MoodState,
    NewMemoryCandidate,
    RelationshipState,
    WorldState,
    utc_now_iso,
)


def _tokenize(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9']+", text.lower()) if len(tok) >= 3}


class SQLiteStorage:
    """Thread-safe async SQLite persistence for sessions, memories, and history."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = asyncio.Lock()
        self._conn: sqlite3.Connection | None = None

    async def init(self) -> None:
        """Create database directory, open connection, and initialize schema."""
        async with self._lock:
            await asyncio.to_thread(self._init_sync)

    def _init_sync(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                chat_id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                user_name TEXT NOT NULL,
                character_id TEXT NOT NULL,
                provider_name TEXT NOT NULL,
                world_json TEXT NOT NULL,
                mood_json TEXT NOT NULL,
                relationship_json TEXT NOT NULL,
                memory_summary TEXT NOT NULL DEFAULT '',
                turn_count INTEGER NOT NULL DEFAULT 0,
                last_user_message_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES sessions(chat_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_chat_id
                ON messages(chat_id, id DESC);

            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                importance INTEGER NOT NULL DEFAULT 5,
                created_at TEXT NOT NULL,
                last_recalled_at TEXT NOT NULL,
                FOREIGN KEY (chat_id) REFERENCES sessions(chat_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_memories_chat_id
                ON memories(chat_id, importance DESC, id DESC);
            """
        )
        conn.commit()
        self._conn = conn

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteStorage.init() must be called before use.")
        return self._conn

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                await asyncio.to_thread(self._conn.close)
                self._conn = None

    async def get_or_create_session(
        self,
        *,
        chat_id: int,
        user_id: int,
        user_name: str,
        default_character: str,
        default_world: WorldState,
        default_provider: str,
    ) -> ChatSessionState:
        async with self._lock:
            return await asyncio.to_thread(
                self._get_or_create_session_sync,
                chat_id,
                user_id,
                user_name,
                default_character,
                default_world,
                default_provider,
            )

    def _get_or_create_session_sync(
        self,
        chat_id: int,
        user_id: int,
        user_name: str,
        default_character: str,
        default_world: WorldState,
        default_provider: str,
    ) -> ChatSessionState:
        conn = self._require_conn()
        row = conn.execute(
            "SELECT * FROM sessions WHERE chat_id = ?", (chat_id,)
        ).fetchone()
        if row is not None:
            if user_name and row["user_name"] != user_name:
                conn.execute(
                    "UPDATE sessions SET user_name = ?, updated_at = ? WHERE chat_id = ?",
                    (user_name, utc_now_iso(), chat_id),
                )
                conn.commit()
            return self._row_to_session(row, user_name_override=user_name)

        now = utc_now_iso()
        mood = MoodState()
        relationship = RelationshipState()
        conn.execute(
            """
            INSERT INTO sessions (
                chat_id, user_id, user_name, character_id, provider_name,
                world_json, mood_json, relationship_json,
                memory_summary, turn_count, last_user_message_at,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', 0, NULL, ?, ?)
            """,
            (
                chat_id,
                user_id,
                user_name,
                default_character,
                default_provider,
                json.dumps(asdict(default_world)),
                json.dumps(asdict(mood)),
                json.dumps(asdict(relationship)),
                now,
                now,
            ),
        )
        conn.commit()
        return ChatSessionState(
            chat_id=chat_id,
            user_id=user_id,
            user_name=user_name,
            character_id=default_character,
            provider_name=default_provider,
            world=default_world,
            mood=mood,
            relationship=relationship,
            memory_summary="",
            turn_count=0,
            last_user_message_at=None,
        )

    @staticmethod
    def _row_to_session(
        row: sqlite3.Row, *, user_name_override: str | None = None
    ) -> ChatSessionState:
        world_data = json.loads(row["world_json"])
        mood_data = json.loads(row["mood_json"])
        rel_data = json.loads(row["relationship_json"])
        return ChatSessionState(
            chat_id=row["chat_id"],
            user_id=row["user_id"],
            user_name=user_name_override or row["user_name"],
            character_id=row["character_id"],
            provider_name=row["provider_name"],
            world=WorldState(**world_data),
            mood=MoodState(**mood_data),
            relationship=RelationshipState(**rel_data),
            memory_summary=row["memory_summary"] or "",
            turn_count=row["turn_count"],
            last_user_message_at=row["last_user_message_at"],
        )

    async def save_session(self, session: ChatSessionState) -> None:
        async with self._lock:
            await asyncio.to_thread(self._save_session_sync, session)

    def _save_session_sync(self, session: ChatSessionState) -> None:
        conn = self._require_conn()
        conn.execute(
            """
            UPDATE sessions SET
                user_name = ?,
                character_id = ?,
                provider_name = ?,
                world_json = ?,
                mood_json = ?,
                relationship_json = ?,
                memory_summary = ?,
                turn_count = ?,
                last_user_message_at = ?,
                updated_at = ?
            WHERE chat_id = ?
            """,
            (
                session.user_name,
                session.character_id,
                session.provider_name,
                json.dumps(asdict(session.world)),
                json.dumps(asdict(session.mood)),
                json.dumps(asdict(session.relationship)),
                session.memory_summary,
                session.turn_count,
                session.last_user_message_at,
                utc_now_iso(),
                session.chat_id,
            ),
        )
        conn.commit()

    async def append_message(self, chat_id: int, message: ChatMessage) -> None:
        async with self._lock:
            await asyncio.to_thread(self._append_message_sync, chat_id, message)

    def _append_message_sync(self, chat_id: int, message: ChatMessage) -> None:
        conn = self._require_conn()
        conn.execute(
            "INSERT INTO messages (chat_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (chat_id, message.role, message.content, message.created_at),
        )
        conn.commit()

    async def get_recent_messages(
        self, chat_id: int, limit: int = 24
    ) -> list[ChatMessage]:
        async with self._lock:
            return await asyncio.to_thread(
                self._get_recent_messages_sync, chat_id, limit
            )

    def _get_recent_messages_sync(
        self, chat_id: int, limit: int
    ) -> list[ChatMessage]:
        conn = self._require_conn()
        rows = conn.execute(
            """
            SELECT role, content, created_at
            FROM messages
            WHERE chat_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (chat_id, limit),
        ).fetchall()
        return [
            ChatMessage(
                role=row["role"],
                content=row["content"],
                created_at=row["created_at"],
            )
            for row in reversed(rows)
        ]

    async def get_older_messages(
        self, chat_id: int, keep_latest: int
    ) -> list[tuple[int, ChatMessage]]:
        async with self._lock:
            return await asyncio.to_thread(
                self._get_older_messages_sync, chat_id, keep_latest
            )

    def _get_older_messages_sync(
        self, chat_id: int, keep_latest: int
    ) -> list[tuple[int, ChatMessage]]:
        conn = self._require_conn()
        rows = conn.execute(
            """
            SELECT id, role, content, created_at
            FROM messages
            WHERE chat_id = ?
              AND id NOT IN (
                  SELECT id FROM messages
                  WHERE chat_id = ?
                  ORDER BY id DESC
                  LIMIT ?
              )
            ORDER BY id ASC
            """,
            (chat_id, chat_id, keep_latest),
        ).fetchall()
        return [
            (
                row["id"],
                ChatMessage(
                    role=row["role"],
                    content=row["content"],
                    created_at=row["created_at"],
                ),
            )
            for row in rows
        ]

    async def delete_messages_up_to(self, chat_id: int, max_id: int) -> None:
        async with self._lock:
            await asyncio.to_thread(self._delete_messages_up_to_sync, chat_id, max_id)

    def _delete_messages_up_to_sync(self, chat_id: int, max_id: int) -> None:
        conn = self._require_conn()
        conn.execute(
            "DELETE FROM messages WHERE chat_id = ? AND id <= ?", (chat_id, max_id)
        )
        conn.commit()

    async def add_memories(
        self, chat_id: int, candidates: list[NewMemoryCandidate]
    ) -> list[MemoryItem]:
        if not candidates:
            return []
        async with self._lock:
            return await asyncio.to_thread(
                self._add_memories_sync, chat_id, candidates
            )

    def _add_memories_sync(
        self, chat_id: int, candidates: list[NewMemoryCandidate]
    ) -> list[MemoryItem]:
        conn = self._require_conn()
        existing_rows = conn.execute(
            "SELECT id, category, content, importance FROM memories WHERE chat_id = ?",
            (chat_id,),
        ).fetchall()
        existing_norm = {
            row["content"].strip().lower(): row for row in existing_rows
        }

        now = utc_now_iso()
        added: list[MemoryItem] = []
        for cand in candidates:
            cleaned = " ".join(cand.content.split()).strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            importance = max(1, min(10, int(cand.importance)))

            if key in existing_norm:
                row = existing_norm[key]
                new_imp = max(row["importance"], importance)
                conn.execute(
                    "UPDATE memories SET importance = ?, last_recalled_at = ? WHERE id = ?",
                    (new_imp, now, row["id"]),
                )
                continue

            cur = conn.execute(
                """
                INSERT INTO memories (chat_id, category, content, importance, created_at, last_recalled_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (chat_id, cand.category, cleaned, importance, now, now),
            )
            item = MemoryItem(
                memory_id=cur.lastrowid,
                category=cand.category,
                content=cleaned,
                importance=importance,
                created_at=now,
                last_recalled_at=now,
            )
            added.append(item)
            existing_norm[key] = {
                "id": cur.lastrowid,
                "category": cand.category,
                "content": cleaned,
                "importance": importance,
            }

        conn.commit()
        return added

    async def get_relevant_memories(
        self, chat_id: int, query_text: str, limit: int = 12
    ) -> list[MemoryItem]:
        async with self._lock:
            return await asyncio.to_thread(
                self._get_relevant_memories_sync, chat_id, query_text, limit
            )

    def _get_relevant_memories_sync(
        self, chat_id: int, query_text: str, limit: int
    ) -> list[MemoryItem]:
        conn = self._require_conn()
        rows = conn.execute(
            """
            SELECT id, category, content, importance, created_at, last_recalled_at
            FROM memories
            WHERE chat_id = ?
            ORDER BY importance DESC, id DESC
            LIMIT 100
            """,
            (chat_id,),
        ).fetchall()
        if not rows:
            return []

        query_tokens = _tokenize(query_text)
        scored: list[tuple[float, sqlite3.Row]] = []
        for idx, row in enumerate(rows):
            mem_tokens = _tokenize(row["content"])
            overlap = len(query_tokens & mem_tokens)
            recency_bonus = max(0.0, 2.0 - idx * 0.05)
            score = float(row["importance"]) + overlap * 3.5 + recency_bonus
            scored.append((score, row))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        chosen = [row for _, row in scored[:limit]]

        now = utc_now_iso()
        chosen_ids = [row["id"] for row in chosen]
        placeholders = ",".join("?" for _ in chosen_ids)
        conn.execute(
            f"UPDATE memories SET last_recalled_at = ? WHERE id IN ({placeholders})",
            [now, *chosen_ids],
        )
        conn.commit()

        return [
            MemoryItem(
                memory_id=row["id"],
                category=row["category"],
                content=row["content"],
                importance=row["importance"],
                created_at=row["created_at"],
                last_recalled_at=now,
            )
            for row in chosen
        ]

    async def list_memories(self, chat_id: int, limit: int = 25) -> list[MemoryItem]:
        async with self._lock:
            return await asyncio.to_thread(self._list_memories_sync, chat_id, limit)

    def _list_memories_sync(self, chat_id: int, limit: int) -> list[MemoryItem]:
        conn = self._require_conn()
        rows = conn.execute(
            """
            SELECT id, category, content, importance, created_at, last_recalled_at
            FROM memories
            WHERE chat_id = ?
            ORDER BY importance DESC, id DESC
            LIMIT ?
            """,
            (chat_id, limit),
        ).fetchall()
        return [
            MemoryItem(
                memory_id=row["id"],
                category=row["category"],
                content=row["content"],
                importance=row["importance"],
                created_at=row["created_at"],
                last_recalled_at=row["last_recalled_at"],
            )
            for row in rows
        ]

    async def clear_history(self, chat_id: int, *, clear_memories: bool = False) -> None:
        async with self._lock:
            await asyncio.to_thread(self._clear_history_sync, chat_id, clear_memories)

    def _clear_history_sync(self, chat_id: int, clear_memories: bool) -> None:
        conn = self._require_conn()
        conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
        if clear_memories:
            conn.execute("DELETE FROM memories WHERE chat_id = ?", (chat_id,))
            conn.execute(
                "UPDATE sessions SET memory_summary = '', turn_count = 0 WHERE chat_id = ?",
                (chat_id,),
            )
        conn.commit()
