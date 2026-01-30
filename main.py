
from __future__ import annotations

import asyncio
import html
import logging
import re
import signal
import sqlite3
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import IntFlag, StrEnum
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Sequence, TypeVar

from aiogram import BaseMiddleware, Bot, Dispatcher, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatMemberStatus, ChatType, MessageEntityType, ParseMode
from aiogram.filters import Command, CommandObject, Filter
from aiogram.types import ChatPermissions, Message, MessageEntity
from aiogram.utils.text_decorations import add_surrogates, remove_surrogates

from config import (
    TTLCache,
    clamp_int,
    format_duration,
    load_settings,
    normalize_word,
    parse_duration_seconds,
    parse_words,
    with_telegram_retry,
)

T = TypeVar("T")

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)

_FLAG_REVOKE = {"-r", "--revoke", "--purge"}
_KNOWN_LEADING_FLAGS = set(_FLAG_REVOKE)
_DURATION_NONE = {"0", "perm", "permanent", "forever", "inf", "infinite", "навсегда"}

_MAX_RESTRICT_SECONDS = 365 * 24 * 3600
_MIN_RESTRICT_SECONDS = 30
_MAX_DURATION_TOKENS = 4

def tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.casefold()))


class WarnAction(StrEnum):
    NONE = "none"
    MUTE = "mute"
    BAN = "ban"


class ModPermission(IntFlag):
    BAN = 1 << 0
    MUTE = 1 << 1
    WARN = 1 << 2
    SETTINGS = 1 << 3
    ROLES = 1 << 4

    @classmethod
    def all_base(cls) -> "ModPermission":
        return cls.BAN | cls.MUTE | cls.WARN | cls.SETTINGS


_MOD_PERMISSION_ALIASES: dict[str, ModPermission] = {
    "ban": ModPermission.BAN,
    "бан": ModPermission.BAN,
    "mute": ModPermission.MUTE,
    "мут": ModPermission.MUTE,
    "warn": ModPermission.WARN,
    "варн": ModPermission.WARN,
    "settings": ModPermission.SETTINGS,
    "настройки": ModPermission.SETTINGS,
    "config": ModPermission.SETTINGS,
    "роль": ModPermission.ROLES,
    "roles": ModPermission.ROLES,
    "mod": ModPermission.ROLES,
    "mods": ModPermission.ROLES,
    "all": ModPermission.all_base(),
    "full": ModPermission.all_base(),
    "все": ModPermission.all_base(),
    "полный": ModPermission.all_base(),
}


def parse_mod_permissions(text: str) -> ModPermission | None:
    raw = text.strip()
    if not raw:
        return None
    parts = [p for p in re.split(r"[\s,]+", raw) if p]
    mask = ModPermission(0)
    for part in parts:
        key = part.strip().casefold()
        perm = _MOD_PERMISSION_ALIASES.get(key)
        if perm is None:
            return None
        mask |= perm
    return mask


def format_mod_permissions(mask: int) -> str:
    value = ModPermission(mask)
    labels: list[str] = []
    if value & ModPermission.BAN:
        labels.append("🚫 ban")
    if value & ModPermission.MUTE:
        labels.append("🔇 mute")
    if value & ModPermission.WARN:
        labels.append("⚠️ warn")
    if value & ModPermission.SETTINGS:
        labels.append("⚙️ settings")
    if value & ModPermission.ROLES:
        labels.append("🧩 roles")
    return ", ".join(labels) if labels else "—"


_DEFAULT_WARN_ACTION = WarnAction.MUTE.value


@dataclass(frozen=True, slots=True)
class ChatConfig:
    filter_enabled: bool
    forbidden_words: frozenset[str]
    cleanup_commands: bool
    log_chat_id: int | None
    warn_limit: int
    warn_action: WarnAction
    warn_action_seconds: int


class ChatPermissionsResolver:
    def __init__(self) -> None:
        self._fields = self._detect_fields()

    def normalize(self, base: ChatPermissions | None) -> ChatPermissions:
        send_default = True
        if base is not None:
            can_send = getattr(base, "can_send_messages", None)
            if can_send is not None:
                send_default = bool(can_send)

        data: dict[str, bool] = {}
        for name in self._fields:
            value = getattr(base, name, None) if base is not None else None
            if value is None:
                if name.startswith("can_send_") or name == "can_add_web_page_previews":
                    data[name] = send_default
                else:
                    data[name] = False
            else:
                data[name] = bool(value)
        return ChatPermissions(**data)

    @staticmethod
    def _detect_fields() -> set[str]:
        fields = getattr(ChatPermissions, "model_fields", None)
        if isinstance(fields, dict):
            return set(fields.keys())
        legacy_fields = getattr(ChatPermissions, "__fields__", None)
        if isinstance(legacy_fields, dict):
            return set(legacy_fields.keys())
        return {
            "can_send_messages",
            "can_send_audios",
            "can_send_documents",
            "can_send_photos",
            "can_send_videos",
            "can_send_video_notes",
            "can_send_voice_notes",
            "can_send_polls",
            "can_send_other_messages",
            "can_add_web_page_previews",
            "can_change_info",
            "can_invite_users",
            "can_pin_messages",
            "can_manage_topics",
        }


class TelegramActions:
    def __init__(self, retries: int = 1) -> None:
        self._retries = max(0, int(retries))

    async def answer(self, message: Message, text: str) -> None:
        try:
            result = await with_telegram_retry(
                message.answer,
                text,
                disable_web_page_preview=True,
                retries=self._retries,
            )
            if result is None:
                logging.warning("First answer attempt returned None, retrying without disable_web_page_preview")
                result = await with_telegram_retry(message.answer, text, retries=self._retries)
                if result is None:
                    logging.error("Failed to send message after retry")
        except TypeError as e:
            logging.warning("TypeError in answer: %s, retrying", e)
            await with_telegram_retry(message.answer, text, retries=self._retries)

    async def delete(self, message: Message) -> None:
        await with_telegram_retry(message.delete, retries=self._retries)


class SQLiteBackend:
    """Потокобезопасный пул SQLite-соединений с поддержкой транзакций."""
    def __init__(self, path: Path, pool_size: int) -> None:
        self._path = path
        self._pool_size = max(1, int(pool_size))
        self._pool: asyncio.Queue[sqlite3.Connection] | None = None
        self._init_lock = asyncio.Lock()
        self._closing = False

    async def initialize(self) -> None:
        async with self._init_lock:
            if self._pool is not None:
                return
            self._path.parent.mkdir(parents=True, exist_ok=True)
            pool: asyncio.Queue[sqlite3.Connection] = asyncio.Queue(maxsize=self._pool_size)
            for _ in range(self._pool_size):
                pool.put_nowait(self._connect())
            self._pool = pool
        await self.execute_in_transaction(self._initialize_schema)

    async def close(self) -> None:
        async with self._init_lock:
            pool = self._pool
            if pool is None:
                return
            self._closing = True

        connections: list[sqlite3.Connection] = []
        for _ in range(self._pool_size):
            connections.append(await pool.get())

        await asyncio.to_thread(self._close_connections_sync, connections)

        async with self._init_lock:
            self._pool = None

    def _close_connections_sync(self, connections: list[sqlite3.Connection]) -> None:
        for conn in connections:
            try:
                conn.close()
            except Exception:
                continue

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self._path),
            timeout=5,
            check_same_thread=False,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> None:
        await self._run(lambda conn: conn.execute(sql, tuple(params)))

    async def executemany(self, sql: str, seq: Iterable[Sequence[Any]]) -> None:
        values = [tuple(v) for v in seq]
        if not values:
            return
        await self._run(lambda conn: conn.executemany(sql, values))

    async def fetchone(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        return await self._run(lambda conn: conn.execute(sql, tuple(params)).fetchone())

    async def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        return await self._run(lambda conn: conn.execute(sql, tuple(params)).fetchall())

    async def execute_in_transaction(self, operations: Callable[[sqlite3.Connection], T]) -> T:
        """
        Выполняет несколько операций в одной транзакции.
        """
        return await self._run(lambda conn: self._execute_in_transaction_sync(conn, operations))

    def _execute_in_transaction_sync(
        self,
        conn: sqlite3.Connection,
        operations: Callable[[sqlite3.Connection], T],
    ) -> T:
        conn.execute("BEGIN IMMEDIATE")
        try:
            result = operations(conn)
            conn.execute("COMMIT")
            return result
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise

    async def _run(self, op: Callable[[sqlite3.Connection], T]) -> T:
        conn = await self._acquire()
        task = asyncio.create_task(asyncio.to_thread(op, conn))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            try:
                await task
            except Exception:
                conn = await asyncio.to_thread(self._recover_connection_sync, conn)
            raise
        except Exception:
            conn = await asyncio.to_thread(self._recover_connection_sync, conn)
            raise
        finally:
            await self._release(conn)

    def _recover_connection_sync(self, conn: sqlite3.Connection) -> sqlite3.Connection:
        """Восстанавливает соединение после ошибки, откатывая транзакцию или пересоздавая соединение."""
        try:
            if getattr(conn, "in_transaction", False):
                conn.execute("ROLLBACK")
            return conn
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            return self._connect()

    async def _acquire(self) -> sqlite3.Connection:
        async with self._init_lock:
            pool = self._pool
            closing = self._closing
        if pool is None or closing:
            raise RuntimeError("Database is closed")
        return await pool.get()

    async def _release(self, conn: sqlite3.Connection) -> None:
        async with self._init_lock:
            pool = self._pool
        if pool is None:
            await asyncio.to_thread(conn.close)
            return
        pool.put_nowait(conn)

    def _initialize_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chat_settings ("
            " chat_id INTEGER PRIMARY KEY,"
            " filter_enabled INTEGER NOT NULL DEFAULT 1,"
            " cleanup_commands INTEGER NOT NULL DEFAULT 0,"
            " log_chat_id INTEGER,"
            " warn_limit INTEGER NOT NULL DEFAULT 3,"
            f" warn_action TEXT NOT NULL DEFAULT '{_DEFAULT_WARN_ACTION}',"
            " warn_action_seconds INTEGER NOT NULL DEFAULT 3600"
            ")"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS forbidden_words ("
            " chat_id INTEGER NOT NULL,"
            " word TEXT NOT NULL,"
            " PRIMARY KEY (chat_id, word),"
            " FOREIGN KEY (chat_id) REFERENCES chat_settings(chat_id)"
            " ON DELETE CASCADE"
            ")"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS warnings ("
            " chat_id INTEGER NOT NULL,"
            " user_id INTEGER NOT NULL,"
            " count INTEGER NOT NULL DEFAULT 0,"
            " PRIMARY KEY (chat_id, user_id),"
            " FOREIGN KEY (chat_id) REFERENCES chat_settings(chat_id)"
            " ON DELETE CASCADE"
            ")"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS moderators ("
            " chat_id INTEGER NOT NULL,"
            " user_id INTEGER NOT NULL,"
            " permissions INTEGER NOT NULL DEFAULT 0,"
            " PRIMARY KEY (chat_id, user_id),"
            " FOREIGN KEY (chat_id) REFERENCES chat_settings(chat_id)"
            " ON DELETE CASCADE"
            ")"
        )
        self._migrate_chat_settings(conn)

    def _migrate_chat_settings(self, conn: sqlite3.Connection) -> None:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(chat_settings)")}
        migrations: list[str] = []
        if "cleanup_commands" not in columns:
            migrations.append(
                "ALTER TABLE chat_settings ADD COLUMN cleanup_commands"
                " INTEGER NOT NULL DEFAULT 0"
            )
        if "log_chat_id" not in columns:
            migrations.append(
                "ALTER TABLE chat_settings ADD COLUMN log_chat_id"
                " INTEGER"
            )
        if "warn_limit" not in columns:
            migrations.append(
                "ALTER TABLE chat_settings ADD COLUMN warn_limit"
                " INTEGER NOT NULL DEFAULT 3"
            )
        if "warn_action" not in columns:
            migrations.append(
                "ALTER TABLE chat_settings ADD COLUMN warn_action"
                f" TEXT NOT NULL DEFAULT '{_DEFAULT_WARN_ACTION}'"
            )
        if "warn_action_seconds" not in columns:
            migrations.append(
                "ALTER TABLE chat_settings ADD COLUMN warn_action_seconds"
                " INTEGER NOT NULL DEFAULT 3600"
            )
        for sql in migrations:
            try:
                conn.execute(sql)
            except sqlite3.Error:
                continue


class ChatConfigService:
    def __init__(self, db: SQLiteBackend, cache: TTLCache[int, ChatConfig]) -> None:
        self._db = db
        self._cache = cache

    async def ensure_chat(self, chat_id: int) -> None:
        await self._db.execute(
            "INSERT OR IGNORE INTO chat_settings("
            " chat_id, filter_enabled, cleanup_commands, warn_limit, warn_action,"
            " warn_action_seconds"
            ") VALUES(?, 1, 0, 3, ?, 3600)",
            (chat_id, _DEFAULT_WARN_ACTION),
        )

    async def get_config(self, chat_id: int) -> ChatConfig:
        cached = self._cache.get(chat_id)
        if cached is not None:
            return cached

        await self.ensure_chat(chat_id)

        row = await self._db.fetchone(
            "SELECT filter_enabled, cleanup_commands, warn_limit, warn_action,"
            " warn_action_seconds, log_chat_id"
            " FROM chat_settings WHERE chat_id = ?",
            (chat_id,),
        )

        enabled = bool(row["filter_enabled"]) if row else True
        cleanup = bool(row["cleanup_commands"]) if row else False
        log_chat_id = int(row["log_chat_id"]) if row and row["log_chat_id"] is not None else None
        warn_limit = clamp_int(int(row["warn_limit"]) if row else 3, 1, 20)

        warn_action_value = ((row["warn_action"] if row else _DEFAULT_WARN_ACTION) or _DEFAULT_WARN_ACTION).strip()
        try:
            warn_action = WarnAction(warn_action_value)
        except ValueError:
            warn_action = WarnAction.MUTE

        warn_seconds = int(row["warn_action_seconds"]) if row else 3600
        warn_seconds = clamp_int(warn_seconds, 0, _MAX_RESTRICT_SECONDS)

        word_rows = await self._db.fetchall(
            "SELECT word FROM forbidden_words WHERE chat_id = ?",
            (chat_id,),
        )
        words = frozenset(r["word"] for r in word_rows) if word_rows else frozenset()

        config = ChatConfig(
            filter_enabled=enabled,
            forbidden_words=words,
            cleanup_commands=cleanup,
            log_chat_id=log_chat_id,
            warn_limit=warn_limit,
            warn_action=warn_action,
            warn_action_seconds=warn_seconds,
        )
        self._cache.set(chat_id, config)
        return config

    async def set_filter_enabled(self, chat_id: int, enabled: bool) -> None:
        await self.ensure_chat(chat_id)
        await self._db.execute(
            "UPDATE chat_settings SET filter_enabled = ? WHERE chat_id = ?",
            (1 if enabled else 0, chat_id),
        )
        self._cache.delete(chat_id)

    async def set_cleanup_commands(self, chat_id: int, enabled: bool) -> None:
        await self.ensure_chat(chat_id)
        await self._db.execute(
            "UPDATE chat_settings SET cleanup_commands = ? WHERE chat_id = ?",
            (1 if enabled else 0, chat_id),
        )
        self._cache.delete(chat_id)

    async def set_log_chat_id(self, chat_id: int, log_chat_id: int | None) -> None:
        await self.ensure_chat(chat_id)
        await self._db.execute(
            "UPDATE chat_settings SET log_chat_id = ? WHERE chat_id = ?",
            (log_chat_id, chat_id),
        )
        self._cache.delete(chat_id)

    async def set_warn_limit(self, chat_id: int, limit: int) -> int:
        await self.ensure_chat(chat_id)
        value = clamp_int(int(limit), 1, 20)
        await self._db.execute(
            "UPDATE chat_settings SET warn_limit = ? WHERE chat_id = ?",
            (value, chat_id),
        )
        self._cache.delete(chat_id)
        return value

    async def set_warn_action(self, chat_id: int, action: WarnAction) -> WarnAction:
        await self.ensure_chat(chat_id)
        await self._db.execute(
            "UPDATE chat_settings SET warn_action = ? WHERE chat_id = ?",
            (action.value, chat_id),
        )
        self._cache.delete(chat_id)
        return action

    async def set_warn_action_seconds(self, chat_id: int, seconds: int) -> int:
        await self.ensure_chat(chat_id)
        value = clamp_int(int(seconds), 0, _MAX_RESTRICT_SECONDS)
        await self._db.execute(
            "UPDATE chat_settings SET warn_action_seconds = ? WHERE chat_id = ?",
            (value, chat_id),
        )
        self._cache.delete(chat_id)
        return value

    async def add_forbidden_words(self, chat_id: int, words: Iterable[str]) -> list[str]:
        normalized = {normalize_word(w) for w in words}
        normalized.discard("")
        values = sorted(normalized)
        if not values:
            return []
        await self.ensure_chat(chat_id)
        await self._db.executemany(
            "INSERT OR IGNORE INTO forbidden_words(chat_id, word) VALUES(?, ?)",
            [(chat_id, w) for w in values],
        )
        self._cache.delete(chat_id)
        return values

    async def remove_forbidden_words(self, chat_id: int, words: Iterable[str]) -> list[str]:
        normalized = {normalize_word(w) for w in words}
        normalized.discard("")
        values = sorted(normalized)
        if not values:
            return []
        await self.ensure_chat(chat_id)
        await self._db.executemany(
            "DELETE FROM forbidden_words WHERE chat_id = ? AND word = ?",
            [(chat_id, w) for w in values],
        )
        self._cache.delete(chat_id)
        return values

    async def list_forbidden_words(self, chat_id: int) -> list[str]:
        config = await self.get_config(chat_id)
        return sorted(config.forbidden_words)


class WarningService:
    def __init__(self, db: SQLiteBackend, config: ChatConfigService) -> None:
        self._db = db
        self._config = config

    async def get_count(self, chat_id: int, user_id: int) -> int:
        row = await self._db.fetchone(
            "SELECT count FROM warnings WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id),
        )
        return int(row["count"]) if row else 0

    async def increment(self, chat_id: int, user_id: int) -> int:
        await self._config.ensure_chat(chat_id)
        try:
            row = await self._db.fetchone(
                "INSERT INTO warnings(chat_id, user_id, count) VALUES(?, ?, 1)"
                " ON CONFLICT(chat_id, user_id)"
                " DO UPDATE SET count = count + 1"
                " RETURNING count",
                (chat_id, user_id),
            )
            return int(row["count"]) if row else 0
        except sqlite3.Error:
            return await self._db.execute_in_transaction(
                lambda conn: self._increment_tx(conn, chat_id, user_id)
            )

    def _increment_tx(self, conn: sqlite3.Connection, chat_id: int, user_id: int) -> int:
        conn.execute(
            "INSERT INTO warnings(chat_id, user_id, count) VALUES(?, ?, 1)"
            " ON CONFLICT(chat_id, user_id)"
            " DO UPDATE SET count = count + 1",
            (chat_id, user_id),
        )
        row = conn.execute(
            "SELECT count FROM warnings WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id),
        ).fetchone()
        return int(row["count"]) if row else 0

    async def decrement(self, chat_id: int, user_id: int) -> int:
        await self._config.ensure_chat(chat_id)
        return await self._db.execute_in_transaction(
            lambda conn: self._decrement_tx(conn, chat_id, user_id)
        )

    def _decrement_tx(self, conn: sqlite3.Connection, chat_id: int, user_id: int) -> int:
        row = conn.execute(
            "SELECT count FROM warnings WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id),
        ).fetchone()
        if row is None:
            return 0
        current = int(row["count"])
        if current <= 1:
            conn.execute(
                "DELETE FROM warnings WHERE chat_id = ? AND user_id = ?",
                (chat_id, user_id),
            )
            return 0
        new_value = current - 1
        conn.execute(
            "UPDATE warnings SET count = ? WHERE chat_id = ? AND user_id = ?",
            (new_value, chat_id, user_id),
        )
        return new_value

    async def reset(self, chat_id: int, user_id: int) -> None:
        await self._config.ensure_chat(chat_id)
        await self._db.execute(
            "DELETE FROM warnings WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id),
        )


class ChatState:
    def __init__(self, chat_id: int, config: ChatConfigService, warnings: WarningService) -> None:
        self._chat_id = chat_id
        self._config = config
        self._warnings = warnings

    @property
    def chat_id(self) -> int:
        return self._chat_id

    async def config(self) -> ChatConfig:
        return await self._config.get_config(self._chat_id)

    async def set_filter_enabled(self, enabled: bool) -> None:
        await self._config.set_filter_enabled(self._chat_id, enabled)

    async def set_cleanup_commands(self, enabled: bool) -> None:
        await self._config.set_cleanup_commands(self._chat_id, enabled)

    async def set_log_chat_id(self, log_chat_id: int | None) -> None:
        await self._config.set_log_chat_id(self._chat_id, log_chat_id)

    async def set_warn_limit(self, limit: int) -> int:
        return await self._config.set_warn_limit(self._chat_id, limit)

    async def set_warn_action(self, action: WarnAction) -> WarnAction:
        return await self._config.set_warn_action(self._chat_id, action)

    async def set_warn_action_seconds(self, seconds: int) -> int:
        return await self._config.set_warn_action_seconds(self._chat_id, seconds)

    async def add_forbidden_words(self, words: Iterable[str]) -> list[str]:
        return await self._config.add_forbidden_words(self._chat_id, words)

    async def remove_forbidden_words(self, words: Iterable[str]) -> list[str]:
        return await self._config.remove_forbidden_words(self._chat_id, words)

    async def list_forbidden_words(self) -> list[str]:
        return await self._config.list_forbidden_words(self._chat_id)

    async def warn(self, user_id: int) -> int:
        return await self._warnings.increment(self._chat_id, user_id)

    async def unwarn(self, user_id: int) -> int:
        return await self._warnings.decrement(self._chat_id, user_id)

    async def warnings(self, user_id: int) -> int:
        return await self._warnings.get_count(self._chat_id, user_id)

    async def reset_warnings(self, user_id: int) -> None:
        await self._warnings.reset(self._chat_id, user_id)


class ChatStateManager:
    def __init__(self, config: ChatConfigService, warnings: WarningService) -> None:
        self._config = config
        self._warnings = warnings
        self._states: dict[int, ChatState] = {}

    def for_chat(self, chat_id: int) -> ChatState:
        state = self._states.get(chat_id)
        if state is None:
            state = ChatState(chat_id, self._config, self._warnings)
            self._states[chat_id] = state
        return state


class AdminRightsService:
    def __init__(self, cache: TTLCache[tuple[int, int], Any]) -> None:
        self._cache = cache

    async def get_member(self, bot: Bot, chat_id: int, user_id: int) -> Any | None:
        key = (chat_id, user_id)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        member = await with_telegram_retry(bot.get_chat_member, chat_id, user_id)
        if member is None:
            return None
        self._cache.set(key, member)
        return member

    async def has_permission(
        self,
        bot: Bot,
        chat_id: int,
        user_id: int,
        permission: str | None = None,
    ) -> bool:
        member = await self.get_member(bot, chat_id, user_id)
        if member is None:
            return False
        if member.status == ChatMemberStatus.CREATOR:
            return True
        if member.status != ChatMemberStatus.ADMINISTRATOR:
            return False
        if permission is None:
            return True
        return bool(getattr(member, permission, False))


class ModeratorService:
    """Сервис хранения назначенных модераторов и их прав по чатам."""

    def __init__(
        self,
        db: SQLiteBackend,
        config: ChatConfigService,
        cache: TTLCache[tuple[int, int], int],
    ) -> None:
        self._db = db
        self._config = config
        self._cache = cache

    async def get_mask(self, chat_id: int, user_id: int) -> int:
        key = (chat_id, user_id)
        cached = self._cache.get(key)
        if cached is not None:
            return int(cached)
        await self._config.ensure_chat(chat_id)
        row = await self._db.fetchone(
            "SELECT permissions FROM moderators WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id),
        )
        value = int(row["permissions"]) if row else 0
        self._cache.set(key, value)
        return value

    async def has_any(self, chat_id: int, user_id: int) -> bool:
        return await self.get_mask(chat_id, user_id) != 0

    async def set_mask(self, chat_id: int, user_id: int, mask: int) -> int:
        await self._config.ensure_chat(chat_id)
        value = int(mask)
        try:
            row = await self._db.fetchone(
                "INSERT INTO moderators(chat_id, user_id, permissions) VALUES(?, ?, ?)"
                " ON CONFLICT(chat_id, user_id) DO UPDATE SET permissions = excluded.permissions"
                " RETURNING permissions",
                (chat_id, user_id, value),
            )
            updated = int(row["permissions"]) if row else value
        except sqlite3.Error:
            updated = await self._db.execute_in_transaction(
                lambda conn: self._set_mask_tx(conn, chat_id, user_id, value)
            )
        self._cache.delete((chat_id, user_id))
        return int(updated)

    async def add_mask(self, chat_id: int, user_id: int, mask: int) -> int:
        await self._config.ensure_chat(chat_id)
        value = int(mask)
        try:
            row = await self._db.fetchone(
                "INSERT INTO moderators(chat_id, user_id, permissions) VALUES(?, ?, ?)"
                " ON CONFLICT(chat_id, user_id) DO UPDATE SET permissions = (permissions | excluded.permissions)"
                " RETURNING permissions",
                (chat_id, user_id, value),
            )
            updated = int(row["permissions"]) if row else value
        except sqlite3.Error:
            updated = await self._db.execute_in_transaction(
                lambda conn: self._add_mask_tx(conn, chat_id, user_id, value)
            )
        self._cache.delete((chat_id, user_id))
        return int(updated)

    def _set_mask_tx(self, conn: sqlite3.Connection, chat_id: int, user_id: int, mask: int) -> int:
        conn.execute(
            "INSERT INTO moderators(chat_id, user_id, permissions) VALUES(?, ?, ?)"
            " ON CONFLICT(chat_id, user_id) DO UPDATE SET permissions = excluded.permissions",
            (chat_id, user_id, int(mask)),
        )
        row = conn.execute(
            "SELECT permissions FROM moderators WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id),
        ).fetchone()
        return int(row["permissions"]) if row else int(mask)

    def _add_mask_tx(self, conn: sqlite3.Connection, chat_id: int, user_id: int, mask: int) -> int:
        conn.execute(
            "INSERT INTO moderators(chat_id, user_id, permissions) VALUES(?, ?, ?)"
            " ON CONFLICT(chat_id, user_id) DO UPDATE SET permissions = (permissions | excluded.permissions)",
            (chat_id, user_id, int(mask)),
        )
        row = conn.execute(
            "SELECT permissions FROM moderators WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id),
        ).fetchone()
        return int(row["permissions"]) if row else int(mask)

    async def remove(self, chat_id: int, user_id: int) -> None:
        await self._config.ensure_chat(chat_id)
        await self._db.execute(
            "DELETE FROM moderators WHERE chat_id = ? AND user_id = ?",
            (chat_id, user_id),
        )
        self._cache.delete((chat_id, user_id))

    async def list_moderators(self, chat_id: int) -> list[tuple[int, int]]:
        await self._config.ensure_chat(chat_id)
        rows = await self._db.fetchall(
            "SELECT user_id, permissions FROM moderators WHERE chat_id = ? ORDER BY user_id",
            (chat_id,),
        )
        return [(int(r["user_id"]), int(r["permissions"])) for r in rows]


class AccessController:
    """Проверяет доступ к командам: админские права Telegram или права назначенного модератора."""

    def __init__(self, rights: AdminRightsService, moderators: ModeratorService) -> None:
        self._rights = rights
        self._moderators = moderators

    async def allowed(
        self,
        bot: Bot,
        chat_id: int,
        user_id: int,
        admin_permission: str | None,
        moderator_permission: ModPermission | None,
    ) -> bool:
        if await self._rights.has_permission(
            bot=bot,
            chat_id=chat_id,
            user_id=user_id,
            permission=admin_permission,
        ):
            return True
        if moderator_permission is None:
            return False
        mask = await self._moderators.get_mask(chat_id, user_id)
        return bool(ModPermission(mask) & moderator_permission)

    async def privileged(self, bot: Bot, chat_id: int, user_id: int) -> bool:
        if await self._rights.has_permission(bot=bot, chat_id=chat_id, user_id=user_id, permission=None):
            return True
        return await self._moderators.has_any(chat_id, user_id)


class AdminPermissionFilter(Filter):
    def __init__(self, rights: AdminRightsService, permission: str | None = None) -> None:
        self._rights = rights
        self._permission = permission

    async def __call__(self, message: Message, bot: Bot) -> bool:
        if message.chat.type not in {ChatType.GROUP, ChatType.SUPERGROUP}:
            return False
        if message.from_user is None:
            return False
        return await self._rights.has_permission(
            bot=bot,
            chat_id=message.chat.id,
            user_id=message.from_user.id,
            permission=self._permission,
        )


class NotAdminPermissionFilter(Filter):
    def __init__(self, rights: AdminRightsService, permission: str | None = None) -> None:
        self._rights = rights
        self._permission = permission

    async def __call__(self, message: Message, bot: Bot) -> bool:
        if message.chat.type not in {ChatType.GROUP, ChatType.SUPERGROUP}:
            return False
        if message.from_user is None:
            return True
        allowed = await self._rights.has_permission(
            bot=bot,
            chat_id=message.chat.id,
            user_id=message.from_user.id,
            permission=self._permission,
        )
        return not allowed


class AccessFilter(Filter):
    """Фильтр доступа к командам через Telegram-админство или назначенные права модератора."""

    def __init__(
        self,
        access: AccessController,
        admin_permission: str | None,
        moderator_permission: ModPermission | None,
    ) -> None:
        self._access = access
        self._admin_permission = admin_permission
        self._moderator_permission = moderator_permission

    async def __call__(self, message: Message, bot: Bot) -> bool:
        if message.chat.type not in {ChatType.GROUP, ChatType.SUPERGROUP}:
            return False
        if message.from_user is None:
            return False
        return await self._access.allowed(
            bot=bot,
            chat_id=message.chat.id,
            user_id=message.from_user.id,
            admin_permission=self._admin_permission,
            moderator_permission=self._moderator_permission,
        )


class NotAccessFilter(Filter):
    """Отрицательный фильтр для выдачи сообщения о запрете команды."""

    def __init__(
        self,
        access: AccessController,
        admin_permission: str | None,
        moderator_permission: ModPermission | None,
    ) -> None:
        self._access = access
        self._admin_permission = admin_permission
        self._moderator_permission = moderator_permission

    async def __call__(self, message: Message, bot: Bot) -> bool:
        if message.chat.type not in {ChatType.GROUP, ChatType.SUPERGROUP}:
            return False
        if message.from_user is None:
            return True
        allowed = await self._access.allowed(
            bot=bot,
            chat_id=message.chat.id,
            user_id=message.from_user.id,
            admin_permission=self._admin_permission,
            moderator_permission=self._moderator_permission,
        )
        return not allowed


class NotGroupFilter(Filter):
    async def __call__(self, message: Message) -> bool:
        return message.chat.type not in {ChatType.GROUP, ChatType.SUPERGROUP}


class ResilientMiddleware(BaseMiddleware):
    def __init__(self, actions: TelegramActions) -> None:
        super().__init__()
        self._actions = actions

    async def __call__(
        self,
        handler: Callable[[Any, dict[str, Any]], Awaitable[Any]],
        event: Any,
        data: dict[str, Any],
    ) -> Any:
        try:
            return await handler(event, data)
        except asyncio.CancelledError:
            raise
        except Exception:
            logging.exception("Unhandled exception")
            if isinstance(event, Message):
                try:
                    await self._actions.answer(event, "⚠️ Ошибка при обработке команды.")
                except Exception:
                    pass
            return None


class RateLimitMiddleware(BaseMiddleware):
    """
    Ограничивает количество команд от пользователя в единицу времени.
    """

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        actions: TelegramActions,
        access: AccessController | None = None,
    ) -> None:
        super().__init__()
        self._max_requests = max(1, int(max_requests))
        self._window = max(0.5, float(window_seconds))
        self._actions = actions
        self._access = access
        self._buckets: dict[tuple[int, int], deque[float]] = {}

    async def __call__(
        self,
        handler: Callable[[Message, dict[str, Any]], Awaitable[Any]],
        event: Message,
        data: dict[str, Any],
    ) -> Any:
        message = event
        if message.chat.type not in {ChatType.GROUP, ChatType.SUPERGROUP}:
            return await handler(event, data)
        if message.from_user is None:
            return await handler(event, data)
        if not self._is_command_message(message):
            return await handler(event, data)

        if self._access is not None:
            bot: Bot = data["bot"]
            try:
                if await self._access.privileged(bot, message.chat.id, message.from_user.id):
                    return await handler(event, data)
            except Exception:
                pass

        key = (message.chat.id, message.from_user.id)
        now = time.monotonic()
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = deque()
            self._buckets[key] = bucket

        cutoff = now - self._window
        while bucket and bucket[0] < cutoff:
            bucket.popleft()

        if len(bucket) >= self._max_requests:
            await self._actions.answer(message, "⏳ Слишком часто. Подождите немного.")
            return None

        bucket.append(now)
        return await handler(event, data)

    @staticmethod
    def _is_command_message(message: Message) -> bool:
        text = (message.text or "").lstrip()
        return text.startswith("/")


class ForbiddenWordsMiddleware(BaseMiddleware):
    def __init__(
        self,
        chats: ChatStateManager,
        rights: AdminRightsService,
        moderators: ModeratorService,
        actions: TelegramActions,
    ) -> None:
        super().__init__()
        self._chats = chats
        self._rights = rights
        self._moderators = moderators
        self._actions = actions

    async def __call__(
        self,
        handler: Callable[[Message, dict[str, Any]], Awaitable[Any]],
        event: Message,
        data: dict[str, Any],
    ) -> Any:
        message = event
        if message.chat.type not in {ChatType.GROUP, ChatType.SUPERGROUP}:
            return await handler(event, data)
        if message.from_user is None or message.sender_chat is not None:
            return await handler(event, data)
        if message.text and message.text.lstrip().startswith("/"):
            return await handler(event, data)

        content = (message.text or message.caption or "").strip()
        if not content:
            return await handler(event, data)

        chat_state = self._chats.for_chat(message.chat.id)
        cfg = await chat_state.config()
        if not cfg.filter_enabled or not cfg.forbidden_words:
            return await handler(event, data)

        bot: Bot = data["bot"]
        is_admin = await self._rights.has_permission(
            bot=bot,
            chat_id=message.chat.id,
            user_id=message.from_user.id,
            permission=None,
        )
        if is_admin:
            return await handler(event, data)

        if await self._moderators.has_any(message.chat.id, message.from_user.id):
            return await handler(event, data)

        if cfg.forbidden_words.isdisjoint(tokenize(content)):
            return await handler(event, data)

        await self._actions.delete(message)
        return None


@dataclass(frozen=True, slots=True)
class ResolvedTarget:
    user_id: int
    label: str
    args_text: str


class CommandTargetResolver:
    def resolve(self, message: Message, command: CommandObject) -> ResolvedTarget | None:
        if message.reply_to_message and message.reply_to_message.from_user:
            user = message.reply_to_message.from_user
            args_text = (command.args or "").strip()
            return ResolvedTarget(user_id=user.id, label=user.full_name, args_text=args_text)

        entity = self._find_text_mention_entity(message)
        if entity is not None and message.text:
            user = entity.user
            if user is None:
                return None
            args_text = self._args_around_entity(message, entity)
            return ResolvedTarget(user_id=user.id, label=user.full_name, args_text=args_text)

        return self._from_args(command.args or "")

    def _from_args(self, args: str) -> ResolvedTarget | None:
        tokens = args.split()
        if not tokens:
            return None
        leading, rest = self._split_leading_flags(tokens)
        if not rest:
            return None
        target_token, *tail = rest
        if not target_token.isdigit():
            return None
        user_id = int(target_token)
        args_text = " ".join(leading + tail).strip()
        return ResolvedTarget(user_id=user_id, label=str(user_id), args_text=args_text)

    def _split_leading_flags(self, tokens: list[str]) -> tuple[list[str], list[str]]:
        leading: list[str] = []
        rest = tokens[:]
        while rest and rest[0] in _KNOWN_LEADING_FLAGS:
            leading.append(rest.pop(0))
        return leading, rest

    def _find_text_mention_entity(self, message: Message) -> MessageEntity | None:
        entities = message.entities or []
        command_entity = next((e for e in entities if e.type == MessageEntityType.BOT_COMMAND), None)
        min_offset = command_entity.offset + command_entity.length if command_entity else 0
        candidates = [
            e
            for e in entities
            if e.type == MessageEntityType.TEXT_MENTION and e.user is not None and e.offset >= min_offset
        ]
        return min(candidates, key=lambda e: e.offset) if candidates else None

    def _args_around_entity(self, message: Message, entity: MessageEntity) -> str:
        text = message.text or ""
        surrogate = add_surrogates(text)
        entities = message.entities or []
        command_entity = next((e for e in entities if e.type == MessageEntityType.BOT_COMMAND), None)
        args_start = command_entity.offset + command_entity.length if command_entity else 0
        pre = surrogate[args_start:entity.offset]
        post = surrogate[entity.offset + entity.length :]
        combined = f"{pre} {post}"
        return remove_surrogates(combined).strip()


class TargetResolutionService:
    def __init__(self) -> None:
        self._resolver = CommandTargetResolver()

    async def resolve(self, bot: Bot, message: Message, command: CommandObject) -> ResolvedTarget | None:
        resolved = self._resolver.resolve(message, command)
        if resolved is not None:
            return resolved
        return await self._resolve_username(bot, command.args or "")

    async def _resolve_username(self, bot: Bot, args: str) -> ResolvedTarget | None:
        tokens = args.split()
        if not tokens:
            return None
        leading, rest = self._split_leading_flags(tokens)
        if not rest:
            return None
        target_token, *tail = rest
        if not (target_token.startswith("@") and len(target_token) > 1):
            return None
        user_chat = await with_telegram_retry(bot.get_chat, target_token)
        if user_chat is None:
            return None
        if user_chat.type != ChatType.PRIVATE:
            return None
        parts = [p for p in [getattr(user_chat, "first_name", None), getattr(user_chat, "last_name", None)] if p]
        label = " ".join(parts).strip()
        username = getattr(user_chat, "username", None)
        if not label and username:
            label = f"@{username}"
        if not label:
            label = str(user_chat.id)
        args_text = " ".join(leading + tail).strip()
        return ResolvedTarget(user_id=int(user_chat.id), label=label, args_text=args_text)

    def _split_leading_flags(self, tokens: list[str]) -> tuple[list[str], list[str]]:
        leading: list[str] = []
        rest = tokens[:]
        while rest and rest[0] in _KNOWN_LEADING_FLAGS:
            leading.append(rest.pop(0))
        return leading, rest


@dataclass(frozen=True, slots=True)
class ParsedCommand:
    target: ResolvedTarget
    duration_seconds: int | None
    duration_provided: bool
    revoke_messages: bool
    reason: str


class ModerationCommandParser:
    def parse(self, target: ResolvedTarget, require_duration: bool, allow_revoke: bool) -> ParsedCommand:
        tokens = target.args_text.split()
        revoke_messages = False
        if allow_revoke and tokens:
            tokens, revoke_messages = self._extract_flags(tokens)

        duration_seconds, duration_provided, tokens = self._extract_duration(tokens)

        if require_duration and not duration_provided:
            return ParsedCommand(
                target=target,
                duration_seconds=None,
                duration_provided=False,
                revoke_messages=revoke_messages,
                reason=" ".join(tokens).strip(),
            )

        return ParsedCommand(
            target=target,
            duration_seconds=duration_seconds,
            duration_provided=duration_provided,
            revoke_messages=revoke_messages,
            reason=" ".join(tokens).strip(),
        )

    def parse_reason_only(self, target: ResolvedTarget) -> ParsedCommand:
        return ParsedCommand(
            target=target,
            duration_seconds=None,
            duration_provided=False,
            revoke_messages=False,
            reason=target.args_text.strip(),
        )

    def _extract_flags(self, tokens: list[str]) -> tuple[list[str], bool]:
        remaining: list[str] = []
        revoke = False
        for token in tokens:
            if token in _FLAG_REVOKE:
                revoke = True
            else:
                remaining.append(token)
        return remaining, revoke

    def _extract_duration(self, tokens: list[str]) -> tuple[int | None, bool, list[str]]:
        if not tokens:
            return None, False, tokens
        first = tokens[0].casefold()
        if first in _DURATION_NONE:
            return None, True, tokens[1:]

        first_seconds = parse_duration_seconds(tokens[0])
        if first_seconds is None:
            return None, False, tokens

        total = first_seconds
        consumed = 1

        if tokens[0].isdigit():
            total = clamp_int(total, _MIN_RESTRICT_SECONDS, _MAX_RESTRICT_SECONDS)
            return total, True, tokens[consumed:]

        for token in tokens[1:_MAX_DURATION_TOKENS]:
            if token.isdigit():
                break
            seconds = parse_duration_seconds(token)
            if seconds is None:
                break
            total += seconds
            consumed += 1

        total = clamp_int(total, _MIN_RESTRICT_SECONDS, _MAX_RESTRICT_SECONDS)
        return total, True, tokens[consumed:]


class ModerationService:
    def __init__(self, permissions: ChatPermissionsResolver) -> None:
        self._permissions = permissions

    async def ban(
        self,
        bot: Bot,
        chat_id: int,
        user_id: int,
        seconds: int | None,
        revoke_messages: bool,
    ) -> str | None:
        until_date = _until_date(seconds) if seconds else None
        payload: dict[str, Any] = {"chat_id": chat_id, "user_id": user_id}
        if until_date is not None:
            payload["until_date"] = until_date
        ok = await self._ban_call(bot, payload, revoke_messages)
        return None if ok else "Не удалось выполнить бан. Проверьте права и корректность цели."

    async def _ban_call(self, bot: Bot, payload: dict[str, Any], revoke_messages: bool) -> bool:
        try:
            result = await with_telegram_retry(
                bot.ban_chat_member,
                **payload,
                revoke_messages=revoke_messages,
            )
            if result is not None:
                return True
        except TypeError:
            result = await with_telegram_retry(bot.ban_chat_member, **payload)
            if result is not None:
                return True
        return False

    async def unban(self, bot: Bot, chat_id: int, user_id: int) -> str | None:
        ok = await self._unban_call(bot, chat_id, user_id)
        return None if ok else "Не удалось выполнить разбан. Проверьте права и корректность цели."

    async def _unban_call(self, bot: Bot, chat_id: int, user_id: int) -> bool:
        try:
            result = await with_telegram_retry(
                bot.unban_chat_member,
                chat_id=chat_id,
                user_id=user_id,
                only_if_banned=True,
            )
            if result is not None:
                return True
        except TypeError:
            result = await with_telegram_retry(bot.unban_chat_member, chat_id=chat_id, user_id=user_id)
            if result is not None:
                return True
        return False

    async def mute(self, bot: Bot, chat_id: int, user_id: int, seconds: int | None) -> str | None:
        until_date = _until_date(seconds) if seconds else None
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "user_id": user_id,
            "permissions": ChatPermissions(can_send_messages=False),
        }
        if until_date is not None:
            payload["until_date"] = until_date
        ok = await self._mute_call(bot, payload)
        return None if ok else "Не удалось выполнить мут. Проверьте права и корректность цели."

    async def _mute_call(self, bot: Bot, payload: dict[str, Any]) -> bool:
        try:
            result = await with_telegram_retry(
                bot.restrict_chat_member,
                **payload,
                use_independent_chat_permissions=True,
            )
            if result is not None:
                return True
        except TypeError:
            result = await with_telegram_retry(bot.restrict_chat_member, **payload)
            if result is not None:
                return True
        return False

    async def unmute(self, bot: Bot, chat_id: int, user_id: int) -> str | None:
        permissions = await self._resolve_chat_permissions(bot, chat_id)
        ok = await self._unmute_call(bot, chat_id, user_id, permissions)
        return None if ok else "Не удалось выполнить размут. Проверьте права и корректность цели."

    async def _resolve_chat_permissions(self, bot: Bot, chat_id: int) -> ChatPermissions:
        chat = await with_telegram_retry(bot.get_chat, chat_id)
        base = getattr(chat, "permissions", None) if chat is not None else None
        return self._permissions.normalize(base)

    async def _unmute_call(
        self,
        bot: Bot,
        chat_id: int,
        user_id: int,
        permissions: ChatPermissions,
    ) -> bool:
        try:
            result = await with_telegram_retry(
                bot.restrict_chat_member,
                chat_id=chat_id,
                user_id=user_id,
                permissions=permissions,
                use_independent_chat_permissions=True,
            )
            if result is not None:
                return True
        except TypeError:
            result = await with_telegram_retry(
                bot.restrict_chat_member,
                chat_id=chat_id,
                user_id=user_id,
                permissions=permissions,
            )
            if result is not None:
                return True
        return False


def _until_date(seconds: int) -> datetime:
    return datetime.now(UTC) + timedelta(seconds=int(seconds))


class HtmlFormatter:
    def user_link(self, user_id: int, label: str) -> str:
        safe = html.escape(label.strip() or str(user_id))
        return f'<a href="tg://user?id={user_id}">{safe}</a>'

    def reason_block(self, reason: str) -> str:
        text = reason.strip()
        if not text:
            return ""
        return f"\n📝 Причина: {html.escape(text)}"

    def duration_block(self, seconds: int | None, provided: bool) -> str:
        if not provided:
            return ""
        if seconds is None:
            return "\n♾️ Срок: бессрочно"
        return f"\n⏱️ Срок: {html.escape(format_duration(seconds))}"

    def revoke_block(self, revoke_messages: bool) -> str:
        if not revoke_messages:
            return ""
        return "\n🧹 Очистка сообщений: включена"


class HelpTextBuilder:
    def group_help(self) -> str:
        return (
            "🛡️ Команды модерации\n"
            "Цель: ответ на сообщение или @username или ID или упоминание.\n"
            "Срок: 30m | 2h | 1d | 1w | 1h30m | 1ч 30м | 10 (мин)\n"
            "Бессрочно: 0 | perm | навсегда\n\n"
            "🚫 /ban <цель> <срок> [причина] [-r]\n"
            "🚨 /aban <цель> <срок> [причина] [-r] (бан модератора)\n"
            "🔇 /mute <цель> <срок> [причина]\n"
            "✅ /unban <цель> [причина]\n"
            "🔊 /unmute <цель> [причина]\n"
            "⚠️ /warn <цель> [причина]\n"
            "✅ /unwarn <цель> [причина]\n"
            "📌 /warns <цель>\n"
            "🧽 /reset_warns <цель> [причина]\n\n"
            "⚙️ Настройки (админы или модераторы с правом settings)\n"
            "⚙️ /settings\n"
            "🧹 /filter_on | /filter_off\n"
            "➕ /filter_add <слова>\n"
            "➖ /filter_remove <слова>\n"
            "📚 /filter_list\n"
            "🧼 /cleanup_on | /cleanup_off\n"
            "🧾 Логи модерации\n"
            "🧾 /log_set <@канал|chat_id>\n"
            "🧾 /log_show\n"
            "🧾 /log_off\n"
            "⚠️ /warn_limit <1..20>\n"
            f"🎯 /warn_action {WarnAction.NONE.value}|{WarnAction.MUTE.value}|{WarnAction.BAN.value}\n"
            "⏱️ /warn_time <срок>\n\n"

            "🧩 Модераторы (админы)\n"
            "🧩 /mod_add <цель> [права]\n"
            "🧩 /mod_perms <цель> <права|none>\n"
            "🧩 /mod_remove <цель>\n"
            "🧩 /mod_list\n"
            "🧩 /mod_info <цель>\n"
            "Права: ban mute warn settings all\n\n"
            "Примеры:\n"
            "Ответом: /mute 30m флуд\n"
            "По цели: /ban @user 1d спам -r\n"
            "Модератор: /mod_add @user warn\n"
            "Права: /mod_perms @user ban mute warn"
        )

    def private_help(self) -> str:
        return (
            "🤖 Я бот-модератор для групп и супергрупп.\n"
            "Добавьте меня в чат и выдайте права администратора.\n"
            "В чате используйте /help."
        )


class AuditLogService:
    """Отправляет аудит-логи действий модерации в назначенный канал/чат для каждого чата."""

    def __init__(self, chats: ChatStateManager) -> None:
        self._chats = chats

    async def send(self, bot: Bot, source_message: Message, body: str) -> None:
        cfg = await self._chats.for_chat(source_message.chat.id).config()
        log_chat_id = cfg.log_chat_id
        if log_chat_id is None:
            return
        chat_title = (source_message.chat.title or "").strip()
        chat_label = html.escape(chat_title) if chat_title else str(source_message.chat.id)
        header = f"🧾 Лог\n🏷️ Чат: {chat_label} ({source_message.chat.id})\n\n"
        await with_telegram_retry(
            bot.send_message,
            log_chat_id,
            header + body,
            disable_web_page_preview=True,
        )


class BaseHandlers:
    """Базовые обработчики и общие утилиты для команд модерации и настроек."""
    def __init__(
        self,
        router: Router,
        chats: ChatStateManager,
        rights: AdminRightsService,
        moderators: ModeratorService,
        access: AccessController,
        moderation: ModerationService,
        audit: AuditLogService,
        bot_id: int,
        actions: TelegramActions,
    ) -> None:
        self.router = router
        self.chats = chats
        self.rights = rights
        self.moderators = moderators
        self.access = access
        self.moderation = moderation
        self.audit = audit
        self.bot_id = bot_id
        self.actions = actions

        self.targets = TargetResolutionService()
        self.parser = ModerationCommandParser()
        self.html = HtmlFormatter()
        self.help = HelpTextBuilder()

        self.ban_access = AccessFilter(self.access, "can_restrict_members", ModPermission.BAN)
        self.mute_access = AccessFilter(self.access, "can_restrict_members", ModPermission.MUTE)
        self.warn_access = AccessFilter(self.access, "can_restrict_members", ModPermission.WARN)
        self.settings_access = AccessFilter(self.access, None, ModPermission.SETTINGS)

        self.not_ban_access = NotAccessFilter(self.access, "can_restrict_members", ModPermission.BAN)
        self.not_mute_access = NotAccessFilter(self.access, "can_restrict_members", ModPermission.MUTE)
        self.not_warn_access = NotAccessFilter(self.access, "can_restrict_members", ModPermission.WARN)
        self.not_settings_access = NotAccessFilter(self.access, None, ModPermission.SETTINGS)

        self.admin = AdminPermissionFilter(self.rights)
        self.not_admin = NotAdminPermissionFilter(self.rights)
        self.not_group = NotGroupFilter()

        self._register_base()

    def _register_base(self) -> None:
        self.router.message.register(self.start_help, Command("start", "help"))
        self.router.message.register(
            self.only_group_notice,
            Command(
                "ban",
                "aban",
                "unban",
                "mute",
                "unmute",
                "warn",
                "unwarn",
                "warns",
                "reset_warns",
                "settings",
                "filter_on",
                "filter_off",
                "filter_add",
                "filter_remove",
                "filter_list",
                "cleanup_on",
                "cleanup_off",
                "log_set",
                "log_show",
                "log_off",
                "warn_limit",
                "warn_action",
                "warn_time",
                "mod_add",
                "mod_remove",
                "mod_perms",
                "mod_list",
                "mod_info",
            ),
            self.not_group,
        )
        self.router.message.register(
            self.forbidden_ban_command,
            Command("ban", "aban", "unban"),
            self.not_ban_access,
        )
        self.router.message.register(
            self.forbidden_mute_command,
            Command("mute", "unmute"),
            self.not_mute_access,
        )
        self.router.message.register(
            self.forbidden_warn_command,
            Command("warn", "unwarn", "warns", "reset_warns"),
            self.not_warn_access,
        )
        self.router.message.register(
            self.forbidden_settings_command,
            Command(
                "settings",
                "filter_on",
                "filter_off",
                "filter_add",
                "filter_remove",
                "filter_list",
                "cleanup_on",
                "cleanup_off",
                "log_set",
                "log_show",
                "log_off",
                "warn_limit",
                "warn_action",
                "warn_time",
            ),
            self.not_settings_access,
        )
        self.router.message.register(
            self.forbidden_roles_command,
            Command("mod_add", "mod_remove", "mod_perms", "mod_list", "mod_info"),
            self.not_admin,
        )

    async def start_help(self, message: Message) -> None:
        if message.chat.type in {ChatType.GROUP, ChatType.SUPERGROUP}:
            await self.actions.answer(message, self.help.group_help())
            return
        await self.actions.answer(message, self.help.private_help())

    async def only_group_notice(self, message: Message) -> None:
        await self.actions.answer(message, "ℹ️ Эти команды доступны только в группах.")

    async def forbidden_ban_command(self, message: Message) -> None:
        if message.from_user is None:
            await self.actions.answer(message, "👤 Команды недоступны при анонимной отправке сообщений.")
            return
        await self.actions.answer(message, "⛔ Недостаточно прав для 🚫 ban/🚨 aban. Нужен админ с правом ограничений или модератор с правом ban.")

    async def forbidden_mute_command(self, message: Message) -> None:
        if message.from_user is None:
            await self.actions.answer(message, "👤 Команды недоступны при анонимной отправке сообщений.")
            return
        await self.actions.answer(message, "⛔ Недостаточно прав для 🔇 mute. Нужен админ с правом ограничений или модератор с правом mute.")

    async def forbidden_warn_command(self, message: Message) -> None:
        if message.from_user is None:
            await self.actions.answer(message, "👤 Команды недоступны при анонимной отправке сообщений.")
            return
        await self.actions.answer(message, "⛔ Недостаточно прав для ⚠️ warn. Нужен админ с правом ограничений или модератор с правом warn.")

    async def forbidden_settings_command(self, message: Message) -> None:
        if message.from_user is None:
            await self.actions.answer(message, "👤 Команды недоступны при анонимной отправке сообщений.")
            return
        await self.actions.answer(message, "⛔ Недостаточно прав для ⚙️ настроек. Нужен админ или модератор с правом settings.")

    async def forbidden_roles_command(self, message: Message) -> None:
        if message.from_user is None:
            await self.actions.answer(message, "👤 Команды недоступны при анонимной отправке сообщений.")
            return
        await self.actions.answer(message, "⛔ Управление модераторами доступно только администраторам чата.")

    def actor_link(self, message: Message) -> str:
        if message.from_user is None:
            return "👤 Аноним"
        return self.html.user_link(message.from_user.id, message.from_user.full_name)

    async def send_and_cleanup(self, message: Message, text: str) -> None:
        await self.actions.answer(message, text)
        await self.maybe_cleanup(message)

    async def maybe_cleanup(self, message: Message) -> None:
        state = self.chats.for_chat(message.chat.id)
        cfg = await state.config()
        if not cfg.cleanup_commands:
            return
        await self.actions.delete(message)

    async def bot_can_restrict(self, message: Message, bot: Bot) -> bool:
        allowed = await self.rights.has_permission(
            bot=bot,
            chat_id=message.chat.id,
            user_id=self.bot_id,
            permission="can_restrict_members",
        )
        if not allowed:
            await self.actions.answer(message, "⛔ У бота нет прав на ограничение участников.")
            return False
        return True

    async def precheck_target(self, message: Message, bot: Bot, target_user_id: int) -> bool:
        if target_user_id == self.bot_id:
            await self.actions.answer(message, "🤖 Нельзя применить команду ко мне.")
            return False
        is_target_admin = await self.rights.has_permission(
            bot=bot,
            chat_id=message.chat.id,
            user_id=target_user_id,
            permission=None,
        )
        if is_target_admin:
            await self.actions.answer(message, "🛡️ Нельзя применить команду к администратору.")
            return False
        return True

    def warn_action_label(self, cfg: ChatConfig) -> str:
        if cfg.warn_action == WarnAction.NONE:
            return "нет"
        duration = "бессрочно" if cfg.warn_action_seconds == 0 else format_duration(cfg.warn_action_seconds)
        if cfg.warn_action == WarnAction.MUTE:
            return f"мут ({html.escape(duration)})"
        if cfg.warn_action == WarnAction.BAN:
            return f"бан ({html.escape(duration)})"
        return "нет"

    def format_words(self, words: Sequence[str]) -> str:
        if not words:
            return "—"
        limit = 50
        preview = ", ".join(words[:limit])
        if len(words) > limit:
            preview = f"{preview} … (+{len(words) - limit})"
        return html.escape(preview)


class BanMuteHandlers:
    """Обработчики команд ban/unban/mute/unmute."""
    def __init__(self, base: BaseHandlers) -> None:
        self._b = base
        self._register()

    def _register(self) -> None:
        r = self._b.router
        r.message.register(self.ban, Command("ban"), self._b.ban_access)
        r.message.register(self.aban, Command("aban"), self._b.ban_access)
        r.message.register(self.unban, Command("unban"), self._b.ban_access)
        r.message.register(self.mute, Command("mute"), self._b.mute_access)
        r.message.register(self.unmute, Command("unmute"), self._b.mute_access)

    async def ban(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите цель: ответом, @username, ID или упоминанием.")
            return

        parsed = self._b.parser.parse(target, require_duration=True, allow_revoke=True)
        if not parsed.duration_provided:
            await self._b.actions.answer(
                message,
                "⏱️ Формат: /ban <цель> 1h причина [-r]  или  ответом: /ban 30m причина",
            )
            return

        if not await self._b.precheck_target(message, bot, parsed.target.user_id):
            return

        if await self._b.moderators.has_any(message.chat.id, parsed.target.user_id):
            actor_id = message.from_user.id if message.from_user else 0
            is_actor_admin = await self._b.rights.has_permission(
                bot=bot,
                chat_id=message.chat.id,
                user_id=actor_id,
                permission=None,
            )
            if not is_actor_admin:
                await self._b.actions.answer(
                    message,
                    "🧩 Цель является модератором. Для бана модератора используйте: /aban <цель> <срок> [причина] [-r].",
                )
                return

        if not await self._b.bot_can_restrict(message, bot):
            return

        error = await self._b.moderation.ban(
            bot=bot,
            chat_id=message.chat.id,
            user_id=parsed.target.user_id,
            seconds=parsed.duration_seconds,
            revoke_messages=parsed.revoke_messages,
        )
        if error:
            await self._b.actions.answer(message, f"⚠️ {html.escape(error)}")
            return

        actor = self._b.actor_link(message)
        victim = self._b.html.user_link(parsed.target.user_id, parsed.target.label)
        text = (
            f"🚫 Бан\n"
            f"👮 Модератор: {actor}\n"
            f"👤 Пользователь: {victim}"
            f"{self._b.html.duration_block(parsed.duration_seconds, parsed.duration_provided)}"
            f"{self._b.html.revoke_block(parsed.revoke_messages)}"
            f"{self._b.html.reason_block(parsed.reason)}"
        )
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def aban(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите цель: ответом, @username, ID или упоминанием.")
            return

        parsed = self._b.parser.parse(target, require_duration=True, allow_revoke=True)
        if not parsed.duration_provided:
            await self._b.actions.answer(
                message,
                "⏱️ Формат: /aban <цель> 1h причина [-r]  или  ответом: /aban 30m причина",
            )
            return

        if not await self._b.precheck_target(message, bot, parsed.target.user_id):
            return
        if not await self._b.bot_can_restrict(message, bot):
            return

        if not await self._b.moderators.has_any(message.chat.id, parsed.target.user_id):
            await self._b.actions.answer(
                message,
                "ℹ️ Цель не является модератором. Используйте: /ban <цель> <срок> [причина] [-r].",
            )
            return

        error = await self._b.moderation.ban(
            bot=bot,
            chat_id=message.chat.id,
            user_id=parsed.target.user_id,
            seconds=parsed.duration_seconds,
            revoke_messages=parsed.revoke_messages,
        )
        if error:
            await self._b.actions.answer(message, f"⚠️ {html.escape(error)}")
            return

        await self._b.moderators.remove(message.chat.id, parsed.target.user_id)

        actor = self._b.actor_link(message)
        victim = self._b.html.user_link(parsed.target.user_id, parsed.target.label)
        text = (
            f"🚨 Бан модератора\n"
            f"👮 Инициатор: {actor}\n"
            f"🧩 Модератор: {victim}"
            f"{self._b.html.duration_block(parsed.duration_seconds, parsed.duration_provided)}"
            f"{self._b.html.revoke_block(parsed.revoke_messages)}"
            f"{self._b.html.reason_block(parsed.reason)}"
            "\n🔒 Права модератора сняты."
        )
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def unban(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите пользователя: ответом, @username, ID или упоминанием.")
            return

        parsed = self._b.parser.parse_reason_only(target)
        if not await self._b.bot_can_restrict(message, bot):
            return

        error = await self._b.moderation.unban(bot, message.chat.id, parsed.target.user_id)
        if error:
            await self._b.actions.answer(message, f"⚠️ {html.escape(error)}")
            return

        actor = self._b.actor_link(message)
        victim = self._b.html.user_link(parsed.target.user_id, parsed.target.label)
        text = (
            f"✅ Разбан\n"
            f"👮 Модератор: {actor}\n"
            f"👤 Пользователь: {victim}"
            f"{self._b.html.reason_block(parsed.reason)}"
        )
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def mute(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите цель: ответом, @username, ID или упоминанием.")
            return

        parsed = self._b.parser.parse(target, require_duration=True, allow_revoke=False)
        if not parsed.duration_provided:
            await self._b.actions.answer(
                message,
                "⏱️ Формат: /mute <цель> 30m причина  или  ответом: /mute 10 причина",
            )
            return

        if not await self._b.precheck_target(message, bot, parsed.target.user_id):
            return
        if not await self._b.bot_can_restrict(message, bot):
            return

        error = await self._b.moderation.mute(bot, message.chat.id, parsed.target.user_id, parsed.duration_seconds)
        if error:
            await self._b.actions.answer(message, f"⚠️ {html.escape(error)}")
            return

        actor = self._b.actor_link(message)
        victim = self._b.html.user_link(parsed.target.user_id, parsed.target.label)
        text = (
            f"🔇 Мут\n"
            f"👮 Модератор: {actor}\n"
            f"👤 Пользователь: {victim}"
            f"{self._b.html.duration_block(parsed.duration_seconds, parsed.duration_provided)}"
            f"{self._b.html.reason_block(parsed.reason)}"
        )
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def unmute(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите пользователя: ответом, @username, ID или упоминанием.")
            return

        parsed = self._b.parser.parse_reason_only(target)
        if not await self._b.bot_can_restrict(message, bot):
            return

        error = await self._b.moderation.unmute(bot, message.chat.id, parsed.target.user_id)
        if error:
            await self._b.actions.answer(message, f"⚠️ {html.escape(error)}")
            return

        actor = self._b.actor_link(message)
        victim = self._b.html.user_link(parsed.target.user_id, parsed.target.label)
        text = (
            f"🔊 Размут\n"
            f"👮 Модератор: {actor}\n"
            f"👤 Пользователь: {victim}"
            f"{self._b.html.reason_block(parsed.reason)}"
        )
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)


class WarnHandlers:
    """Обработчики команд warn/unwarn/warns/reset_warns."""
    def __init__(self, base: BaseHandlers) -> None:
        self._b = base
        self._register()

    def _register(self) -> None:
        r = self._b.router
        r.message.register(self.warn, Command("warn"), self._b.warn_access)
        r.message.register(self.unwarn, Command("unwarn"), self._b.warn_access)
        r.message.register(self.warns, Command("warns"), self._b.warn_access)
        r.message.register(self.reset_warns, Command("reset_warns"), self._b.warn_access)

    async def warn(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите пользователя: ответом, @username, ID или упоминанием.")
            return

        parsed = self._b.parser.parse_reason_only(target)
        if parsed.target.user_id == self._b.bot_id:
            await self._b.actions.answer(message, "🤖 Нельзя применить команду ко мне.")
            return

        is_admin = await self._b.rights.has_permission(
            bot=bot,
            chat_id=message.chat.id,
            user_id=parsed.target.user_id,
            permission=None,
        )
        if is_admin:
            await self._b.actions.answer(message, "🛡️ Нельзя выдать предупреждение администратору.")
            return

        state = self._b.chats.for_chat(message.chat.id)
        cfg = await state.config()
        count = await state.warn(parsed.target.user_id)

        actor = self._b.actor_link(message)
        victim = self._b.html.user_link(parsed.target.user_id, parsed.target.label)
        text = (
            f"⚠️ Предупреждение\n"
            f"👮 Модератор: {actor}\n"
            f"👤 Пользователь: {victim}\n"
            f"📌 Всего: {count}/{cfg.warn_limit}"
            f"{self._b.html.reason_block(parsed.reason)}"
        )
        await self._b.actions.answer(message, text)
        await self._b.audit.send(bot, message, text)

        if cfg.warn_action == WarnAction.NONE or count < cfg.warn_limit:
            await self._b.maybe_cleanup(message)
            return

        if not await self._b.bot_can_restrict(message, bot):
            await self._b.maybe_cleanup(message)
            return

        action_text = await self._apply_warn_action(message, bot, state, cfg, parsed.target)
        if action_text:
            await self._b.actions.answer(message, action_text)
            await self._b.audit.send(bot, message, action_text)
        await self._b.maybe_cleanup(message)

    async def unwarn(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите пользователя: ответом, @username, ID или упоминанием.")
            return

        parsed = self._b.parser.parse_reason_only(target)
        state = self._b.chats.for_chat(message.chat.id)
        count = await state.unwarn(parsed.target.user_id)

        actor = self._b.actor_link(message)
        victim = self._b.html.user_link(parsed.target.user_id, parsed.target.label)
        text = (
            f"✅ Снято предупреждение\n"
            f"👮 Модератор: {actor}\n"
            f"👤 Пользователь: {victim}\n"
            f"📌 Осталось: {count}"
            f"{self._b.html.reason_block(parsed.reason)}"
        )
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def warns(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите пользователя: ответом, @username, ID или упоминанием.")
            return

        state = self._b.chats.for_chat(message.chat.id)
        cfg = await state.config()
        count = await state.warnings(target.user_id)

        victim = self._b.html.user_link(target.user_id, target.label)
        text = (
            f"📌 Предупреждения\n"
            f"👤 Пользователь: {victim}\n"
            f"⚠️ Сейчас: {count}/{cfg.warn_limit}\n"
            f"🎯 Автодействие: {self._b.warn_action_label(cfg)}"
        )
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def reset_warns(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите пользователя: ответом, @username, ID или упоминанием.")
            return

        parsed = self._b.parser.parse_reason_only(target)
        state = self._b.chats.for_chat(message.chat.id)
        await state.reset_warnings(parsed.target.user_id)

        actor = self._b.actor_link(message)
        victim = self._b.html.user_link(parsed.target.user_id, parsed.target.label)
        text = (
            f"🧽 Сброс предупреждений\n"
            f"👮 Модератор: {actor}\n"
            f"👤 Пользователь: {victim}"
            f"{self._b.html.reason_block(parsed.reason)}"
        )
        await self._b.send_and_cleanup(message, text)

    async def _apply_warn_action(
        self,
        message: Message,
        bot: Bot,
        state: ChatState,
        cfg: ChatConfig,
        target: ResolvedTarget,
    ) -> str | None:
        user_id = target.user_id
        seconds = cfg.warn_action_seconds or None
        if seconds is not None and seconds < _MIN_RESTRICT_SECONDS:
            seconds = _MIN_RESTRICT_SECONDS

        if cfg.warn_action == WarnAction.MUTE:
            error = await self._b.moderation.mute(bot, message.chat.id, user_id, seconds)
            if error:
                return f"⚠️ Автомут не применён: {html.escape(error)}"
            await state.reset_warnings(user_id)
            return self._auto_action_text(message, target, "🔇 Автодействие: мут", seconds)

        if cfg.warn_action == WarnAction.BAN:
            error = await self._b.moderation.ban(bot, message.chat.id, user_id, seconds, False)
            if error:
                return f"⚠️ Автобан не применён: {html.escape(error)}"
            await state.reset_warnings(user_id)
            return self._auto_action_text(message, target, "🚫 Автодействие: бан", seconds)

        return None

    def _auto_action_text(
        self,
        message: Message,
        target: ResolvedTarget,
        title: str,
        seconds: int | None,
    ) -> str:
        actor = self._b.actor_link(message)
        victim = self._b.html.user_link(target.user_id, target.label)
        duration = self._b.html.duration_block(seconds, True)
        return f"{title}\n👮 Модератор: {actor}\n👤 Пользователь: {victim}{duration}\n🧽 Предупреждения сброшены."


class SettingsHandlers:
    """Обработчики команд настроек чата."""
    def __init__(self, base: BaseHandlers) -> None:
        self._b = base
        self._register()

    def _register(self) -> None:
        r = self._b.router
        r.message.register(self.settings, Command("settings"), self._b.settings_access)
        r.message.register(self.filter_on, Command("filter_on"), self._b.settings_access)
        r.message.register(self.filter_off, Command("filter_off"), self._b.settings_access)
        r.message.register(self.filter_add, Command("filter_add"), self._b.settings_access)
        r.message.register(self.filter_remove, Command("filter_remove"), self._b.settings_access)
        r.message.register(self.filter_list, Command("filter_list"), self._b.settings_access)
        r.message.register(self.cleanup_on, Command("cleanup_on"), self._b.settings_access)
        r.message.register(self.cleanup_off, Command("cleanup_off"), self._b.settings_access)
        r.message.register(self.log_set, Command("log_set"), self._b.settings_access)
        r.message.register(self.log_show, Command("log_show"), self._b.settings_access)
        r.message.register(self.log_off, Command("log_off"), self._b.settings_access)
        r.message.register(self.warn_limit, Command("warn_limit"), self._b.settings_access)
        r.message.register(self.warn_action, Command("warn_action"), self._b.settings_access)
        r.message.register(self.warn_action_time, Command("warn_time"), self._b.settings_access)

    async def settings(self, message: Message) -> None:
        state = self._b.chats.for_chat(message.chat.id)
        cfg = await state.config()
        words = await state.list_forbidden_words()

        filter_status = "включён ✅" if cfg.filter_enabled else "выключен ⛔"
        cleanup_status = "включена ✅" if cfg.cleanup_commands else "выключена ⛔"
        log_status = "не настроен" if cfg.log_chat_id is None else str(cfg.log_chat_id)

        text = (
            "⚙️ Настройки\n"
            f"🧹 Фильтр: {filter_status}\n"
            f"🧾 Запрещённых слов: {len(words)}\n"
            f"🧼 Уборка команд: {cleanup_status}\n"
            f"🧾 Канал логов: {html.escape(log_status)}\n"
            f"⚠️ Лимит предупреждений: {cfg.warn_limit}\n"
            f"🎯 Автодействие: {self._b.warn_action_label(cfg)}\n"
            f"📚 Список: {self._b.format_words(words)}"
        )
        await self._b.send_and_cleanup(message, text)

    async def log_show(self, message: Message) -> None:
        state = self._b.chats.for_chat(message.chat.id)
        cfg = await state.config()
        status = "не настроен" if cfg.log_chat_id is None else str(cfg.log_chat_id)
        await self._b.send_and_cleanup(message, f"🧾 Канал логов: {html.escape(status)}")

    async def log_off(self, message: Message, bot: Bot) -> None:
        state = self._b.chats.for_chat(message.chat.id)
        await state.set_log_chat_id(None)
        await self._b.send_and_cleanup(message, "🧾 Логи выключены ⛔")
        await self._b.audit.send(bot, message, "🧾 Логи отключены")

    async def log_set(self, message: Message, bot: Bot, command: CommandObject) -> None:
        raw = (command.args or "").strip()
        if not raw:
            await self._b.actions.answer(message, "🧾 Пример: /log_set @my_channel  или  /log_set -1001234567890")
            return
        normalized = raw.strip()
        lower = normalized.casefold()
        if lower in {"off", "none", "0", "disable", "выкл", "нет"}:
            state = self._b.chats.for_chat(message.chat.id)
            await state.set_log_chat_id(None)
            await self._b.send_and_cleanup(message, "🧾 Логи выключены ⛔")
            await self._b.audit.send(bot, message, "🧾 Логи отключены")
            return

        target_ref = self._normalize_chat_ref(normalized)
        resolved_id = await self._resolve_log_chat_id(bot, target_ref)
        if resolved_id is None:
            await self._b.actions.answer(
                message,
                "⚠️ Не удалось найти чат/канал. Укажите @username или числовой chat_id.",
            )
            return

        test = await with_telegram_retry(
            bot.send_message,
            resolved_id,
            "🧾 Логи модерации подключены ✅",
            disable_web_page_preview=True,
        )
        if test is None:
            await self._b.actions.answer(
                message,
                "⚠️ Не удалось отправить сообщение в указанный канал/чат. Проверьте, что бот добавлен и имеет право писать.",
            )
            return

        state = self._b.chats.for_chat(message.chat.id)
        await state.set_log_chat_id(resolved_id)
        await self._b.send_and_cleanup(message, f"🧾 Логи подключены ✅\n📌 Куда: {resolved_id}")
        await self._b.audit.send(bot, message, f"🧾 Логи включены\n📌 Куда: {resolved_id}")

    @staticmethod
    def _normalize_chat_ref(value: str) -> str:
        v = value.strip()
        if v.startswith("https://t.me/") or v.startswith("http://t.me/"):
            v = v.split("/", maxsplit=3)[-1]
        if v.startswith("t.me/"):
            v = v.split("/", maxsplit=1)[-1]
        if v and not v.startswith("@") and not (v.lstrip("-").isdigit()):
            v = "@" + v
        return v

    async def _resolve_log_chat_id(self, bot: Bot, ref: str) -> int | None:
        if ref.lstrip("-").isdigit():
            try:
                return int(ref)
            except ValueError:
                return None
        if not ref.startswith("@"):
            return None
        chat = await with_telegram_retry(bot.get_chat, ref)
        if chat is None:
            return None
        if getattr(chat, "type", None) not in {ChatType.CHANNEL, ChatType.GROUP, ChatType.SUPERGROUP}:
            return None
        return int(chat.id)

    async def filter_on(self, message: Message, bot: Bot) -> None:
        state = self._b.chats.for_chat(message.chat.id)
        await state.set_filter_enabled(True)
        text = "🧹 Фильтр включён ✅"
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def filter_off(self, message: Message, bot: Bot) -> None:
        state = self._b.chats.for_chat(message.chat.id)
        await state.set_filter_enabled(False)
        text = "🧹 Фильтр выключен ⛔"
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def filter_add(self, message: Message, bot: Bot, command: CommandObject) -> None:
        words = parse_words((command.args or "").strip())
        if not words:
            await self._b.actions.answer(message, "➕ Укажите слова после команды.")
            return
        state = self._b.chats.for_chat(message.chat.id)
        added = await state.add_forbidden_words(words)
        text = f"➕ Добавлено: {len(added)}\n📚 {self._b.format_words(added)}"
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def filter_remove(self, message: Message, bot: Bot, command: CommandObject) -> None:
        words = parse_words((command.args or "").strip())
        if not words:
            await self._b.actions.answer(message, "➖ Укажите слова после команды.")
            return
        state = self._b.chats.for_chat(message.chat.id)
        removed = await state.remove_forbidden_words(words)
        text = f"➖ Удалено: {len(removed)}\n📚 {self._b.format_words(removed)}"
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def filter_list(self, message: Message) -> None:
        state = self._b.chats.for_chat(message.chat.id)
        words = await state.list_forbidden_words()
        await self._b.send_and_cleanup(message, f"📚 Запрещённые слова: {self._b.format_words(words)}")

    async def cleanup_on(self, message: Message, bot: Bot) -> None:
        state = self._b.chats.for_chat(message.chat.id)
        await state.set_cleanup_commands(True)
        text = "🧼 Уборка команд включена ✅"
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def cleanup_off(self, message: Message, bot: Bot) -> None:
        state = self._b.chats.for_chat(message.chat.id)
        await state.set_cleanup_commands(False)
        text = "🧼 Уборка команд выключена ⛔"
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def warn_limit(self, message: Message, bot: Bot, command: CommandObject) -> None:
        raw = (command.args or "").strip()
        if not raw.isdigit():
            await self._b.actions.answer(message, "⚠️ Пример: /warn_limit 3")
            return
        state = self._b.chats.for_chat(message.chat.id)
        value = await state.set_warn_limit(int(raw))
        text = f"⚠️ Лимит предупреждений: {value}"
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def warn_action(self, message: Message, bot: Bot, command: CommandObject) -> None:
        raw = (command.args or "").strip().casefold()
        mapping = {
            WarnAction.NONE.value: WarnAction.NONE,
            WarnAction.MUTE.value: WarnAction.MUTE,
            WarnAction.BAN.value: WarnAction.BAN,
        }
        action = mapping.get(raw)
        if action is None:
            await self._b.actions.answer(
                message,
                f"🎯 Пример: /warn_action {WarnAction.MUTE.value}  ({WarnAction.NONE.value}|{WarnAction.MUTE.value}|{WarnAction.BAN.value})",
            )
            return
        state = self._b.chats.for_chat(message.chat.id)
        await state.set_warn_action(action)
        cfg = await state.config()
        text = f"🎯 Автодействие: {self._b.warn_action_label(cfg)}"
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def warn_action_time(self, message: Message, bot: Bot, command: CommandObject) -> None:
        raw = (command.args or "").strip()
        raw_cf = raw.casefold()
        if raw_cf in _DURATION_NONE:
            seconds = 0
        else:
            seconds = parse_duration_seconds(raw)
            if seconds is None:
                await self._b.actions.answer(
                    message,
                    "⏱️ Пример: /warn_time 1h30m  или  /warn_time 90  или  /warn_time 0",
                )
                return
        seconds = clamp_int(seconds, 0, _MAX_RESTRICT_SECONDS)
        state = self._b.chats.for_chat(message.chat.id)
        value = await state.set_warn_action_seconds(seconds)
        text = "♾️ Длительность: бессрочно" if value == 0 else f"⏱️ Длительность: {html.escape(format_duration(value))}"
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)


class RoleHandlers:
    """Обработчики команд управления модераторами и их правами."""

    def __init__(self, base: BaseHandlers) -> None:
        self._b = base
        self._register()

    def _register(self) -> None:
        r = self._b.router
        r.message.register(self.mod_add, Command("mod_add"), self._b.admin)
        r.message.register(self.mod_perms, Command("mod_perms"), self._b.admin)
        r.message.register(self.mod_remove, Command("mod_remove"), self._b.admin)
        r.message.register(self.mod_list, Command("mod_list"), self._b.admin)
        r.message.register(self.mod_info, Command("mod_info"), self._b.admin)

    async def mod_add(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите пользователя для назначения модератором.")
            return
        mask = self._mask_from_args(target.args_text) or ModPermission.WARN
        updated = await self._b.moderators.add_mask(message.chat.id, target.user_id, int(mask))
        user_link = self._b.html.user_link(target.user_id, target.label)
        text = (
            "🧩 Модератор обновлён\n"
            f"👤 Пользователь: {user_link}\n"
            f"🔑 Права: {html.escape(format_mod_permissions(updated))}"
        )
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def mod_perms(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите пользователя для настройки прав.")
            return
        mask = self._mask_from_args(target.args_text)
        if mask is None:
            raw = target.args_text.strip().casefold()
            if raw in {"none", "off", "0", "нет"}:
                mask = ModPermission(0)
            else:
                await self._b.actions.answer(
                    message,
                    "🔑 Пример: /mod_perms <цель> ban mute warn  или  /mod_perms <цель> all  или  /mod_perms <цель> none",
                )
                return
        updated = await self._b.moderators.set_mask(message.chat.id, target.user_id, int(mask))
        user_link = self._b.html.user_link(target.user_id, target.label)
        text = (
            "🧩 Права модератора обновлены\n"
            f"👤 Пользователь: {user_link}\n"
            f"🔑 Права: {html.escape(format_mod_permissions(updated))}"
        )
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def mod_remove(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите пользователя для снятия с модераторов.")
            return
        await self._b.moderators.remove(message.chat.id, target.user_id)
        user_link = self._b.html.user_link(target.user_id, target.label)
        text = f"🧩 Модератор снят: {user_link}"
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    async def mod_list(self, message: Message, bot: Bot) -> None:
        rows = await self._b.moderators.list_moderators(message.chat.id)
        if not rows:
            await self._b.send_and_cleanup(message, "🧩 Модераторы не назначены.")
            return
        lines: list[str] = ["🧩 Модераторы"]
        for user_id, mask in rows[:50]:
            label = await self._label(bot, message.chat.id, user_id)
            link = self._b.html.user_link(user_id, label)
            lines.append(f"• {link} — {html.escape(format_mod_permissions(mask))}")
        if len(rows) > 50:
            lines.append(f"… (+{len(rows) - 50})")
        await self._b.send_and_cleanup(message, "\n".join(lines))

    async def mod_info(self, message: Message, bot: Bot, command: CommandObject) -> None:
        target = await self._b.targets.resolve(bot, message, command)
        if target is None:
            await self._b.actions.answer(message, "❓ Укажите пользователя.")
            return
        mask = await self._b.moderators.get_mask(message.chat.id, target.user_id)
        user_link = self._b.html.user_link(target.user_id, target.label)
        text = f"🧩 Права модератора\n👤 Пользователь: {user_link}\n🔑 Права: {html.escape(format_mod_permissions(mask))}"
        await self._b.send_and_cleanup(message, text)
        await self._b.audit.send(bot, message, text)

    def _mask_from_args(self, args: str) -> ModPermission | None:
        return parse_mod_permissions(args)

    async def _label(self, bot: Bot, chat_id: int, user_id: int) -> str:
        member = await with_telegram_retry(bot.get_chat_member, chat_id, user_id)
        user = getattr(member, "user", None) if member is not None else None
        if user is not None and getattr(user, "full_name", None):
            return str(user.full_name)
        return str(user_id)


class ModerationBotApplication:
    """Точка входа приложения: инициализация зависимостей и запуск polling."""
    def __init__(self) -> None:
        self._settings = load_settings()
        self._db = SQLiteBackend(self._settings.database_path, self._settings.db_pool_size)
        self._router = Router()
        self._dp = Dispatcher()
        self._dp.include_router(self._router)
        self._shutdown = asyncio.Event()

    async def run(self) -> None:
        await self._db.initialize()
        actions = TelegramActions()
        permissions = ChatPermissionsResolver()

        self._install_signal_handlers()

        try:
            async with Bot(
                token=self._settings.token,
                default=DefaultBotProperties(parse_mode=ParseMode.HTML),
            ) as bot:
                me = await with_telegram_retry(bot.get_me, retries=3)
                if me is None:
                    raise RuntimeError("Не удалось инициализировать бота. Проверьте BOT_TOKEN и доступ к Telegram API.")

                config_cache = TTLCache[int, ChatConfig](self._settings.config_cache_ttl)
                admin_cache = TTLCache[tuple[int, int], Any](self._settings.admin_cache_ttl)
                moderator_cache = TTLCache[tuple[int, int], int](self._settings.moderator_cache_ttl)

                config_service = ChatConfigService(self._db, config_cache)
                warning_service = WarningService(self._db, config_service)
                rights_service = AdminRightsService(admin_cache)
                moderator_service = ModeratorService(self._db, config_service, moderator_cache)
                access = AccessController(rights_service, moderator_service)
                chats = ChatStateManager(config_service, warning_service)
                moderation = ModerationService(permissions)
                audit = AuditLogService(chats)

                base = BaseHandlers(
                    router=self._router,
                    chats=chats,
                    rights=rights_service,
                    moderators=moderator_service,
                    access=access,
                    moderation=moderation,
                    audit=audit,
                    bot_id=me.id,
                    actions=actions,
                )
                BanMuteHandlers(base)
                WarnHandlers(base)
                SettingsHandlers(base)
                RoleHandlers(base)

                self._dp.update.outer_middleware(ResilientMiddleware(actions))
                self._dp.message.outer_middleware(
                    RateLimitMiddleware(
                        max_requests=self._settings.rate_limit_max,
                        window_seconds=self._settings.rate_limit_window,
                        actions=actions,
                        access=access,
                    )
                )
                self._dp.message.outer_middleware(ForbiddenWordsMiddleware(chats, rights_service, moderator_service, actions))

                polling_task = asyncio.create_task(self._dp.start_polling(bot))
                stop_task = asyncio.create_task(self._shutdown.wait())

                done, pending = await asyncio.wait(
                    {polling_task, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if stop_task in done and polling_task not in done:
                    await self._request_polling_stop(polling_task)

                if stop_task not in done:
                    stop_task.cancel()

                await asyncio.gather(stop_task, return_exceptions=True)
                await asyncio.gather(polling_task, return_exceptions=True)
        finally:
            try:
                await asyncio.shield(self._db.close())
            except Exception:
                logging.exception("DB close failed")

    def _install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._shutdown.set)
            except NotImplementedError:
                continue

    async def _request_polling_stop(self, polling_task: asyncio.Task[Any]) -> None:
        stop = getattr(self._dp, "stop_polling", None)
        if callable(stop):
            result = stop()
            if asyncio.iscoroutine(result):
                await result
            return
        polling_task.cancel()


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    app = ModerationBotApplication()
    await app.run()


if __name__ == "__main__":
    asyncio.run(main())