
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Generic, TypeVar

from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNotFound,
    TelegramRetryAfter,
)

K = TypeVar("K")
V = TypeVar("V")
T = TypeVar("T")

_WORD_SPLIT_RE = re.compile(r"[,\s]+")
_DURATION_TOKEN_RE = re.compile(r"(\d+)([smhdwсмчднм])", flags=re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Settings:
    token: str
    database_path: Path
    db_pool_size: int
    admin_cache_ttl: int
    config_cache_ttl: int
    moderator_cache_ttl: int
    rate_limit_max: int
    rate_limit_window: float


def load_settings() -> Settings:
    token = os.getenv("BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("BOT_TOKEN is required")

    database_path = Path(os.getenv("BOT_DB_PATH", "moderator.sqlite3")).expanduser()
    db_pool_size = max(1, int(os.getenv("DB_POOL_SIZE", "4")))

    admin_cache_ttl = max(1, int(os.getenv("ADMIN_CACHE_TTL", "60")))
    config_cache_ttl = max(1, int(os.getenv("CONFIG_CACHE_TTL", "30")))
    moderator_cache_ttl = max(1, int(os.getenv("MOD_CACHE_TTL", "60")))

    rate_limit_max = max(1, int(os.getenv("RATE_LIMIT_MAX", "6")))
    rate_limit_window = float(os.getenv("RATE_LIMIT_WINDOW", "10"))

    return Settings(
        token=token,
        database_path=database_path,
        db_pool_size=db_pool_size,
        admin_cache_ttl=admin_cache_ttl,
        config_cache_ttl=config_cache_ttl,
        moderator_cache_ttl=moderator_cache_ttl,
        rate_limit_max=rate_limit_max,
        rate_limit_window=rate_limit_window,
    )


def clamp_int(value: int, minimum: int, maximum: int) -> int:
    if value < minimum:
        return minimum
    if value > maximum:
        return maximum
    return value


def normalize_word(value: str) -> str:
    cleaned = re.sub(r"^[\W_]+|[\W_]+$", "", value, flags=re.UNICODE)
    return cleaned.strip().casefold()


def parse_words(value: str) -> list[str]:
    words = [normalize_word(x) for x in _WORD_SPLIT_RE.split(value)]
    return [w for w in words if w]


def parse_duration_seconds(value: str) -> int | None:
    text = value.strip()
    if not text:
        return None
    if text.isdigit():
        minutes = int(text)
        return minutes * 60 if minutes > 0 else None
    pos = 0
    total = 0
    for match in _DURATION_TOKEN_RE.finditer(text):
        if match.start() != pos:
            return None
        amount = int(match.group(1))
        unit = match.group(2).casefold()
        seconds = _unit_to_seconds(amount, unit)
        if seconds is None:
            return None
        total += seconds
        pos = match.end()
    if pos != len(text):
        return None
    return total if total > 0 else None


def format_duration(seconds: int) -> str:
    value = max(0, int(seconds))
    units: list[tuple[str, int]] = [
        ("н", 604800),
        ("д", 86400),
        ("ч", 3600),
        ("м", 60),
        ("с", 1),
    ]
    parts: list[str] = []
    remainder = value
    for label, unit_seconds in units:
        if remainder < unit_seconds:
            continue
        qty = remainder // unit_seconds
        remainder -= qty * unit_seconds
        parts.append(f"{qty}{label}")
        if len(parts) >= 3:
            break
    return " ".join(parts) if parts else "0с"


def _unit_to_seconds(amount: int, unit: str) -> int | None:
    if amount <= 0:
        return None
    if unit in {"s", "с"}:
        return amount
    if unit in {"m", "м"}:
        return amount * 60
    if unit in {"h", "ч"}:
        return amount * 3600
    if unit in {"d", "д"}:
        return amount * 86400
    if unit in {"w", "н"}:
        return amount * 604800
    return None


class TTLCache(Generic[K, V]):
    def __init__(self, ttl_seconds: int, maxsize: int = 4096) -> None:
        self._ttl = max(1, int(ttl_seconds))
        self._maxsize = max(1, int(maxsize))
        self._items: dict[K, tuple[float, V]] = {}

    def get(self, key: K) -> V | None:
        item = self._items.get(key)
        if item is None:
            return None
        expires_at, value = item
        if expires_at <= time.monotonic():
            self._items.pop(key, None)
            return None
        return value

    def set(self, key: K, value: V) -> None:
        if len(self._items) >= self._maxsize:
            self._prune()
        self._items[key] = (time.monotonic() + self._ttl, value)

    def delete(self, key: K) -> None:
        self._items.pop(key, None)

    def clear(self) -> None:
        self._items.clear()

    def _prune(self) -> None:
        now = time.monotonic()
        expired = [k for k, (exp, _) in self._items.items() if exp <= now]
        for k in expired:
            self._items.pop(k, None)
        if len(self._items) <= self._maxsize:
            return
        overflow = len(self._items) - self._maxsize
        for k in list(self._items.keys())[:overflow]:
            self._items.pop(k, None)


async def with_telegram_retry(
    func: Callable[..., Awaitable[T]],
    *args: Any,
    retries: int = 1,
    retry_max_delay: float = 30.0,
    **kwargs: Any,
) -> T | None:
    """
    Универсальная обёртка для Telegram API вызовов с повтором при TelegramRetryAfter.
    Неретрайбл ошибки TelegramBadRequest и TelegramForbiddenError приводят к None.
    """
    attempt = 0
    while True:
        try:
            return await func(*args, **kwargs)
        except TelegramRetryAfter as e:
            if attempt >= retries:
                return None
            attempt += 1
            delay = float(getattr(e, "retry_after", 1))
            delay = max(0.0, min(delay, retry_max_delay))
            await asyncio.sleep(delay)
        except (TelegramBadRequest, TelegramForbiddenError, TelegramNotFound) as e:
            logging.warning("Telegram API error: %s", e)
            return None
        except TelegramAPIError as e:
            logging.warning("Telegram API error: %s", e)
            return None
