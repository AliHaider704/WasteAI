# File: server/app/cache.py
"""SQLite result cache: SHA-256 of resized image + lang, TTL 7 days, JSON only."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

TTL_SECONDS = 7 * 24 * 3600
FEEDBACK_TTL_SECONDS = 90 * 24 * 3600
FEEDBACK_MAX_ROWS = 50_000
PURGE_INTERVAL_SECONDS = 3600.0
_purge_lock = threading.Lock()
_last_purge_at = 0.0
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS result_cache("
    "key TEXT PRIMARY KEY, result TEXT NOT NULL, ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS issued(request_id TEXT PRIMARY KEY, ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS feedback("
    "request_id TEXT NOT NULL, correct_category_id TEXT NOT NULL, ts INTEGER NOT NULL)",
)


def db_path() -> str:
    default = Path(__file__).resolve().parents[1] / "data" / "app.db"
    return os.getenv("DB_PATH", str(default))


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(db_path(), timeout=5)
    for stmt in _SCHEMA:
        conn.execute(stmt)
    return conn


def make_key(resized_image: bytes, lang: str, version: str = "") -> str:
    digest = hashlib.sha256(resized_image).hexdigest()
    return f"{digest}:{lang}:{version}" if version else f"{digest}:{lang}"


def _get(key: str) -> dict | None:
    conn = connect()
    try:
        row = conn.execute(
            "SELECT result, ts FROM result_cache WHERE key=?", (key,)
        ).fetchone()
        if row is None:
            return None
        if time.time() - row[1] > TTL_SECONDS:
            conn.execute("DELETE FROM result_cache WHERE key=?", (key,))
            conn.commit()
            return None
        return json.loads(row[0])
    finally:
        conn.close()


def _put(key: str, result: dict) -> None:
    conn = connect()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO result_cache(key, result, ts) VALUES(?,?,?)",
            (key, json.dumps(result, ensure_ascii=False), int(time.time())),
        )
        conn.commit()
    finally:
        conn.close()


def _purge_conn(conn: sqlite3.Connection, now: int) -> int:
    conn.execute("DELETE FROM issued WHERE ts < ?", (now - TTL_SECONDS,))
    cur = conn.execute("DELETE FROM result_cache WHERE ts < ?", (now - TTL_SECONDS,))
    conn.execute("DELETE FROM feedback WHERE ts < ?", (now - FEEDBACK_TTL_SECONDS,))
    conn.execute(
        "DELETE FROM feedback WHERE rowid NOT IN ("
        "SELECT rowid FROM feedback ORDER BY ts DESC, rowid DESC LIMIT ?)",
        (FEEDBACK_MAX_ROWS,),
    )
    return cur.rowcount


def _should_purge() -> bool:
    now_m = time.monotonic()
    with _purge_lock:
        return _last_purge_at == 0.0 or now_m - _last_purge_at >= PURGE_INTERVAL_SECONDS


def _mark_purged() -> None:
    global _last_purge_at
    with _purge_lock:
        _last_purge_at = time.monotonic()


def _record_issued(request_id: str) -> None:
    conn = connect()
    did_purge = False
    try:
        now = int(time.time())
        conn.execute(
            "INSERT OR REPLACE INTO issued(request_id, ts) VALUES(?,?)",
            (request_id, now),
        )
        if _should_purge():
            _purge_conn(conn, now)
            did_purge = True
        conn.commit()
    finally:
        conn.close()
    if did_purge:
        _mark_purged()


def _is_issued(request_id: str) -> bool:
    conn = connect()
    try:
        row = conn.execute(
            "SELECT 1 FROM issued WHERE request_id=? AND ts>=?",
            (request_id, int(time.time()) - TTL_SECONDS),
        ).fetchone()
        return row is not None
    finally:
        conn.close()


def _purge() -> int:
    global _last_purge_at
    conn = connect()
    try:
        count = _purge_conn(conn, int(time.time()))
        conn.commit()
        with _purge_lock:
            _last_purge_at = time.monotonic()
        return count
    finally:
        conn.close()


async def get(key: str) -> dict | None:
    """Cached result or None. Caller must set a fresh request_id/elapsed_ms."""
    try:
        return await asyncio.to_thread(_get, key)
    except sqlite3.Error:
        return None


async def put(key: str, result: dict) -> None:
    """Store only status ok/uncertain results. Never store images."""
    try:
        await asyncio.to_thread(_put, key, result)
    except sqlite3.Error:
        pass


async def purge_expired() -> int:
    try:
        return await asyncio.to_thread(_purge)
    except sqlite3.Error:
        return 0


async def record_issued(request_id: str) -> None:
    """Remember a request_id the server returned with a result (feedback allow-list)."""
    try:
        await asyncio.to_thread(_record_issued, request_id)
    except sqlite3.Error:
        pass


async def is_issued(request_id: str) -> bool:
    """True if the server issued this id within the last 7 days."""
    try:
        return await asyncio.to_thread(_is_issued, request_id)
    except sqlite3.Error:
        return False
