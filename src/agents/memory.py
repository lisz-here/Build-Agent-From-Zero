from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


@dataclass(frozen=True)
class MemoryItem:
    id: str
    memory_date: str
    domain: str
    content: str
    created_at: datetime
    expires_at: datetime


MAX_DOMAIN_LENGTH = 80


def normalize_domain(value: str) -> str:
    """Canonical form of a domain tag.

    Casefold + internal whitespace collapse so ``Work``, ``work`` and `` work ``
    all address the same conversation thread and the same memory partition.
    Length is enforced by callers that already report errors to the user.
    """
    return " ".join(value.split()).casefold()


def format_deletion(count: int, domain: str | None) -> str:
    """Describe a deletion so the reported scope matches what was deleted.

    ``domain=None`` means every partition of the user. Shared by the CLI and the
    ``forget_memory`` tool so both report the same way.
    """
    scope = "all domains" if domain is None else f"'{domain}'"
    noun = "memory" if count == 1 else "memories"
    return f"Deleted {count} short-term {noun} from {scope}."


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _tokens(text: str) -> set[str]:
    normalized = text.casefold()
    words = set(re.findall(r"[a-z0-9_]{2,}", normalized))
    cjk_runs = re.findall(r"[\u3400-\u9fff]+", normalized)
    for run in cjk_runs:
        words.update(run[index : index + 2] for index in range(len(run) - 1))
    return words


def _redact_sensitive(text: str) -> str:
    patterns = (
        (r"\bsk-[A-Za-z0-9_-]{12,}\b", "[REDACTED_API_KEY]"),
        (r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", "Bearer [REDACTED]"),
        (
            r"(?i)\b(api[_-]?key|access[_-]?token|password|passwd)\b"
            r"\s*[:=]\s*[^\s,;]+",
            r"\1=[REDACTED]",
        ),
        (r"(?:密码|口令|令牌)\s*(?:是|为|[:=])\s*[^\s,，;；]+", "敏感信息=[REDACTED]"),
    )
    for pattern, replacement in patterns:
        text = re.sub(pattern, replacement, text)
    return text


class ShortTermMemory:
    """SQLite-backed, expiring memory shared across conversation domains."""

    def __init__(
        self,
        path: Path,
        *,
        ttl_hours: float = 24,
        timezone_name: str = "Asia/Shanghai",
        max_items_per_user_per_day: int = 0,
        cross_domain: bool = True,
    ) -> None:
        if ttl_hours <= 0:
            raise ValueError("memory.ttl_hours must be greater than zero")
        if max_items_per_user_per_day < 0:
            raise ValueError(
                "memory.max_items_per_user_per_day cannot be less than zero"
            )
        try:
            self.timezone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown memory timezone: {timezone_name}") from exc
        self.path = path
        self.ttl = timedelta(hours=ttl_hours)
        self.max_items_per_user_per_day = max_items_per_user_per_day
        self.cross_domain = cross_domain
        self._lock = Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS short_term_memory (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    memory_date TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(short_term_memory)"
                ).fetchall()
            }
            if "memory_date" not in columns:
                connection.execute(
                    "ALTER TABLE short_term_memory ADD COLUMN memory_date TEXT"
                )
                connection.execute(
                    """
                    UPDATE short_term_memory
                    SET memory_date = substr(created_at, 1, 10)
                    WHERE memory_date IS NULL
                    """
                )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memory_user_expiry
                ON short_term_memory(user_id, expires_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memory_user_day
                ON short_term_memory(user_id, memory_date)
                """
            )
            self._normalize_stored_domains(connection)

    @staticmethod
    def _normalize_stored_domains(connection: sqlite3.Connection) -> None:
        """Rewrite domain tags written before normalization existed.

        Rows used to store the raw user input, so ``Work`` and ``work`` lived in
        two partitions that are now addressable as one. Casefold can't be done
        in SQLite for non-ASCII, so the rewrite runs through Python. Idempotent:
        after the first pass every tag already equals its canonical form.
        """
        domains = [
            row["domain"]
            for row in connection.execute(
                "SELECT DISTINCT domain FROM short_term_memory"
            ).fetchall()
        ]
        for domain in domains:
            normalized = normalize_domain(domain)
            if normalized != domain and normalized:
                connection.execute(
                    "UPDATE short_term_memory SET domain = ? WHERE domain = ?",
                    (normalized, domain),
                )

    def remember(self, user_id: str, domain: str, content: str) -> MemoryItem:
        user_id = user_id.strip()
        domain = normalize_domain(domain)
        content = _redact_sensitive(content.strip())
        if not user_id:
            raise ValueError("user_id cannot be empty")
        if not domain:
            raise ValueError("memory domain cannot be empty")
        if not content:
            raise ValueError("memory content cannot be empty")
        now = _utc_now()
        memory_date = now.astimezone(self.timezone).date().isoformat()
        item = MemoryItem(
            id=f"{memory_date}_{uuid4().hex}",
            memory_date=memory_date,
            domain=domain,
            content=content[:8000],
            created_at=now,
            expires_at=now + self.ttl,
        )
        with self._lock, self._connect() as connection:
            self._purge_expired(connection, now)
            connection.execute(
                """
                INSERT INTO short_term_memory
                    (id, user_id, memory_date, domain, content, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.id,
                    user_id,
                    item.memory_date,
                    domain,
                    item.content,
                    item.created_at.isoformat(),
                    item.expires_at.isoformat(),
                ),
            )
            if self.max_items_per_user_per_day:
                connection.execute(
                    """
                    DELETE FROM short_term_memory
                    WHERE user_id = ? AND memory_date = ? AND id NOT IN (
                        SELECT id FROM short_term_memory
                        WHERE user_id = ? AND memory_date = ?
                        ORDER BY created_at DESC
                        LIMIT ?
                    )
                    """,
                    (
                        user_id,
                        memory_date,
                        user_id,
                        memory_date,
                        self.max_items_per_user_per_day,
                    ),
                )
        return item

    def recall(
        self,
        user_id: str,
        query: str = "",
        *,
        domain: str | None = None,
        preferred_domain: str | None = None,
        limit: int = 6,
    ) -> list[MemoryItem]:
        if limit <= 0:
            return []
        query_domain = normalize_domain(domain) if domain is not None else None
        query_domain = query_domain or None
        preferred = normalize_domain(preferred_domain) if preferred_domain else None
        preferred = preferred or None
        if not self.cross_domain and query_domain is None:
            # Domain isolation: never read rows from a partition other than the
            # caller's own. Without a preferred domain there is nothing to scope
            # to, so the search stays unscoped rather than silently wrong.
            query_domain = preferred

        now = _utc_now()
        with self._lock, self._connect() as connection:
            self._purge_expired(connection, now)
            parameters: list[object] = [user_id, now.isoformat()]
            domain_clause = ""
            if query_domain is not None:
                domain_clause = " AND domain = ?"
                parameters.append(query_domain)
            rows = connection.execute(
                f"""
                SELECT id, memory_date, domain, content, created_at, expires_at
                FROM short_term_memory
                WHERE user_id = ? AND expires_at > ?{domain_clause}
                ORDER BY created_at DESC
                """,
                parameters,
            ).fetchall()

        items = [self._row_to_item(row) for row in rows]
        query_tokens = _tokens(query)
        if not query_tokens:
            return items[:limit]

        def score(item: MemoryItem) -> tuple[float, datetime]:
            item_tokens = _tokens(item.content)
            overlap = len(query_tokens & item_tokens) / max(len(query_tokens), 1)
            domain_bonus = 0.05 if item.domain == preferred else 0.0
            return overlap + domain_bonus, item.created_at

        def sort_key(item: MemoryItem) -> tuple[float, float]:
            # Higher score first; on a tie the newer fragment wins, matching the
            # behaviour the README already documented.
            value, created_at = score(item)
            return (-value, -created_at.timestamp())

        relevant = [item for item in items if query_tokens & _tokens(item.content)]
        return sorted(relevant, key=sort_key)[:limit]

    def forget(self, user_id: str, domain: str | None = None) -> int:
        selected_domain: str | None = None
        if domain is not None:
            selected_domain = normalize_domain(domain)
            if not selected_domain:
                # ``forget(user, "")`` must never widen into "delete everything".
                raise ValueError("memory domain cannot be empty")
        with self._lock, self._connect() as connection:
            if selected_domain is None:
                cursor = connection.execute(
                    "DELETE FROM short_term_memory WHERE user_id = ?", (user_id,)
                )
            else:
                cursor = connection.execute(
                    "DELETE FROM short_term_memory WHERE user_id = ? AND domain = ?",
                    (user_id, selected_domain),
                )
            return cursor.rowcount

    def domains(self, user_id: str) -> list[tuple[str, int]]:
        """List the partitions that currently hold unexpired memories.

        Returns ``(domain, count)`` pairs ordered by domain name. Without this,
        the only way to discover a domain was to scan ``recall`` output for the
        ``[domain]`` prefix, which hid empty-but-existing conversations.
        """
        now = _utc_now()
        with self._lock, self._connect() as connection:
            self._purge_expired(connection, now)
            rows = connection.execute(
                """
                SELECT domain, COUNT(*) AS item_count
                FROM short_term_memory
                WHERE user_id = ? AND expires_at > ?
                GROUP BY domain
                ORDER BY domain
                """,
                (user_id, now.isoformat()),
            ).fetchall()
        return [(row["domain"], row["item_count"]) for row in rows]

    @staticmethod
    def _purge_expired(connection: sqlite3.Connection, now: datetime) -> None:
        connection.execute(
            "DELETE FROM short_term_memory WHERE expires_at <= ?", (now.isoformat(),)
        )

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            id=row["id"],
            memory_date=row["memory_date"],
            domain=row["domain"],
            content=row["content"],
            created_at=datetime.fromisoformat(row["created_at"]),
            expires_at=datetime.fromisoformat(row["expires_at"]),
        )
