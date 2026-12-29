"""Dual-layer rate limiting: in-memory per-IP burst + persistent PostgreSQL daily quotas.

Protects public portfolio deployments (Cloud Run scale-to-zero) against cost spikes:
1. Per-IP sliding window in memory (default: 6 req / 60s) stops rapid bursts.
2. Persistent PostgreSQL daily quota (`daily_usage_quota`, storing only SHA-256
   hashed IP keys for GDPR hygiene) survives container restarts:
   - Per-IP daily cap (default: 15 messages/day)
   - Global daily cap (default: 200 messages/day)
3. Developer bypass: localhost (`127.0.0.1` / `::1`) is bypassed automatically in
   local dev, and an optional `DEV_BYPASS_TOKEN` (`X-Dev-Token` header or
   `?dev_token=` query param) bypasses limits in production for the owner.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException, Request, status

DEFAULT_RATE_LIMIT_PER_MINUTE = 6
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60
DEFAULT_DAILY_LIMIT_PER_IP = 15
DEFAULT_DAILY_LIMIT_GLOBAL = 200
LOCALHOST_IPS = frozenset({"127.0.0.1", "::1", "localhost"})

RATE_LIMIT_EXCEEDED_DETAIL = "Demasiadas solicitudes. Intenta de nuevo en unos segundos."

_INCREMENT_QUOTA_SQL = """
INSERT INTO daily_usage_quota (usage_date, subject_key, request_count)
VALUES (CURRENT_DATE, %s, 1)
ON CONFLICT (usage_date, subject_key)
DO UPDATE SET request_count = daily_usage_quota.request_count + 1
RETURNING request_count;
"""


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter with zero external dependencies."""

    def __init__(
        self,
        max_requests: int = DEFAULT_RATE_LIMIT_PER_MINUTE,
        window_seconds: int = DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
        time_func: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests <= 0:
            raise ValueError("max_requests must be a positive integer")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be a positive integer")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._time_func = time_func
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> tuple[bool, int]:
        """Record a request for `key` if allowed.

        Returns:
            `(allowed, retry_after_seconds)`. When allowed, `retry_after_seconds` is `0`.
        """
        now = self._time_func()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                remaining = self.window_seconds - (now - bucket[0])
                retry_after = max(1, math.ceil(remaining))
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear all tracked client request windows (useful in unit tests)."""
        with self._lock:
            self._buckets.clear()


_app_limiter_init_lock = threading.Lock()
triage_rate_limiter = InMemoryRateLimiter(
    max_requests=DEFAULT_RATE_LIMIT_PER_MINUTE,
    window_seconds=DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
)


def get_client_ip(request: Request) -> str:
    """Extract client IP, respecting X-Forwarded-For (Cloud Run load balancer)."""
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        first_ip = forwarded_for.split(",")[0].strip()
        if first_ip:
            return first_ip

    if request.client and request.client.host:
        return request.client.host

    return "unknown"


def _resolve_limiter(request: Request) -> InMemoryRateLimiter:
    """Resolve the active limiter from `app.state`, lazily configuring from settings if present."""
    limiter = getattr(request.app.state, "rate_limiter", None)
    if limiter is not None:
        return limiter

    settings = getattr(request.app.state, "settings", None)
    if settings is not None:
        with _app_limiter_init_lock:
            limiter = getattr(request.app.state, "rate_limiter", None)
            if limiter is None:
                limiter = InMemoryRateLimiter(
                    max_requests=settings.rate_limit_per_minute,
                    window_seconds=settings.rate_limit_window_seconds,
                )
                request.app.state.rate_limiter = limiter
            return limiter

    return triage_rate_limiter


def _hash_ip(client_ip: str) -> str:
    """Return a GDPR-safe SHA-256 prefix for daily quota tracking."""
    digest = hashlib.sha256(client_ip.encode("utf-8")).hexdigest()[:32]
    return f"ip:{digest}"


def _is_dev_bypass(request: Request, client_ip: str) -> bool:
    """Allow unrestricted usage for localhost dev and optional owner bypass token."""
    settings = getattr(request.app.state, "settings", None)
    bypass_localhost = (
        getattr(settings, "rate_limit_bypass_localhost", True)
        if settings is not None
        else True
    )
    if bypass_localhost and client_ip in LOCALHOST_IPS:
        return True

    expected_token = getattr(settings, "dev_bypass_token", None) if settings is not None else None
    if expected_token:
        provided = (
            request.headers.get("x-dev-token")
            or request.query_params.get("dev_token")
            or ""
        )
        if provided and hmac.compare_digest(provided, expected_token):
            return True

    return False


def _enforce_daily_postgres_quota(
    db_pool: Any,
    client_ip: str,
    per_ip_limit: int,
    global_limit: int,
) -> None:
    """Enforce persistent per-IP and global daily limits in PostgreSQL."""
    ip_key = _hash_ip(client_ip)
    with db_pool.connection() as conn:
        ip_row = conn.execute(_INCREMENT_QUOTA_SQL, (ip_key,)).fetchone()
        ip_count = int(ip_row[0]) if ip_row else 0
        if ip_count > per_ip_limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    f"Has alcanzado el límite diario de la demo ({per_ip_limit} mensajes/día). "
                    "¡Gracias por probar NovaPay!"
                ),
                headers={"Retry-After": "86400"},
            )

        global_row = conn.execute(_INCREMENT_QUOTA_SQL, ("global",)).fetchone()
        global_count = int(global_row[0]) if global_row else 0
        if global_count > global_limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    "La demo ha alcanzado su límite diario global de uso. "
                    "Vuelve mañana, ¡gracias por probar NovaPay!"
                ),
                headers={"Retry-After": "86400"},
            )


def enforce_triage_rate_limit(request: Request) -> None:
    """FastAPI dependency enforcing burst + persistent daily quotas (with dev bypass)."""
    client_ip = get_client_ip(request)
    if _is_dev_bypass(request, client_ip):
        return

    limiter = _resolve_limiter(request)
    allowed, retry_after = limiter.check(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=RATE_LIMIT_EXCEEDED_DETAIL,
            headers={"Retry-After": str(retry_after)},
        )

    db_pool = getattr(request.app.state, "db_pool", None)
    if db_pool is not None:
        settings = getattr(request.app.state, "settings", None)
        per_ip_limit = (
            getattr(settings, "daily_limit_per_ip", DEFAULT_DAILY_LIMIT_PER_IP)
            if settings is not None
            else DEFAULT_DAILY_LIMIT_PER_IP
        )
        global_limit = (
            getattr(settings, "daily_limit_global", DEFAULT_DAILY_LIMIT_GLOBAL)
            if settings is not None
            else DEFAULT_DAILY_LIMIT_GLOBAL
        )
        _enforce_daily_postgres_quota(
            db_pool=db_pool,
            client_ip=client_ip,
            per_ip_limit=per_ip_limit,
            global_limit=global_limit,
        )
