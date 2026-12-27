"""Thread-safe in-memory per-IP sliding-window rate limiter for FastAPI."""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable

from fastapi import HTTPException, Request, status

DEFAULT_RATE_LIMIT_PER_MINUTE = 15
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_EXCEEDED_DETAIL = "Demasiadas solicitudes. Intenta de nuevo en unos segundos."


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


def enforce_triage_rate_limit(request: Request) -> None:
    """FastAPI dependency enforcing per-IP sliding-window rate limits on triage endpoints."""
    limiter = _resolve_limiter(request)
    client_ip = get_client_ip(request)
    allowed, retry_after = limiter.check(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=RATE_LIMIT_EXCEEDED_DETAIL,
            headers={"Retry-After": str(retry_after)},
        )
