"""Unit tests for per-IP sliding-window rate limiting on triage endpoints."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.agent.schemas import TriageDecision
from app.api.routes import router
from app.core.rate_limit import InMemoryRateLimiter, triage_rate_limiter


class _FakeGraph:
    def get_state(self, config):
        return SimpleNamespace(
            values={
                "final_decision": TriageDecision(
                    decision="AUTO_APPROVE",
                    decided_by="llm_policy",
                    transaction_id="TXN-9002",
                    citations=["NP-DUP-2.1"],
                    risk_flags=[],
                    internal_reasoning="Duplicate charge confirmed.",
                    customer_response="Hemos aprobado el reembolso del cargo duplicado.",
                )
            },
            next=(),
        )

    def invoke(self, state, config):
        return {
            "final_decision": TriageDecision(
                decision="AUTO_APPROVE",
                decided_by="llm_policy",
                transaction_id="TXN-9002",
                citations=["NP-DUP-2.1"],
                risk_flags=[],
                internal_reasoning="Duplicate charge confirmed.",
                customer_response="Hemos aprobado el reembolso del cargo duplicado.",
            )
        }

    def stream(self, state, config, stream_mode="updates"):
        return iter(())


class _FakeAIClient:
    def start_trace(self, **kwargs):
        return nullcontext(None)


VALID_PAYLOAD = {
    "account_id": "ACC-1001",
    "ticket_text": "Me han cobrado dos veces en Zara Online el mismo día.",
}


def _make_test_app(limiter: InMemoryRateLimiter | None = None) -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    app.state.graph = _FakeGraph()
    app.state.ai_client = _FakeAIClient()
    if limiter is not None:
        app.state.rate_limiter = limiter
    return app


def test_requests_within_limit_succeed():
    limiter = InMemoryRateLimiter(max_requests=3, window_seconds=60)
    client = TestClient(_make_test_app(limiter))

    for _ in range(3):
        resp = client.post("/disputes/triage", json=VALID_PAYLOAD)
        assert resp.status_code == 200
        assert resp.json()["decision"] == "AUTO_APPROVE"


def test_exceeding_limit_returns_429_with_retry_after():
    now = [100.0]
    limiter = InMemoryRateLimiter(
        max_requests=2,
        window_seconds=60,
        time_func=lambda: now[0],
    )
    client = TestClient(_make_test_app(limiter))

    assert client.post("/disputes/triage", json=VALID_PAYLOAD).status_code == 200
    now[0] = 110.0
    assert client.post("/disputes/triage", json=VALID_PAYLOAD).status_code == 200

    now[0] = 115.0
    blocked = client.post("/disputes/triage", json=VALID_PAYLOAD)
    assert blocked.status_code == 429
    assert blocked.json()["detail"] == "Demasiadas solicitudes. Intenta de nuevo en unos segundos."
    assert "Retry-After" in blocked.headers
    assert int(blocked.headers["Retry-After"]) == 45

    # Once the first request slides out of the 60s window, the client is allowed again
    now[0] = 160.1
    allowed_again = client.post("/disputes/triage", json=VALID_PAYLOAD)
    assert allowed_again.status_code == 200


def test_distinct_x_forwarded_for_ips_have_independent_buckets():
    limiter = InMemoryRateLimiter(max_requests=2, window_seconds=60)
    client = TestClient(_make_test_app(limiter))

    ip_a_headers = {"X-Forwarded-For": "203.0.113.10, 10.0.0.1"}
    ip_b_headers = {"X-Forwarded-For": "198.51.100.25, 10.0.0.1"}

    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=ip_a_headers).status_code == 200
    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=ip_a_headers).status_code == 200
    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=ip_a_headers).status_code == 429

    # IP B has its own bucket and is unaffected by IP A hitting the limit
    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=ip_b_headers).status_code == 200
    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=ip_b_headers).status_code == 200
    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=ip_b_headers).status_code == 429


def test_stream_endpoint_is_rate_limited_and_shares_bucket():
    limiter = InMemoryRateLimiter(max_requests=1, window_seconds=60)
    client = TestClient(_make_test_app(limiter))

    headers = {"X-Forwarded-For": "203.0.113.77"}
    first = client.post("/disputes/triage/stream", json=VALID_PAYLOAD, headers=headers)
    assert first.status_code == 200

    second = client.post("/disputes/triage/stream", json=VALID_PAYLOAD, headers=headers)
    assert second.status_code == 429
    assert "Retry-After" in second.headers


def test_limiter_reset_clears_buckets():
    triage_rate_limiter.reset()
    client = TestClient(_make_test_app())
    headers = {"X-Forwarded-For": "203.0.113.99"}

    for _ in range(triage_rate_limiter.max_requests):
        assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=headers).status_code == 200

    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=headers).status_code == 429

    triage_rate_limiter.reset()
    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=headers).status_code == 200
    triage_rate_limiter.reset()


class _FakeQuotaPool:
    """In-memory stand-in for psycopg_pool.ConnectionPool to test daily quotas offline."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    def connection(self):
        pool = self

        class _Conn:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params):
                key = params[0]
                pool.counts[key] = pool.counts.get(key, 0) + 1
                return SimpleNamespace(fetchone=lambda: (pool.counts[key],))

        return _Conn()


def test_localhost_bypasses_burst_and_daily_limits():
    app = _make_test_app(InMemoryRateLimiter(max_requests=1, window_seconds=60))
    app.state.db_pool = _FakeQuotaPool()
    app.state.settings = SimpleNamespace(
        rate_limit_per_minute=1,
        rate_limit_window_seconds=60,
        daily_limit_per_ip=1,
        daily_limit_global=1,
        rate_limit_bypass_localhost=True,
        dev_bypass_token=None,
    )
    client = TestClient(app)
    for _ in range(5):
        resp = client.post(
            "/disputes/triage",
            json=VALID_PAYLOAD,
            headers={"X-Forwarded-For": "127.0.0.1"},
        )
        assert resp.status_code == 200


def test_dev_bypass_token_unlocks_production_ip():
    app = _make_test_app(InMemoryRateLimiter(max_requests=1, window_seconds=60))
    app.state.db_pool = _FakeQuotaPool()
    app.state.settings = SimpleNamespace(
        rate_limit_per_minute=1,
        rate_limit_window_seconds=60,
        daily_limit_per_ip=1,
        daily_limit_global=1,
        rate_limit_bypass_localhost=True,
        dev_bypass_token="secret-dev-key",
    )
    client = TestClient(app)
    pub_headers = {"X-Forwarded-For": "198.51.100.88"}

    # With valid X-Dev-Token: unlimited
    for _ in range(4):
        resp = client.post(
            "/disputes/triage",
            json=VALID_PAYLOAD,
            headers={**pub_headers, "X-Dev-Token": "secret-dev-key"},
        )
        assert resp.status_code == 200

    # Without token: blocked after 1 request
    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=pub_headers).status_code == 200
    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=pub_headers).status_code == 429


def test_daily_per_ip_and_global_quotas_enforce_429():
    app = _make_test_app(InMemoryRateLimiter(max_requests=100, window_seconds=60))
    app.state.db_pool = _FakeQuotaPool()
    app.state.settings = SimpleNamespace(
        rate_limit_per_minute=100,
        rate_limit_window_seconds=60,
        daily_limit_per_ip=2,
        daily_limit_global=3,
        rate_limit_bypass_localhost=True,
        dev_bypass_token=None,
    )
    client = TestClient(app)
    ip_a = {"X-Forwarded-For": "203.0.113.10"}
    ip_b = {"X-Forwarded-For": "203.0.113.11"}

    # IP A gets 2 requests, 3rd hits per-IP daily limit
    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=ip_a).status_code == 200
    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=ip_a).status_code == 200
    blocked_ip = client.post("/disputes/triage", json=VALID_PAYLOAD, headers=ip_a)
    assert blocked_ip.status_code == 429
    assert "límite diario de la demo" in blocked_ip.json()["detail"]

    # IP B gets 1 request (reaching global=3), 2nd hits global daily limit
    assert client.post("/disputes/triage", json=VALID_PAYLOAD, headers=ip_b).status_code == 200
    blocked_global = client.post("/disputes/triage", json=VALID_PAYLOAD, headers=ip_b)
    assert blocked_global.status_code == 429
    assert "límite diario global" in blocked_global.json()["detail"]
