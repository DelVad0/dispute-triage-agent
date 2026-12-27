"""FastAPI endpoint unit tests using TestClient with mocked graph (no DB/LLM)."""

from __future__ import annotations

from contextlib import nullcontext

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.agent.schemas import TriageDecision
from app.api.routes import router


class _FakeGraph:
    def get_state(self, config):
        return None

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


class _FakeAIClient:
    def start_trace(self, **kwargs):
        return nullcontext(None)


def _make_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    app.state.graph = _FakeGraph()
    app.state.ai_client = _FakeAIClient()
    return app


def test_triage_endpoint_rejects_short_payload_with_422():
    client = TestClient(_make_test_app())
    resp = client.post(
        "/disputes/triage",
        json={"account_id": "ACC-1001", "ticket_text": "hola"},
    )
    assert resp.status_code == 422


def test_triage_endpoint_returns_structured_decision():
    client = TestClient(_make_test_app())
    resp = client.post(
        "/disputes/triage",
        json={
            "account_id": "ACC-1001",
            "ticket_text": "Me han cobrado dos veces en Zara Online el mismo día.",
            "thread_id": "test-thread-1",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["thread_id"] == "test-thread-1"
    assert body["decision"] == "AUTO_APPROVE"
    assert body["citations"] == ["NP-DUP-2.1"]
    assert isinstance(body["latency_ms"], int)
