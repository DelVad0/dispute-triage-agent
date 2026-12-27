"""Unit tests for real LangGraph Human-in-the-Loop (`interrupt()` + `Command(resume=...)`).

Uses LangGraph's in-memory `MemorySaver` + monkeypatched DB/RAG so CI runs in <1s
with zero external calls while exercising the real compiled StateGraph checkpointing.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agent import nodes
from app.agent.graph import build_triage_graph
from app.agent.schemas import TicketExtraction


class _FakeAIClient:
    def run_structured(self, prompt_name, variables, response_schema, trace_metadata=None):
        return TicketExtraction(
            transaction_id=None,
            merchant_hint="Apple Store",
            amount_hint=1299.0,
            dispute_category="fraud",
            search_query="fraude online sin 3D Secure importe elevado",
            prompt_injection_detected=False,
        )


def test_hitl_pauses_on_escalation_and_resumes_to_human_approved(monkeypatch):
    monkeypatch.setattr(
        nodes,
        "find_transaction_context",
        lambda **kwargs: {
            "transaction_id": "TXN-9011",
            "account_id": "ACC-2004",
            "customer_name": "Valeria Herrera",
            "tier": "business",
            "account_age_days": 510,
            "risk_score": 30,
            "disputes_last_90d": 0,
            "kyc_verified": True,
            "merchant_name": "Apple Store Sol",
            "merchant_category": "ecommerce",
            "amount_eur": 1299.00,
            "currency": "EUR",
            "status": "settled",
            "card_present": False,
            "three_ds_authenticated": False,
            "days_since_transaction": 2,
        },
    )
    monkeypatch.setattr(nodes, "retrieve_policies", lambda **kwargs: [])
    monkeypatch.setattr(nodes, "retrieve_customer_memories", lambda **kwargs: [])
    monkeypatch.setattr(nodes, "save_customer_memory", lambda **kwargs: True)

    graph = build_triage_graph(ai_client=_FakeAIClient(), checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "hitl-test-approve"}}

    # 1. First invoke: escalates (>250 EUR) and pauses at `human_review` via interrupt()
    paused_state = graph.invoke(
        {"account_id": "ACC-2004", "ticket_text": "No reconozco 1299€ en Apple Store."},
        config=config,
    )
    assert "__interrupt__" in paused_state
    assert paused_state["final_decision"].decision == "ESCALATE_HUMAN"
    assert paused_state["final_decision"].decided_by == "deterministic_rule"
    assert "NP-RSK-1.1" in paused_state["final_decision"].citations

    # Verify checkpoint snapshot reports `human_review` as next pending node
    snap = graph.get_state(config)
    assert "human_review" in snap.next

    # 2. Resume with human analyst APPROVE decision
    resumed_state = graph.invoke(
        Command(
            resume={
                "action": "APPROVE",
                "analyst_notes": "Confirmado fraude CNP sin 3DS tras llamada al titular.",
            }
        ),
        config=config,
    )
    final_dec = resumed_state["final_decision"]
    assert final_dec.decision == "HUMAN_APPROVED"
    assert final_dec.decided_by == "human_analyst"
    assert final_dec.transaction_id == "TXN-9011"
    assert "NP-RSK-1.1" in final_dec.citations
    assert "Confirmado fraude CNP" in (final_dec.analyst_notes or "")
    assert graph.get_state(config).next == ()


def test_hitl_resumes_to_human_rejected(monkeypatch):
    monkeypatch.setattr(nodes, "find_transaction_context", lambda **kwargs: None)
    monkeypatch.setattr(nodes, "retrieve_policies", lambda **kwargs: [])
    monkeypatch.setattr(nodes, "retrieve_customer_memories", lambda **kwargs: [])
    monkeypatch.setattr(nodes, "save_customer_memory", lambda **kwargs: True)

    graph = build_triage_graph(ai_client=_FakeAIClient(), checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "hitl-test-reject"}}

    paused = graph.invoke(
        {"account_id": "ACC-1001", "ticket_text": "Reclamo compra inexistente."},
        config=config,
    )
    assert "__interrupt__" in paused
    assert paused["final_decision"].decision == "ESCALATE_HUMAN"

    resumed = graph.invoke(
        Command(resume={"action": "REJECT", "analyst_notes": "Operación no consta en liquidación."}),
        config=config,
    )
    assert resumed["final_decision"].decision == "HUMAN_REJECTED"
    assert resumed["final_decision"].decided_by == "human_analyst"


def test_deterministic_reject_does_not_pause_for_human_review(monkeypatch):
    monkeypatch.setattr(
        nodes,
        "find_transaction_context",
        lambda **kwargs: {
            "transaction_id": "TXN-9005",
            "account_id": "ACC-1003",
            "amount_eur": 120.00,
            "risk_score": 10,
            "disputes_last_90d": 0,
            "kyc_verified": True,
            "status": "pending",
        },
    )
    monkeypatch.setattr(nodes, "retrieve_policies", lambda **kwargs: [])
    monkeypatch.setattr(nodes, "retrieve_customer_memories", lambda **kwargs: [])
    monkeypatch.setattr(nodes, "save_customer_memory", lambda **kwargs: True)

    graph = build_triage_graph(ai_client=_FakeAIClient(), checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "hitl-test-no-pause"}}

    final_state = graph.invoke(
        {"account_id": "ACC-1003", "ticket_text": "Cargo pending en NH Hotels."},
        config=config,
    )
    assert "__interrupt__" not in final_state
    assert final_state["final_decision"].decision == "AUTO_REJECT"
    assert graph.get_state(config).next == ()
