"""Unit tests for agent tools, hard tool guardrails, and Customer-in-the-Loop FREEZE_CARD confirmation."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agent import nodes
from app.agent.graph import build_triage_graph
from app.agent.schemas import LLMResolution, TicketExtraction
from app.agent.tools import get_fraud_telemetry, issue_provisional_credit


def test_provisional_credit_tool_blocks_amount_over_250():
    res = issue_provisional_credit(
        account_id="ACC-2004",
        thread_id="t-1",
        transaction_id="TXN-9011",
        amount_eur=1299.00,
        clause_id="NP-FRD-2.1",
        reason="Should be blocked by tool-level guardrail",
    )
    assert res["status"] == "BLOCKED_BY_GUARDRAIL"


def test_fraud_telemetry_returns_hk_anomaly_for_txn_9003():
    t = get_fraud_telemetry("TXN-9003")
    assert t["ip_country"] == "HK"
    assert t["device_recognized"] is False


def test_customer_confirmation_hitl_for_card_freeze_yes_and_no(monkeypatch):
    """When resolve_ticket stages FREEZE_CARD, graph pauses at confirm_action until user clicks Sí/No."""
    freeze_calls: list[dict] = []

    class _FakeToolAIClient:
        def run_structured(self, prompt_name, variables, response_schema, trace_metadata=None):
            return TicketExtraction(
                intent="new_dispute",
                merchant_hint="TechGadgets",
                amount_hint=142.50,
                dispute_category="fraud",
                search_query="fraude online sin 3D Secure Visa 10.4",
                prompt_injection_detected=False,
            )

        def run_with_tools(
            self,
            prompt_name,
            variables,
            response_schema,
            tool_declarations,
            tool_handlers,
            max_tool_steps=3,
            trace_metadata=None,
        ):
            # Simulate the LLM invoking telemetry + provisional credit + staging card freeze
            t1 = tool_handlers["get_fraud_telemetry"]({"transaction_id": "TXN-9003"})
            t2 = tool_handlers["request_card_freeze"](
                {"transaction_id": "TXN-9003", "reason": "Fraude online sin 3DS desde Hong Kong."}
            )
            return (
                LLMResolution(
                    decision="AUTO_APPROVE",
                    citations=["NP-FRD-2.1"],
                    internal_reasoning="Fraude CNP sin 3DS confirmado con telemetría HK.",
                    customer_response="Hemos aprobado tu abono de 142,50 €. ¿Confirmas bloquear la tarjeta?",
                ),
                [
                    {"name": "get_fraud_telemetry", "args": {"transaction_id": "TXN-9003"}, "result": t1},
                    {"name": "request_card_freeze", "args": {"transaction_id": "TXN-9003"}, "result": t2},
                ],
            )

    class _Chunk:
        clause_id = "NP-FRD-2.1"
        section_title = "Fraude Online sin 3DS"
        doc_name = "novapay_unauthorized_fraud_policy_v2.pdf"
        page_number = 3
        category = "fraud"
        citation = "NP-FRD-2.1 (novapay_unauthorized_fraud_policy_v2.pdf, pág. 3)"
        rrf_score = 0.032
        content = "Fraude online sin 3DS <= 250 EUR."

    monkeypatch.setattr(
        nodes,
        "find_transaction_context",
        lambda **kwargs: {
            "transaction_id": "TXN-9003",
            "account_id": "ACC-1002",
            "merchant_name": "TechGadgets HK",
            "amount_eur": 142.50,
            "risk_score": 18,
            "disputes_last_90d": 1,
            "kyc_verified": True,
            "status": "settled",
            "card_present": False,
            "three_ds_authenticated": False,
        },
    )
    monkeypatch.setattr(nodes, "retrieve_policies", lambda **kwargs: [_Chunk()])
    monkeypatch.setattr(nodes, "retrieve_customer_memories", lambda **kwargs: [])
    monkeypatch.setattr(nodes, "save_customer_memory", lambda **kwargs: True)
    monkeypatch.setattr(
        nodes,
        "execute_card_freeze",
        lambda **kwargs: freeze_calls.append(kwargs) or {"status": "FROZEN" if kwargs["confirmed"] else "DECLINED_BY_CUSTOMER"},
    )

    graph = build_triage_graph(ai_client=_FakeToolAIClient(), checkpointer=MemorySaver())

    # 1. Customer clicks "Sí" (confirmed=True)
    cfg_yes = {"configurable": {"thread_id": "confirm-yes-1"}}
    paused = graph.invoke(
        {"thread_id": "confirm-yes-1", "account_id": "ACC-1002", "ticket_text": "No reconozco 142,50€ en TechGadgets HK."},
        config=cfg_yes,
    )
    assert "__interrupt__" in paused
    assert paused["pending_action"]["action_type"] == "FREEZE_CARD"
    assert "confirm_action" in graph.get_state(cfg_yes).next
    assert len(freeze_calls) == 0  # Card MUST NOT be frozen before customer says Sí!

    resumed_yes = graph.invoke(Command(resume={"confirmed": True}), config=cfg_yes)
    assert len(freeze_calls) == 1
    assert freeze_calls[0]["confirmed"] is True
    assert resumed_yes["pending_action"] is None
    assert "bloqueado permanentemente" in resumed_yes["final_decision"].customer_response
    assert graph.get_state(cfg_yes).next == ()

    # 2. Customer clicks "No" (confirmed=False)
    cfg_no = {"configurable": {"thread_id": "confirm-no-1"}}
    graph.invoke(
        {"thread_id": "confirm-no-1", "account_id": "ACC-1002", "ticket_text": "No reconozco 142,50€ en TechGadgets HK."},
        config=cfg_no,
    )
    resumed_no = graph.invoke(Command(resume={"confirmed": False}), config=cfg_no)
    assert len(freeze_calls) == 2
    assert freeze_calls[1]["confirmed"] is False
    assert "mantenido tu tarjeta activa" in resumed_no["final_decision"].customer_response
