"""Unit tests for Short-Term multi-turn memory and Long-Term episodic memory."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agent import nodes
from app.agent.graph import build_triage_graph
from app.agent.schemas import FollowUpReply, LLMResolution, TicketExtraction
from app.agent.state import MAX_SHORT_TERM_MESSAGES, _append_and_trim_messages
from app.memory.store import CustomerMemory


def test_short_term_memory_sliding_window_trims_oldest_messages():
    existing = [{"role": "user", "content": f"msg-{i}"} for i in range(9)]
    new = [{"role": "user", "content": "msg-9"}, {"role": "assistant", "content": "msg-10"}]
    trimmed = _append_and_trim_messages(existing, new)
    assert len(trimmed) == MAX_SHORT_TERM_MESSAGES
    assert trimmed[0]["content"] == "msg-1"
    assert trimmed[-1]["content"] == "msg-10"


def test_multi_turn_short_term_memory_persists_across_same_thread(monkeypatch):
    captured_histories: list[str] = []

    class _FakeAIClient:
        def run_structured(self, prompt_name, variables, response_schema, trace_metadata=None):
            if prompt_name == "extract_v1":
                captured_histories.append(variables["conversation_history"])
                return TicketExtraction(
                    merchant_hint="NH Hotels",
                    amount_hint=120.0,
                    dispute_category="duplicate",
                    search_query="retencion pendiente hotel",
                    prompt_injection_detected=False,
                )
            raise AssertionError("Should not reach resolve_v1 for pending hold")

    monkeypatch.setattr(
        nodes,
        "find_transaction_context",
        lambda **kwargs: {
            "transaction_id": "TXN-9005",
            "account_id": "ACC-1003",
            "merchant_name": "NH Hotels Madrid",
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
    config = {"configurable": {"thread_id": "multi-turn-1"}}

    # Turn 1
    graph.invoke(
        {"thread_id": "multi-turn-1", "account_id": "ACC-1003", "ticket_text": "Tengo un cobro raro de 120€."},
        config=config,
    )
    # Turn 2 on the SAME thread_id
    state_t2 = graph.invoke(
        {"thread_id": "multi-turn-1", "account_id": "ACC-1003", "ticket_text": "Fue en NH Hotels Madrid ayer."},
        config=config,
    )

    assert "Sin historial previo" in captured_histories[0]
    assert "Tengo un cobro raro de 120€." in captured_histories[1]
    assert len(state_t2["messages"]) == 4  # 2 user + 2 assistant turns


def test_long_term_memory_is_injected_into_resolve_and_saved_on_close(monkeypatch):
    captured_resolve_vars: dict = {}
    saved_calls: list[dict] = []

    class _FakeAIClient:
        def run_structured(self, prompt_name, variables, response_schema, trace_metadata=None):
            if prompt_name == "extract_v1":
                return TicketExtraction(
                    merchant_hint="Zara",
                    amount_hint=64.90,
                    dispute_category="duplicate",
                    search_query="cargo duplicado liquidado",
                    prompt_injection_detected=False,
                )
            captured_resolve_vars.update(variables)
            return LLMResolution(
                decision="AUTO_APPROVE",
                citations=["NP-DUP-2.1"],
                internal_reasoning="Duplicado confirmado.",
                customer_response="Reembolso aprobado.",
            )

    monkeypatch.setattr(
        nodes,
        "find_transaction_context",
        lambda **kwargs: {
            "transaction_id": "TXN-9002",
            "account_id": "ACC-1001",
            "merchant_name": "Zara Online ES",
            "amount_eur": 64.90,
            "risk_score": 12,
            "disputes_last_90d": 0,
            "kyc_verified": True,
            "status": "settled",
        },
    )

    class _Chunk:
        clause_id = "NP-DUP-2.1"
        section_title = "Cargo Duplicado"
        doc_name = "novapay_duplicate_and_billing_errors_v2.pdf"
        page_number = 2
        category = "duplicate"
        citation = "NP-DUP-2.1 (novapay_duplicate_and_billing_errors_v2.pdf, pág. 2)"
        rrf_score = 0.03
        content = "Cargo duplicado liquidado <= 250 EUR."

    monkeypatch.setattr(nodes, "retrieve_policies", lambda **kwargs: [_Chunk()])
    monkeypatch.setattr(
        nodes,
        "retrieve_customer_memories",
        lambda **kwargs: [
            CustomerMemory(
                id=1,
                account_id="ACC-1001",
                thread_id="old-thread-99",
                transaction_id="TXN-8800",
                decision="HUMAN_REJECTED",
                decided_by="human_analyst",
                summary="[2026-11-10] TXN-8800 -> HUMAN_REJECTED. Notas analista: Disputa previa rechazada.",
                analyst_notes="Disputa previa rechazada.",
                created_at="2026-11-10T10:00:00+00:00",
                similarity=0.88,
            )
        ],
    )
    monkeypatch.setattr(
        nodes,
        "save_customer_memory",
        lambda **kwargs: saved_calls.append(kwargs) or True,
    )

    graph = build_triage_graph(ai_client=_FakeAIClient(), checkpointer=MemorySaver())
    res = graph.invoke(
        {"thread_id": "mem-thread-2", "account_id": "ACC-1001", "ticket_text": "Cargo duplicado en Zara."},
        config={"configurable": {"thread_id": "mem-thread-2"}},
    )

    assert "TXN-8800 -> HUMAN_REJECTED" in captured_resolve_vars["memory_context"]
    assert res["final_decision"].decision == "AUTO_APPROVE"
    assert len(saved_calls) == 1
    assert saved_calls[0]["account_id"] == "ACC-1001"
    assert saved_calls[0]["decision"].decision == "AUTO_APPROVE"


def test_hitl_resume_saves_long_term_memory_with_analyst_notes(monkeypatch):
    saved_calls: list[dict] = []

    class _FakeAIClient:
        def run_structured(self, prompt_name, variables, response_schema, trace_metadata=None):
            return TicketExtraction(
                merchant_hint="Apple Store",
                amount_hint=1299.0,
                dispute_category="fraud",
                search_query="fraude importe elevado",
                prompt_injection_detected=False,
            )

    monkeypatch.setattr(
        nodes,
        "find_transaction_context",
        lambda **kwargs: {
            "transaction_id": "TXN-9011",
            "account_id": "ACC-2004",
            "merchant_name": "Apple Store Sol",
            "amount_eur": 1299.0,
            "risk_score": 30,
            "disputes_last_90d": 0,
            "kyc_verified": True,
            "status": "settled",
        },
    )
    monkeypatch.setattr(nodes, "retrieve_policies", lambda **kwargs: [])
    monkeypatch.setattr(nodes, "retrieve_customer_memories", lambda **kwargs: [])
    monkeypatch.setattr(
        nodes,
        "save_customer_memory",
        lambda **kwargs: saved_calls.append(kwargs) or True,
    )

    graph = build_triage_graph(ai_client=_FakeAIClient(), checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "hitl-mem-1"}}

    graph.invoke(
        {"thread_id": "hitl-mem-1", "account_id": "ACC-2004", "ticket_text": "Compra Apple 1299€."},
        config=config,
    )
    assert len(saved_calls) == 0  # Not saved yet while paused!

    graph.invoke(
        Command(resume={"action": "APPROVE", "analyst_notes": "Denuncia verificada."}),
        config=config,
    )
    assert len(saved_calls) == 1
    assert saved_calls[0]["decision"].decision == "HUMAN_APPROVED"
    assert saved_calls[0]["decision"].analyst_notes == "Denuncia verificada."


def test_followup_status_routes_directly_to_answer_followup_without_re_escalating(monkeypatch):
    """Turn 2 'Aun no me ha llegado el reembolso' after HUMAN_APPROVED must not re-run risk_check."""
    lookup_calls = 0

    def _counting_lookup(**kwargs):
        nonlocal lookup_calls
        lookup_calls += 1
        return {
            "transaction_id": "TXN-9011",
            "account_id": "ACC-2004",
            "merchant_name": "Apple Store Sol",
            "amount_eur": 1299.0,
            "risk_score": 30,
            "disputes_last_90d": 0,
            "kyc_verified": True,
            "status": "settled",
        }

    class _FakeAIClient:
        def __init__(self):
            self.extract_calls = 0

        def run_structured(self, prompt_name, variables, response_schema, trace_metadata=None):
            if prompt_name == "extract_v1":
                self.extract_calls += 1
                if self.extract_calls == 1:
                    return TicketExtraction(
                        intent="new_dispute",
                        merchant_hint="Apple Store",
                        amount_hint=1299.0,
                        dispute_category="fraud",
                        search_query="fraude importe elevado",
                        prompt_injection_detected=False,
                    )
                return TicketExtraction(
                    intent="follow_up_status",
                    dispute_category="other",
                    search_query="estado reembolso aprobado",
                    prompt_injection_detected=False,
                )
            if prompt_name == "followup_v1":
                return FollowUpReply(
                    customer_response="Tu reembolso de 1.299,00 EUR en Apple Store Sol ya fue aprobado; suele reflejarse en 2-5 días laborables."
                )
            raise AssertionError(f"Unexpected prompt: {prompt_name}")

    monkeypatch.setattr(nodes, "find_transaction_context", _counting_lookup)
    monkeypatch.setattr(nodes, "retrieve_policies", lambda **kwargs: [])
    monkeypatch.setattr(nodes, "retrieve_customer_memories", lambda **kwargs: [])
    monkeypatch.setattr(nodes, "save_customer_memory", lambda **kwargs: True)

    graph = build_triage_graph(ai_client=_FakeAIClient(), checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "followup-test-1"}}

    # Turn 1: Escalates (>250 EUR), then analyst approves
    graph.invoke(
        {"thread_id": "followup-test-1", "account_id": "ACC-2004", "ticket_text": "No reconozco 1299€ en Apple Store."},
        config=config,
    )
    graph.invoke(
        Command(resume={"action": "APPROVE", "analyst_notes": "Verificado fraude."}),
        config=config,
    )
    assert lookup_calls == 1

    # Turn 2: Follow-up status question on the SAME thread_id
    state_t2 = graph.invoke(
        {"thread_id": "followup-test-1", "account_id": "ACC-2004", "ticket_text": "Aun no me ha llegado el reembolso"},
        config=config,
    )

    # Must NOT pause again, must NOT re-run DB lookup, must preserve HUMAN_APPROVED + TXN-9011
    assert "__interrupt__" not in state_t2
    assert lookup_calls == 1
    assert state_t2["turn_count"] == 2
    assert state_t2["final_decision"].decision == "HUMAN_APPROVED"
    assert state_t2["final_decision"].decided_by == "human_analyst"
    assert state_t2["final_decision"].transaction_id == "TXN-9011"
    assert "2-5 días laborables" in state_t2["final_decision"].customer_response
    assert len(state_t2["messages"]) == 5  # user1, escalate_msg, human_approved_msg, user2, followup_msg
