"""LangGraph StateGraph compilation with PostgreSQL checkpointer, HITL interrupt, and Langfuse trace."""

from __future__ import annotations

import uuid
from functools import partial
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from psycopg_pool import ConnectionPool

from app.agent.nodes import (
    answer_followup,
    confirm_action,
    deterministic_reject,
    escalate_human,
    gather_context,
    guardrail_and_extract,
    human_review,
    resolve_ticket,
    risk_check,
)
from app.agent.schemas import TriageDecision
from app.agent.state import TriageState
from app.core.ai_client import AIClient
from app.core.config import Settings, get_settings

ALLOWED_CHECKPOINT_MODULES: list[tuple[str, str]] = [
    ("app.agent.schemas", "TicketExtraction"),
    ("app.agent.schemas", "TriageDecision"),
    ("app.agent.schemas", "EvidenceAnalysis"),
]


def create_postgres_checkpointer(pool: ConnectionPool) -> PostgresSaver:
    """Create a PostgresSaver with an explicit msgpack allowlist for our Pydantic schemas."""
    serde = JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_CHECKPOINT_MODULES)
    checkpointer = PostgresSaver(pool, serde=serde)
    checkpointer.setup()
    return checkpointer


def _route_after_extract(
    state: TriageState,
) -> Literal["escalate_human", "answer_followup", "gather_context"]:
    """Intent router: short-circuit prompt injection, answer follow-ups directly, or run full triage."""
    if state.get("force_decision") == "ESCALATE_HUMAN":
        return "escalate_human"
    extraction = state.get("extraction")
    if (
        extraction is not None
        and extraction.intent == "follow_up_status"
        and state.get("final_decision") is not None
    ):
        return "answer_followup"
    return "gather_context"


def _route_after_risk_check(
    state: TriageState,
) -> Literal["escalate_human", "deterministic_reject", "resolve_ticket"]:
    """Route deterministic outcomes without spending an extra LLM call."""
    forced = state.get("force_decision")
    if forced == "ESCALATE_HUMAN":
        return "escalate_human"
    if forced == "AUTO_REJECT":
        return "deterministic_reject"
    return "resolve_ticket"


def _route_after_resolve(
    state: TriageState,
) -> Literal["human_review", "confirm_action", "__end__"]:
    """Route to Analyst HITL on ESCALATE_HUMAN, or Customer Confirmation HITL when FREEZE_CARD is staged."""
    decision = state.get("final_decision")
    if decision is not None and decision.decision == "ESCALATE_HUMAN":
        return "human_review"
    if state.get("pending_action") is not None:
        return "confirm_action"
    return END


def build_triage_graph(ai_client: AIClient, checkpointer: BaseCheckpointSaver | None = None):
    """Build and compile the NovaPay Dispute Triage LangGraph StateGraph with HITL support."""
    builder = StateGraph(TriageState)

    builder.add_node("guardrail_and_extract", partial(guardrail_and_extract, ai_client=ai_client))
    builder.add_node("gather_context", gather_context)
    builder.add_node("risk_check", risk_check)
    builder.add_node("escalate_human", escalate_human)
    builder.add_node("deterministic_reject", deterministic_reject)
    builder.add_node("resolve_ticket", partial(resolve_ticket, ai_client=ai_client))
    builder.add_node("human_review", human_review)
    builder.add_node("confirm_action", confirm_action)
    builder.add_node("answer_followup", partial(answer_followup, ai_client=ai_client))

    builder.add_edge(START, "guardrail_and_extract")
    builder.add_conditional_edges(
        "guardrail_and_extract",
        _route_after_extract,
        {
            "escalate_human": "escalate_human",
            "answer_followup": "answer_followup",
            "gather_context": "gather_context",
        },
    )
    builder.add_edge("gather_context", "risk_check")
    builder.add_conditional_edges(
        "risk_check",
        _route_after_risk_check,
        {
            "escalate_human": "escalate_human",
            "deterministic_reject": "deterministic_reject",
            "resolve_ticket": "resolve_ticket",
        },
    )
    # Escalations pause in `human_review` via LangGraph `interrupt()`
    builder.add_edge("escalate_human", "human_review")
    builder.add_edge("deterministic_reject", END)
    builder.add_conditional_edges(
        "resolve_ticket",
        _route_after_resolve,
        {
            "human_review": "human_review",
            "confirm_action": "confirm_action",
            END: END,
        },
    )
    builder.add_edge("human_review", END)
    builder.add_edge("confirm_action", END)
    builder.add_edge("answer_followup", END)

    return builder.compile(checkpointer=checkpointer)


def run_triage(
    ticket_text: str,
    account_id: str | None = None,
    thread_id: str | None = None,
    settings: Settings | None = None,
    ai_client: AIClient | None = None,
) -> TriageDecision:
    """Execute one end-to-end triage run with Postgres checkpointing + Langfuse parent trace."""
    cfg = settings or get_settings()
    client = ai_client or AIClient(settings=cfg)
    run_thread_id = thread_id or f"ticket-{uuid.uuid4().hex[:12]}"

    with ConnectionPool(
        conninfo=cfg.database_url,
        max_size=5,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    ) as pool:
        checkpointer = create_postgres_checkpointer(pool)

        graph = build_triage_graph(ai_client=client, checkpointer=checkpointer)

        with client.start_trace(
            name="dispute_triage_agent",
            input_data={
                "ticket_text": ticket_text,
                "account_id": account_id,
                "thread_id": run_thread_id,
            },
            metadata={"thread_id": run_thread_id},
        ) as parent_span:
            final_state = graph.invoke(
                {
                    "thread_id": run_thread_id,
                    "ticket_text": ticket_text,
                    "account_id": account_id,
                },
                config={"configurable": {"thread_id": run_thread_id}},
            )
            decision: TriageDecision = final_state["final_decision"]
            if parent_span is not None:
                parent_span.update(output=decision.model_dump(mode="json"))

        client.flush()
        return decision


def resume_triage(
    thread_id: str,
    action: Literal["APPROVE", "REJECT"],
    analyst_notes: str,
    settings: Settings | None = None,
    ai_client: AIClient | None = None,
) -> TriageDecision:
    """Resume a paused HITL checkpoint in PostgreSQL with the human analyst's decision."""
    cfg = settings or get_settings()
    client = ai_client or AIClient(settings=cfg)

    with ConnectionPool(
        conninfo=cfg.database_url,
        max_size=5,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    ) as pool:
        checkpointer = create_postgres_checkpointer(pool)
        graph = build_triage_graph(ai_client=client, checkpointer=checkpointer)
        config = {"configurable": {"thread_id": thread_id}}

        snapshot = graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise ValueError(f"No dispute checkpoint found for thread_id '{thread_id}'.")
        if "human_review" not in (snapshot.next or ()):
            raise ValueError(
                f"Dispute '{thread_id}' is not awaiting human analyst review "
                f"(current pause: {list(snapshot.next or ())})."
            )

        final_state = graph.invoke(
            Command(resume={"action": action, "analyst_notes": analyst_notes}),
            config=config,
        )
        return final_state["final_decision"]
