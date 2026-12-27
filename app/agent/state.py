"""Typed LangGraph state definition for the dispute triage workflow."""

from __future__ import annotations

from typing import Any, TypedDict

from app.agent.schemas import DecisionType, TicketExtraction, TriageDecision


class TriageState(TypedDict, total=False):
    """Explicit state passed between nodes in the LangGraph StateGraph.

    Every field is JSON-serializable (plain dicts/lists or Pydantic models) so
    `langgraph-checkpoint-postgres` can persist and resume graph checkpoints cleanly.
    """

    # Input
    ticket_text: str
    account_id: str | None

    # Step 1: Guardrail & structured extraction
    extraction: TicketExtraction

    # Step 2: Context gathered from PostgreSQL + Hybrid RAG
    db_context: dict[str, Any] | None
    retrieved_chunks: list[dict[str, Any]]

    # Step 3: Deterministic risk & business-rule evaluation
    risk_flags: list[str]
    force_decision: DecisionType | None
    force_citations: list[str]
    force_reason: str | None

    # Step 4: Final auditable triage output
    final_decision: TriageDecision
