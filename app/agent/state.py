"""Typed LangGraph state definition with Short-Term sliding-window memory and Long-Term context."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from app.agent.schemas import DecisionType, TicketExtraction, TriageDecision

# Keep only the most recent N chat turns in short-term state to bound prompt token growth
MAX_SHORT_TERM_MESSAGES = 10


def _append_and_trim_messages(
    existing: list[dict[str, str]] | None,
    new: list[dict[str, str]] | None,
) -> list[dict[str, str]]:
    """LangGraph reducer: append new conversation messages and trim to sliding window."""
    combined = list(existing or []) + list(new or [])
    if len(combined) > MAX_SHORT_TERM_MESSAGES:
        return combined[-MAX_SHORT_TERM_MESSAGES:]
    return combined


class TriageState(TypedDict, total=False):
    """Explicit state passed between nodes in the LangGraph StateGraph.

    Every field is JSON-serializable so `langgraph-checkpoint-postgres` can
    persist multi-turn short-term memory and HITL checkpoints cleanly.
    """

    # Input & session identity
    thread_id: str
    ticket_text: str
    account_id: str | None

    # Compact structured multimodal evidence (raw bytes are NEVER persisted in checkpoints)
    evidence_analysis: dict[str, Any] | None

    # Short-Term conversational memory (persisted per thread_id in PostgresSaver)
    messages: Annotated[list[dict[str, str]], _append_and_trim_messages]
    turn_count: int

    # Step 1: Guardrail & structured extraction
    extraction: TicketExtraction

    # Step 2: Context gathered from PostgreSQL + Hybrid RAG + Long-Term Memory
    db_context: dict[str, Any] | None
    retrieved_chunks: list[dict[str, Any]]
    customer_memories: list[dict[str, Any]]

    # Step 3: Deterministic risk & business-rule evaluation
    risk_flags: list[str]
    force_decision: DecisionType | None
    force_citations: list[str]
    force_reason: str | None

    # Step 4: Tool execution audit & optional Customer-in-the-Loop confirmation
    tools_called: list[dict[str, Any]]
    pending_action: dict[str, Any] | None

    # Step 5: Final auditable triage output
    final_decision: TriageDecision
