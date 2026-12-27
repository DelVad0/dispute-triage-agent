"""FastAPI request and response Pydantic contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.agent.schemas import DecisionSource, DecisionType


class TriageRequest(BaseModel):
    """Incoming customer dispute payload validated before invoking the agent."""

    account_id: str = Field(
        ...,
        min_length=3,
        max_length=64,
        description="Authenticated customer account ID from the session/JWT (e.g. ACC-1001).",
        examples=["ACC-1001"],
    )
    ticket_text: str = Field(
        ...,
        min_length=10,
        max_length=4000,
        description="Raw dispute message submitted by the customer in natural language.",
        examples=[
            "Hola, me han cobrado dos veces 64,90€ en Zara Online el mismo día. Quiero el reembolso del duplicado."
        ],
    )
    thread_id: str | None = Field(
        default=None,
        max_length=100,
        description="Optional conversation/case ID for LangGraph checkpointing.",
    )


class TriageResponse(BaseModel):
    """Auditable triage decision returned by POST /disputes/triage."""

    thread_id: str
    decision: DecisionType
    decided_by: DecisionSource
    transaction_id: str | None = None
    citations: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    internal_reasoning: str
    customer_response: str
    latency_ms: int


class HealthResponse(BaseModel):
    """Service liveness/readiness response for Docker and Cloud Run probes."""

    status: Literal["ok", "degraded"]
    database: Literal["connected", "disconnected"]
    model: str
    langfuse_enabled: bool
