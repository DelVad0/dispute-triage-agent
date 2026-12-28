"""FastAPI request and response Pydantic contracts."""

from __future__ import annotations

import base64
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.agent.schemas import DecisionSource, DecisionType

MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024  # 5 MB hard upload cap
AllowedAttachmentMime = Literal[
    "image/png",
    "image/jpeg",
    "image/webp",
    "application/pdf",
]

ReviewStatus = Literal[
    "RESOLVED",
    "PENDING_HUMAN_REVIEW",
    "PENDING_USER_CONFIRMATION",
    "RESOLVED_BY_HUMAN",
]


class EvidenceAttachment(BaseModel):
    """Optional image/PDF evidence uploaded by the customer (max 5 MB)."""

    filename: str = Field(..., min_length=1, max_length=255)
    mime_type: AllowedAttachmentMime
    data_base64: str = Field(..., min_length=4)

    @field_validator("data_base64")
    @classmethod
    def _validate_base64_and_size(cls, value: str) -> str:
        raw_b64 = value.split(",", 1)[1] if value.startswith("data:") and "," in value else value
        try:
            decoded = base64.b64decode(raw_b64, validate=True)
        except Exception as exc:
            raise ValueError("El archivo adjunto no contiene base64 válido.") from exc
        if len(decoded) == 0:
            raise ValueError("El archivo adjunto está vacío.")
        if len(decoded) > MAX_ATTACHMENT_BYTES:
            raise ValueError("El archivo adjunto supera el tamaño máximo permitido de 5 MB.")
        return raw_b64

    def to_bytes(self) -> bytes:
        return base64.b64decode(self.data_base64)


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
    attachment: EvidenceAttachment | None = Field(
        default=None,
        description="Optional image (PNG/JPEG/WEBP) or PDF receipt/email screenshot (max 5 MB).",
    )


class HumanReviewRequest(BaseModel):
    """Analyst decision submitted to resume a paused LangGraph HITL interrupt."""

    action: Literal["APPROVE", "REJECT"] = Field(
        ...,
        description="Final manual decision by the senior dispute analyst.",
    )
    analyst_notes: str = Field(
        ...,
        min_length=5,
        max_length=2000,
        description="Auditable justification recorded by the analyst.",
        examples=["Verificada denuncia policial y extracto bancario. Procede abono."],
    )


class ConfirmActionRequest(BaseModel):
    """Customer confirmation ('Sí' / 'No') submitted to resume a paused `confirm_action` interrupt."""

    confirmed: bool = Field(
        ...,
        description="True ('Sí') to execute the staged card freeze; False ('No') to keep the card active.",
    )


class ChatMessage(BaseModel):
    """One persisted turn in the thread's short-term conversation history."""

    role: Literal["user", "assistant"]
    content: str


class TriageResponse(BaseModel):
    """Auditable triage decision returned by POST /disputes/triage and HITL endpoints."""

    thread_id: str
    decision: DecisionType
    decided_by: DecisionSource
    requires_human_review: bool = False
    requires_user_confirmation: bool = False
    review_status: ReviewStatus = "RESOLVED"
    pending_action: dict[str, Any] | None = None
    tools_called: list[dict[str, Any]] = Field(default_factory=list)
    transaction_id: str | None = None
    citations: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    internal_reasoning: str
    customer_response: str
    analyst_notes: str | None = None
    turn_count: int = 1
    messages: list[ChatMessage] = Field(default_factory=list)
    memories_used: list[str] = Field(default_factory=list)
    evidence_analysis: dict[str, Any] | None = None
    latency_ms: int


class HealthResponse(BaseModel):
    """Service liveness/readiness response for Docker and Cloud Run probes."""

    status: Literal["ok", "degraded"]
    database: Literal["connected", "disconnected"]
    model: str
    langfuse_enabled: bool
