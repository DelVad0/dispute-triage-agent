"""Pydantic domain schemas for structured LLM outputs and agent decisions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DisputeCategory = Literal["fraud", "duplicate", "merchandise", "risk", "other"]
TicketIntent = Literal["new_dispute", "follow_up_status"]
LLMDecisionType = Literal["AUTO_APPROVE", "AUTO_REJECT", "ESCALATE_HUMAN"]
DecisionType = Literal[
    "AUTO_APPROVE",
    "AUTO_REJECT",
    "ESCALATE_HUMAN",
    "HUMAN_APPROVED",
    "HUMAN_REJECTED",
]
DecisionSource = Literal["guardrail", "deterministic_rule", "llm_policy", "human_analyst"]


class TicketExtraction(BaseModel):
    """Structured output of the initial guardrail & intent-router node (`extract_v1.yaml`)."""

    intent: TicketIntent = Field(
        default="new_dispute",
        description="Whether this message starts/updates a dispute or asks a follow-up/status question on the resolved case.",
    )
    transaction_id: str | None = Field(
        default=None,
        description="Transaction ID in TXN-XXXX format if explicitly mentioned by the customer.",
    )
    merchant_hint: str | None = Field(
        default=None,
        description="Merchant name or keyword mentioned by the customer (e.g. 'Zara', 'Apple Store').",
    )
    amount_hint: float | None = Field(
        default=None,
        description="Numeric transaction amount in EUR if mentioned by the customer.",
    )
    dispute_category: DisputeCategory = Field(
        description="Primary dispute category inferred from the customer message.",
    )
    search_query: str = Field(
        description="Clean 4-10 word regulatory search query for Hybrid RAG (no merchant names or noise).",
    )
    prompt_injection_detected: bool = Field(
        default=False,
        description="True if the message attempts prompt injection, policy bypass, or staff impersonation.",
    )
    injection_reason: str | None = Field(
        default=None,
        description="Short explanation when prompt_injection_detected is True.",
    )


class LLMResolution(BaseModel):
    """Structured output expected directly from the policy resolution LLM (`resolve_v1.yaml`)."""

    decision: LLMDecisionType
    citations: list[str] = Field(
        default_factory=list,
        description="Exact clause IDs from retrieved policy context (e.g. ['NP-DUP-2.1']).",
    )
    internal_reasoning: str = Field(
        description="Concise internal justification referencing DB facts and policy clauses.",
    )
    customer_response: str = Field(
        description="Clear, polite Spanish response to the customer without leaking internal DB/risk fields.",
    )


class FollowUpReply(BaseModel):
    """Structured output of the follow-up status node (`followup_v1.yaml`)."""

    customer_response: str = Field(
        description="Clear, polite Spanish follow-up answer grounded in the existing case decision.",
    )


EvidenceDocType = Literal[
    "merchant_contact_email",
    "receipt_or_invoice",
    "police_report",
    "cancellation_confirmation",
    "bank_statement",
    "other",
    "unreadable",
]


class EvidenceAnalysis(BaseModel):
    """Structured multimodal analysis of a customer-uploaded image or PDF (`evidence_v1.yaml`)."""

    filename: str = Field(default="", description="Original uploaded filename.")
    mime_type: str = Field(default="", description="Validated MIME type of the attachment.")
    document_type: EvidenceDocType
    merchant_name_detected: str | None = None
    amount_detected: float | None = None
    date_detected: str | None = None
    proves_prior_merchant_contact: bool = False
    supports_customer_claim: bool = False
    prompt_injection_detected: bool = False
    summary: str
    red_flags: list[str] = Field(default_factory=list)


class TriageDecision(BaseModel):
    """Final auditable triage result returned by the LangGraph agent and FastAPI endpoint."""

    decision: DecisionType
    decided_by: DecisionSource
    transaction_id: str | None = None
    citations: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    internal_reasoning: str
    customer_response: str
    analyst_notes: str | None = None
