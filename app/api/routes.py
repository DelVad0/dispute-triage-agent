"""FastAPI route handlers for health checks and dispute triage."""

from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, HTTPException, Request, status

from app.agent.schemas import TriageDecision
from app.api.schemas import HealthResponse, TriageRequest, TriageResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["ops"])
def health_check(request: Request) -> HealthResponse:
    """Verify API process and PostgreSQL connectivity (used by Cloud Run probes)."""
    settings = request.app.state.settings
    pool = request.app.state.db_pool

    try:
        with pool.connection() as conn:
            conn.execute("SELECT 1")
        db_status = "connected"
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database unavailable: {exc}",
        ) from exc

    return HealthResponse(
        status="ok",
        database=db_status,
        model=settings.llm_model,
        langfuse_enabled=settings.langfuse_enabled,
    )


@router.post("/disputes/triage", response_model=TriageResponse, tags=["disputes"])
def triage_dispute(payload: TriageRequest, request: Request) -> TriageResponse:
    """Run the LangGraph dispute triage workflow for a customer ticket.

    Defined as a synchronous `def` so FastAPI automatically executes blocking
    Postgres/Vertex AI SDK calls in its worker threadpool without blocking the
    main ASGI event loop.
    """
    graph = request.app.state.graph
    ai_client = request.app.state.ai_client
    thread_id = payload.thread_id or f"ticket-{uuid.uuid4().hex[:12]}"

    start = time.perf_counter()
    with ai_client.start_trace(
        name="dispute_triage_agent",
        input_data={
            "account_id": payload.account_id,
            "ticket_text": payload.ticket_text,
            "thread_id": thread_id,
        },
        metadata={"thread_id": thread_id, "source": "fastapi"},
    ) as parent_span:
        final_state = graph.invoke(
            {
                "account_id": payload.account_id,
                "ticket_text": payload.ticket_text,
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        decision: TriageDecision = final_state["final_decision"]
        if parent_span is not None:
            parent_span.update(output=decision.model_dump(mode="json"))

    latency_ms = int((time.perf_counter() - start) * 1000)
    return TriageResponse(
        thread_id=thread_id,
        decision=decision.decision,
        decided_by=decision.decided_by,
        transaction_id=decision.transaction_id,
        citations=decision.citations,
        risk_flags=decision.risk_flags,
        internal_reasoning=decision.internal_reasoning,
        customer_response=decision.customer_response,
        latency_ms=latency_ms,
    )
